from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from project_paths import PROJECT_ROOT, normalize_path_fields, resolve_legacy_path


ROOT = PROJECT_ROOT
DEFAULT_MANIFEST = ROOT / "reports" / "core9_v1_training_manifest_final.csv"

EXPECTED_SEQUENCE_SHAPE = (96, 75, 4)
EXPECTED_MASK_SHAPE = (96,)
EXPECTED_INDEX_SHAPE = (96,)
EXPECTED_SEQUENCE_DTYPE = np.float32
EXPECTED_MASK_DTYPE = np.uint8
EXPECTED_INDEX_DTYPE = np.int32


@dataclass(frozen=True)
class Core9Row:
    sample_id: str
    gloss: str
    class_index_19: int
    class_index_9: int
    experiment_split: str
    sequence_output_path: str
    sequence_length: int
    frame_count_original: int
    frame_count_used: int
    qa_pass: str
    review_flag: str
    review_reason: str
    split_caveat_gloss: str
    short_sequence_flag: str
    training_prep_status: str
    training_prep_note: str
    manual_review_status: str
    manual_keep_decision: str
    exclude_from_train: str
    manual_review_note: str


def _load_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return [normalize_path_fields(row) for row in csv.DictReader(f)]


def load_core9_training_manifest(
    manifest_path: Path = DEFAULT_MANIFEST,
    split: str | None = None,
    include_excluded: bool = False,
) -> list[Core9Row]:
    rows = _load_csv_rows(manifest_path)
    out: list[Core9Row] = []
    for row in rows:
        if not include_excluded and row["exclude_from_train"] != "no":
            continue
        if split is not None and row["experiment_split"] != split:
            continue
        out.append(
            Core9Row(
                sample_id=row["sample_id"],
                gloss=row["gloss"],
                class_index_19=int(row["class_index_19"]),
                class_index_9=int(row["class_index_9"]),
                experiment_split=row["experiment_split"],
                sequence_output_path=str(resolve_legacy_path(row["sequence_output_path"])),
                sequence_length=int(row["sequence_length"]),
                frame_count_original=int(row["frame_count_original"]),
                frame_count_used=int(row["frame_count_used"]),
                qa_pass=row["qa_pass"],
                review_flag=row["review_flag"],
                review_reason=row["review_reason"],
                split_caveat_gloss=row["split_caveat_gloss"],
                short_sequence_flag=row["short_sequence_flag"],
                training_prep_status=row["training_prep_status"],
                training_prep_note=row["training_prep_note"],
                manual_review_status=row["manual_review_status"],
                manual_keep_decision=row["manual_keep_decision"],
                exclude_from_train=row["exclude_from_train"],
                manual_review_note=row["manual_review_note"],
            )
        )
    return out


class Core9SequenceDataset(Dataset):
    def __init__(
        self,
        manifest_path: Path = DEFAULT_MANIFEST,
        split: str | None = None,
        include_excluded: bool = False,
    ):
        self.manifest_path = Path(manifest_path)
        self.rows = load_core9_training_manifest(
            manifest_path=self.manifest_path,
            split=split,
            include_excluded=include_excluded,
        )

    def __len__(self) -> int:
        return len(self.rows)

    def _load_npz(self, path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if not path.exists():
            raise FileNotFoundError(f"sequence npz not found: {path}")
        data = np.load(path)
        sequence_tensor = data["sequence_tensor"]
        temporal_mask = data["temporal_mask"]
        sequence_frame_indices_used = data["sequence_frame_indices_used"]
        return sequence_tensor, temporal_mask, sequence_frame_indices_used

    def _validate_arrays(
        self,
        row: Core9Row,
        sequence_tensor: np.ndarray,
        temporal_mask: np.ndarray,
        sequence_frame_indices_used: np.ndarray,
    ) -> None:
        if tuple(sequence_tensor.shape) != EXPECTED_SEQUENCE_SHAPE:
            raise ValueError(f"{row.sample_id}: bad sequence_tensor shape {sequence_tensor.shape}")
        if tuple(temporal_mask.shape) != EXPECTED_MASK_SHAPE:
            raise ValueError(f"{row.sample_id}: bad temporal_mask shape {temporal_mask.shape}")
        if tuple(sequence_frame_indices_used.shape) != EXPECTED_INDEX_SHAPE:
            raise ValueError(f"{row.sample_id}: bad sequence_frame_indices_used shape {sequence_frame_indices_used.shape}")
        if sequence_tensor.dtype != EXPECTED_SEQUENCE_DTYPE:
            raise ValueError(f"{row.sample_id}: bad sequence_tensor dtype {sequence_tensor.dtype}")
        if temporal_mask.dtype != EXPECTED_MASK_DTYPE:
            raise ValueError(f"{row.sample_id}: bad temporal_mask dtype {temporal_mask.dtype}")
        if sequence_frame_indices_used.dtype != EXPECTED_INDEX_DTYPE:
            raise ValueError(f"{row.sample_id}: bad sequence_frame_indices_used dtype {sequence_frame_indices_used.dtype}")

        valid_count = int(temporal_mask.sum())
        if valid_count != row.frame_count_used:
            raise ValueError(f"{row.sample_id}: frame_count_used mismatch {valid_count} != {row.frame_count_used}")

        valid_indices = sequence_frame_indices_used[temporal_mask.astype(bool)]
        padded_indices = sequence_frame_indices_used[~temporal_mask.astype(bool)]
        if np.any(valid_indices < 0):
            raise ValueError(f"{row.sample_id}: negative index inside valid region")
        if len(valid_indices) > 1 and np.any(np.diff(valid_indices) <= 0):
            raise ValueError(f"{row.sample_id}: non-monotonic valid frame indices")
        if len(valid_indices) != len(np.unique(valid_indices)):
            raise ValueError(f"{row.sample_id}: duplicate valid frame indices")
        if len(padded_indices) and not np.all(padded_indices == -1):
            raise ValueError(f"{row.sample_id}: invalid padding frame indices")
        if np.isnan(sequence_tensor).any():
            raise ValueError(f"{row.sample_id}: sequence_tensor contains NaN")
        if np.isinf(sequence_tensor).any():
            raise ValueError(f"{row.sample_id}: sequence_tensor contains Inf")

    def __getitem__(self, index: int) -> dict[str, object]:
        row = self.rows[index]
        sequence_path = resolve_legacy_path(row.sequence_output_path)
        sequence_tensor, temporal_mask, sequence_frame_indices_used = self._load_npz(sequence_path)
        self._validate_arrays(row, sequence_tensor, temporal_mask, sequence_frame_indices_used)

        return {
            "x": torch.from_numpy(sequence_tensor.copy()),
            "temporal_mask": torch.from_numpy(temporal_mask.copy()),
            "frame_indices": torch.from_numpy(sequence_frame_indices_used.copy()),
            "y": torch.tensor(row.class_index_9, dtype=torch.long),
            "y_core19": torch.tensor(row.class_index_19, dtype=torch.long),
            "sample_id": row.sample_id,
            "gloss": row.gloss,
            "review_flag": row.review_flag,
            "split_caveat_gloss": row.split_caveat_gloss,
            "manual_review_status": row.manual_review_status,
            "manual_keep_decision": row.manual_keep_decision,
            "training_prep_status": row.training_prep_status,
            "training_prep_note": row.training_prep_note,
            "sequence_output_path": row.sequence_output_path,
            "frame_count_original": row.frame_count_original,
            "frame_count_used": row.frame_count_used,
            "experiment_split": row.experiment_split,
        }
