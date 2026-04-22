from __future__ import annotations

import csv
import io
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from landmarks.core19_manifest_writer import atomic_write_bytes, sha1_file
from project_paths import PROJECT_ROOT, normalize_path_fields, resolve_legacy_path


ROOT = PROJECT_ROOT
REPORT_DIR = ROOT / "reports"
READY_MANIFEST = REPORT_DIR / "legacy" / "core19" / "core19_sequence_ready_manifest_candidates.csv"
OUTPUT_ROOT = ROOT / "outputs" / "sequences" / "core9_v1"

SEQUENCE_LENGTH = 96
SEQUENCE_DTYPE = np.float32
TEMPORAL_MASK_DTYPE = np.uint8
FRAME_INDEX_DTYPE = np.int32

CORE9_CLASS_INDEX = {
    "TEACHER": 0,
    "STUDENT": 1,
    "FAMILY": 2,
    "WANT": 3,
    "GO": 4,
    "LEARN": 5,
    "STUDY": 6,
    "WORK": 7,
    "SCHOOL": 8,
}

ALLOWED_SEQUENCE_STATUS = {"ready", "review", "holdout"}
ALLOWED_SEQUENCE_NOTES = {
    "low_risk_core9",
    "from_ready_manifest",
    "review_gloss_excluded",
    "holdout_gloss_excluded",
    "short_sequence_padded",
    "long_sequence_subsampled",
}

SEQUENCE_MANIFEST_FIELDS = [
    "sample_id",
    "gloss",
    "class_index_19",
    "class_index_9",
    "experiment_split",
    "landmark_output_path",
    "sequence_output_path",
    "sequence_length",
    "frame_count_original",
    "frame_count_used",
    "sequence_status",
    "sequence_note",
    "landmark_nonempty_frame_ratio",
    "missing_left_hand_ratio",
    "missing_right_hand_ratio",
    "missing_hand_ratio",
    "output_sha1",
]


@dataclass
class SequenceExportConfig:
    sequence_length: int = SEQUENCE_LENGTH
    output_root: Path = OUTPUT_ROOT


def load_ready_manifest(path: Path = READY_MANIFEST) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return [normalize_path_fields(row) for row in csv.DictReader(f)]


def compute_uniform_indices(raw_total: int, target_length: int) -> np.ndarray:
    if raw_total <= 0:
        return np.array([], dtype=FRAME_INDEX_DTYPE)
    if raw_total <= target_length:
        return np.arange(raw_total, dtype=FRAME_INDEX_DTYPE)
    out: list[int] = []
    used: set[int] = set()
    last_valid = raw_total - 1
    for i in range(target_length):
        idx = int(round(i * last_valid / (target_length - 1)))
        while idx in used and idx < last_valid:
            idx += 1
        if idx in used:
            idx = min(j for j in range(last_valid, -1, -1) if j not in used)
        used.add(idx)
        out.append(idx)
    out.sort()
    out[0] = 0
    out[-1] = last_valid
    for i in range(1, len(out)):
        if out[i] <= out[i - 1]:
            out[i] = min(last_valid, out[i - 1] + 1)
    out[-1] = last_valid
    return np.array(out, dtype=FRAME_INDEX_DTYPE)


def serialize_npz_bytes(sequence_tensor: np.ndarray, temporal_mask: np.ndarray, sequence_frame_indices_used: np.ndarray) -> bytes:
    bio = io.BytesIO()
    np.savez_compressed(
        bio,
        sequence_tensor=sequence_tensor.astype(SEQUENCE_DTYPE, copy=False),
        temporal_mask=temporal_mask.astype(TEMPORAL_MASK_DTYPE, copy=False),
        sequence_frame_indices_used=sequence_frame_indices_used.astype(FRAME_INDEX_DTYPE, copy=False),
    )
    return bio.getvalue()


def whitelist_sequence_notes(tags: set[str]) -> str:
    return ";".join(sorted(tag for tag in tags if tag in ALLOWED_SEQUENCE_NOTES))


def build_output_path(cfg: SequenceExportConfig, row: dict[str, str]) -> Path:
    return cfg.output_root / row["experiment_split"] / row["gloss"] / f"{row['sample_id']}.npz"


def export_sample(row: dict[str, str], cfg: SequenceExportConfig) -> dict[str, str]:
    if row["gloss"] not in CORE9_CLASS_INDEX:
        raise ValueError(f"gloss not in core9 mapping: {row['gloss']}")

    landmark_output_path = resolve_legacy_path(row["landmark_output_path"])
    landmark_npz = np.load(str(landmark_output_path))
    landmarks = landmark_npz["landmarks"]
    frame_indices = landmark_npz["frame_indices"]

    if landmarks.ndim != 3 or landmarks.shape[1:] != (75, 4):
        raise ValueError(f"bad landmark shape for {row['sample_id']}: {landmarks.shape}")
    if frame_indices.ndim != 1 or frame_indices.shape[0] != landmarks.shape[0]:
        raise ValueError(f"bad frame_indices shape for {row['sample_id']}: {frame_indices.shape}")

    frame_count_original = int(landmarks.shape[0])
    notes = {"low_risk_core9", "from_ready_manifest"}

    if frame_count_original < cfg.sequence_length:
        frame_count_used = frame_count_original
        sequence_tensor = np.zeros((cfg.sequence_length, 75, 4), dtype=SEQUENCE_DTYPE)
        temporal_mask = np.zeros((cfg.sequence_length,), dtype=TEMPORAL_MASK_DTYPE)
        sequence_frame_indices_used = np.full((cfg.sequence_length,), -1, dtype=FRAME_INDEX_DTYPE)
        if frame_count_original > 0:
            sequence_tensor[:frame_count_original] = landmarks.astype(SEQUENCE_DTYPE, copy=False)
            temporal_mask[:frame_count_original] = 1
            sequence_frame_indices_used[:frame_count_original] = frame_indices.astype(FRAME_INDEX_DTYPE, copy=False)
        notes.add("short_sequence_padded")
    elif frame_count_original > cfg.sequence_length:
        sample_indices = compute_uniform_indices(frame_count_original, cfg.sequence_length)
        frame_count_used = cfg.sequence_length
        sequence_tensor = landmarks[sample_indices].astype(SEQUENCE_DTYPE, copy=False)
        temporal_mask = np.ones((cfg.sequence_length,), dtype=TEMPORAL_MASK_DTYPE)
        sequence_frame_indices_used = frame_indices[sample_indices].astype(FRAME_INDEX_DTYPE, copy=False)
        notes.add("long_sequence_subsampled")
    else:
        frame_count_used = frame_count_original
        sequence_tensor = landmarks.astype(SEQUENCE_DTYPE, copy=False)
        temporal_mask = np.ones((cfg.sequence_length,), dtype=TEMPORAL_MASK_DTYPE)
        sequence_frame_indices_used = frame_indices.astype(FRAME_INDEX_DTYPE, copy=False)

    output_path = build_output_path(cfg, row)
    payload = serialize_npz_bytes(sequence_tensor, temporal_mask, sequence_frame_indices_used)
    atomic_write_bytes(output_path, payload)
    output_sha1 = sha1_file(output_path)

    sequence_note = whitelist_sequence_notes(notes)
    if sequence_note is None:
        sequence_note = ""

    manifest_row = {
        "sample_id": row["sample_id"],
        "gloss": row["gloss"],
        "class_index_19": row["class_index_19"],
        "class_index_9": str(CORE9_CLASS_INDEX[row["gloss"]]),
        "experiment_split": row["experiment_split"],
        "landmark_output_path": str(landmark_output_path),
        "sequence_output_path": str(output_path),
        "sequence_length": str(cfg.sequence_length),
        "frame_count_original": str(frame_count_original),
        "frame_count_used": str(frame_count_used),
        "sequence_status": "ready",
        "sequence_note": sequence_note,
        "landmark_nonempty_frame_ratio": row["landmark_nonempty_frame_ratio"],
        "missing_left_hand_ratio": row["missing_left_hand_ratio"],
        "missing_right_hand_ratio": row["missing_right_hand_ratio"],
        "missing_hand_ratio": row["missing_hand_ratio"],
        "output_sha1": output_sha1,
    }
    return manifest_row
