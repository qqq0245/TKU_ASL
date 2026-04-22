from __future__ import annotations

import csv
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "outputs" / "sequences" / "core9_v1" / "manifests" / "core9_v1_sequence_manifest.csv"
CLASS_MAPPING = ROOT / "reports" / "core9_v1_class_mapping.csv"
SUMMARY = ROOT / "reports" / "core9_v1_sequence_export_summary.csv"
REPORT_IN = ROOT / "reports" / "core9_v1_sequence_export_report.md"

OUT_OVERVIEW = ROOT / "reports" / "core9_v1_sequence_quality_overview.csv"
OUT_GLOSS_SUMMARY = ROOT / "reports" / "core9_v1_sequence_gloss_quality_summary.csv"
OUT_SPLIT_SUMMARY = ROOT / "reports" / "core9_v1_sequence_split_ready_summary.csv"
OUT_SUSPICIOUS = ROOT / "reports" / "core9_v1_sequence_suspicious_samples.csv"
OUT_REPORT = ROOT / "reports" / "core9_v1_sequence_quality_report.md"

EXPECTED_TENSOR_SHAPE = (96, 75, 4)
EXPECTED_MASK_SHAPE = (96,)
EXPECTED_INDICES_SHAPE = (96,)
EXPECTED_TENSOR_DTYPE = "float32"
EXPECTED_MASK_DTYPE = "uint8"
EXPECTED_INDICES_DTYPE = "int32"


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def as_int(row: dict[str, str], key: str) -> int:
    return int(row[key])


def as_float(row: dict[str, str], key: str) -> float:
    return float(row[key])


def qa_one(row: dict[str, str]) -> dict[str, str]:
    path = Path(row["sequence_output_path"])
    data = np.load(path)
    sequence_tensor = data["sequence_tensor"]
    temporal_mask = data["temporal_mask"]
    frame_indices = data["sequence_frame_indices_used"]

    frame_count_used = as_int(row, "frame_count_used")
    frame_count_original = as_int(row, "frame_count_original")
    note_tags = {tag for tag in row["sequence_note"].split(";") if tag}

    errors: list[str] = []
    suspicious_notes: list[str] = []

    tensor_shape = "x".join(map(str, sequence_tensor.shape))
    mask_shape = "x".join(map(str, temporal_mask.shape))
    indices_shape = "x".join(map(str, frame_indices.shape))
    tensor_dtype = str(sequence_tensor.dtype)
    mask_dtype = str(temporal_mask.dtype)
    indices_dtype = str(frame_indices.dtype)

    if tuple(sequence_tensor.shape) != EXPECTED_TENSOR_SHAPE:
        errors.append("bad_tensor_shape")
    if tuple(temporal_mask.shape) != EXPECTED_MASK_SHAPE:
        errors.append("bad_mask_shape")
    if tuple(frame_indices.shape) != EXPECTED_INDICES_SHAPE:
        errors.append("bad_frame_indices_shape")
    if tensor_dtype != EXPECTED_TENSOR_DTYPE:
        errors.append("bad_tensor_dtype")
    if mask_dtype != EXPECTED_MASK_DTYPE:
        errors.append("bad_mask_dtype")
    if indices_dtype != EXPECTED_INDICES_DTYPE:
        errors.append("bad_frame_indices_dtype")

    temporal_mask_sum = int(temporal_mask.sum())
    padding_count = int(len(temporal_mask) - temporal_mask_sum)
    if temporal_mask_sum != frame_count_used:
        errors.append("mask_sum_mismatch")

    valid_indices = frame_indices[temporal_mask.astype(bool)]
    padded_indices = frame_indices[~temporal_mask.astype(bool)]
    has_negative_indices_outside_padding = bool(np.any(valid_indices < 0))
    has_nonmonotonic_indices = bool(len(valid_indices) > 1 and np.any(np.diff(valid_indices) <= 0))
    has_duplicate_valid_indices = bool(len(valid_indices) != len(np.unique(valid_indices)))
    has_nan = bool(np.isnan(sequence_tensor).any())
    has_inf = bool(np.isinf(sequence_tensor).any())

    if has_negative_indices_outside_padding:
        errors.append("negative_index_in_valid_region")
    if has_nonmonotonic_indices:
        errors.append("nonmonotonic_valid_indices")
    if has_duplicate_valid_indices:
        errors.append("duplicate_valid_indices")
    if has_nan:
        errors.append("tensor_has_nan")
    if has_inf:
        errors.append("tensor_has_inf")
    if padding_count > 0 and len(padded_indices) and not np.all(padded_indices == -1):
        errors.append("bad_padding_indices")
    if padding_count == 0 and np.any(frame_indices < 0):
        errors.append("unexpected_negative_indices_without_padding")

    if "long_sequence_subsampled" in note_tags:
        if frame_count_original <= 96:
            errors.append("tag_long_sequence_subsampled_but_not_long")
        if len(valid_indices) != 96:
            errors.append("long_sequence_used_count_not_96")
        if len(valid_indices) and int(valid_indices[0]) != 0:
            errors.append("subsample_first_frame_not_preserved")
        if len(valid_indices) and int(valid_indices[-1]) != frame_count_original - 1:
            errors.append("subsample_last_frame_not_preserved")
    if "short_sequence_padded" in note_tags:
        if frame_count_original >= 96:
            errors.append("tag_short_sequence_padded_but_not_short")
        if padding_count != 96 - frame_count_used:
            errors.append("padding_count_mismatch")
    if frame_count_used > frame_count_original:
        errors.append("frame_count_used_exceeds_original")
    if padding_count > 40:
        suspicious_notes.append("heavy_padding")
    if frame_count_used < 48:
        suspicious_notes.append("very_short_valid_sequence")

    qa_status = "pass" if not errors else "fail"
    qa_note_parts = errors or suspicious_notes or ["ok"]

    return {
        "sample_id": row["sample_id"],
        "gloss": row["gloss"],
        "class_index_9": row["class_index_9"],
        "experiment_split": row["experiment_split"],
        "sequence_output_path": row["sequence_output_path"],
        "tensor_shape": tensor_shape,
        "tensor_dtype": tensor_dtype,
        "mask_shape": mask_shape,
        "mask_dtype": mask_dtype,
        "frame_indices_shape": indices_shape,
        "frame_indices_dtype": indices_dtype,
        "frame_count_used": row["frame_count_used"],
        "temporal_mask_sum": str(temporal_mask_sum),
        "padding_count": str(padding_count),
        "has_negative_indices_outside_padding": "yes" if has_negative_indices_outside_padding else "no",
        "has_nonmonotonic_indices": "yes" if has_nonmonotonic_indices else "no",
        "has_duplicate_valid_indices": "yes" if has_duplicate_valid_indices else "no",
        "has_nan": "yes" if has_nan else "no",
        "has_inf": "yes" if has_inf else "no",
        "qa_status": qa_status,
        "qa_note": "; ".join(qa_note_parts),
    }


def gloss_readiness_level(rows: list[dict[str, str]]) -> tuple[str, str]:
    qa_fail_count = sum(1 for r in rows if r["qa_status"] == "fail")
    split_counts = Counter(r["experiment_split"] for r in rows)
    long_count = sum(1 for r in rows if "long_sequence_subsampled" in r["sequence_note"].split(";"))
    short_count = sum(1 for r in rows if "short_sequence_padded" in r["sequence_note"].split(";"))
    mean_padding = statistics.mean(int(r["padding_count"]) for r in rows) if rows else 0.0
    if qa_fail_count > 0:
        return "holdout_for_now", "has QA failures"
    if split_counts["val"] == 0 or split_counts["test"] == 0:
        return "review_before_training_prep", "split sparse for training interpretation"
    if mean_padding > 30 or long_count == 0 and short_count == len(rows):
        return "review_before_training_prep", "all-short or heavy-padding dominant"
    return "ready_for_training_prep", "no blocking QA issue"


def main() -> int:
    manifest_rows = load_csv(MANIFEST)
    qa_rows = [qa_one(row) for row in manifest_rows]

    qa_lookup = {row["sample_id"]: row for row in qa_rows}
    merged_rows = []
    for row in manifest_rows:
        merged = dict(row)
        merged.update(qa_lookup[row["sample_id"]])
        merged_rows.append(merged)

    write_csv(
        OUT_OVERVIEW,
        [
            "sample_id",
            "gloss",
            "class_index_9",
            "experiment_split",
            "sequence_output_path",
            "tensor_shape",
            "tensor_dtype",
            "mask_shape",
            "mask_dtype",
            "frame_indices_shape",
            "frame_indices_dtype",
            "frame_count_used",
            "temporal_mask_sum",
            "padding_count",
            "has_negative_indices_outside_padding",
            "has_nonmonotonic_indices",
            "has_duplicate_valid_indices",
            "has_nan",
            "has_inf",
            "qa_status",
            "qa_note",
        ],
        qa_rows,
    )

    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in merged_rows:
        grouped[row["gloss"]].append(row)

    gloss_rows = []
    split_rows = []
    suspicious_rows = []
    for gloss, rows in sorted(grouped.items(), key=lambda item: int(item[1][0]["class_index_9"])):
        split_counts = Counter(r["experiment_split"] for r in rows)
        mean_used = statistics.mean(int(r["frame_count_used"]) for r in rows)
        mean_padding = statistics.mean(int(r["padding_count"]) for r in rows)
        long_count = sum(1 for r in rows if "long_sequence_subsampled" in r["sequence_note"].split(";"))
        short_count = sum(1 for r in rows if "short_sequence_padded" in r["sequence_note"].split(";"))
        qa_fail_count = sum(1 for r in rows if r["qa_status"] == "fail")
        split_notes = []
        if split_counts["val"] == 0:
            split_notes.append("val missing")
        if split_counts["test"] == 0:
            split_notes.append("test missing")
        if split_counts["val"] == 1:
            split_notes.append("val scarce")
        if split_counts["test"] == 1:
            split_notes.append("test scarce")
        split_risk_note = "; ".join(dict.fromkeys(split_notes)) if split_notes else "no major split warning"
        readiness_level, readiness_note = gloss_readiness_level(rows)
        gloss_rows.append(
            {
                "gloss": gloss,
                "class_index_9": rows[0]["class_index_9"],
                "sample_count": str(len(rows)),
                "train_dev_count": str(split_counts["train_dev"]),
                "val_count": str(split_counts["val"]),
                "test_count": str(split_counts["test"]),
                "mean_frame_count_used": f"{mean_used:.2f}",
                "mean_padding_count": f"{mean_padding:.2f}",
                "long_sequence_subsampled_count": str(long_count),
                "short_sequence_padded_count": str(short_count),
                "qa_fail_count": str(qa_fail_count),
                "split_risk_note": split_risk_note,
                "readiness_level": readiness_level,
            }
        )
        split_rows.append(
            {
                "row_type": "gloss",
                "gloss": gloss,
                "class_index_9": rows[0]["class_index_9"],
                "train_dev_count": str(split_counts["train_dev"]),
                "val_count": str(split_counts["val"]),
                "test_count": str(split_counts["test"]),
                "split_risk_note": split_risk_note,
                "training_prep_entry_judgment": readiness_note,
            }
        )

        mean_gloss_used = mean_used
        for row in rows:
            reasons = []
            if row["qa_status"] == "fail":
                reasons.append("qa_fail")
            if int(row["temporal_mask_sum"]) != int(row["frame_count_used"]):
                reasons.append("mask_frame_count_mismatch")
            if row["has_negative_indices_outside_padding"] == "yes":
                reasons.append("negative_index_in_valid_region")
            if row["has_nonmonotonic_indices"] == "yes":
                reasons.append("nonmonotonic_indices")
            if row["has_duplicate_valid_indices"] == "yes":
                reasons.append("duplicate_valid_indices")
            if row["has_nan"] == "yes" or row["has_inf"] == "yes":
                reasons.append("nan_or_inf")
            if abs(int(row["frame_count_used"]) - mean_gloss_used) >= 28:
                reasons.append("gloss_length_outlier")
            if int(row["padding_count"]) >= 48:
                reasons.append("heavy_padding")
            if reasons:
                suspicious_rows.append(
                    {
                        "sample_id": row["sample_id"],
                        "gloss": row["gloss"],
                        "experiment_split": row["experiment_split"],
                        "landmark_output_path": row["landmark_output_path"],
                        "sequence_output_path": row["sequence_output_path"],
                        "reason": "; ".join(reasons),
                        "key_metrics": (
                            f"frame_count_used={row['frame_count_used']}; temporal_mask_sum={row['temporal_mask_sum']}; "
                            f"padding_count={row['padding_count']}; qa_note={row['qa_note']}"
                        ),
                        "suggested_action": "review before training prep" if "qa_fail" not in reasons else "exclude until fixed",
                    }
                )

    overall_fail = sum(1 for r in qa_rows if r["qa_status"] == "fail")
    exclusion_count = sum(1 for r in suspicious_rows if r["suggested_action"] == "exclude until fixed")
    split_counts_total = Counter(r["experiment_split"] for r in manifest_rows)
    val_zero = [r["gloss"] for r in gloss_rows if r["val_count"] == "0"]
    test_zero = [r["gloss"] for r in gloss_rows if r["test_count"] == "0"]
    weak_glosses = [r["gloss"] for r in gloss_rows if "scarce" in r["split_risk_note"] or "missing" in r["split_risk_note"]]

    write_csv(
        OUT_GLOSS_SUMMARY,
        [
            "gloss",
            "class_index_9",
            "sample_count",
            "train_dev_count",
            "val_count",
            "test_count",
            "mean_frame_count_used",
            "mean_padding_count",
            "long_sequence_subsampled_count",
            "short_sequence_padded_count",
            "qa_fail_count",
            "split_risk_note",
            "readiness_level",
        ],
        gloss_rows,
    )
    write_csv(
        OUT_SPLIT_SUMMARY,
        [
            "split_or_gloss",
            "row_type",
            "class_index_9",
            "train_dev_count",
            "val_count",
            "test_count",
            "split_risk_note",
            "training_prep_entry_judgment",
        ],
        [
            {
                "split_or_gloss": "__total__",
                "row_type": "total",
                "class_index_9": "",
                "train_dev_count": str(split_counts_total["train_dev"]),
                "val_count": str(split_counts_total["val"]),
                "test_count": str(split_counts_total["test"]),
                "split_risk_note": "full core9_v1 totals",
                "training_prep_entry_judgment": "usable for training prep with split caveats",
            },
            *[
                {
                    "split_or_gloss": row["gloss"],
                    "row_type": row["row_type"],
                    "class_index_9": row["class_index_9"],
                    "train_dev_count": row["train_dev_count"],
                    "val_count": row["val_count"],
                    "test_count": row["test_count"],
                    "split_risk_note": row["split_risk_note"],
                    "training_prep_entry_judgment": row["training_prep_entry_judgment"],
                }
                for row in split_rows
            ],
        ],
    )
    write_csv(
        OUT_SUSPICIOUS,
        [
            "sample_id",
            "gloss",
            "experiment_split",
            "landmark_output_path",
            "sequence_output_path",
            "reason",
            "key_metrics",
            "suggested_action",
        ],
        suspicious_rows,
    )

    lines = [
        "# Core9 v1 Sequence Quality Report",
        "",
        "## Overall QA",
        "",
        f"- total samples checked: `{len(manifest_rows)}`",
        f"- QA pass count: `{len(manifest_rows) - overall_fail}`",
        f"- QA fail count: `{overall_fail}`",
        f"- train_dev / val / test totals: `{split_counts_total['train_dev']} / {split_counts_total['val']} / {split_counts_total['test']}`",
        "",
        "## Format And Integrity",
        "",
        "- sequence tensor shape/dtype checked against `96 x 75 x 4 / float32`.",
        "- temporal mask shape/dtype checked against `96 / uint8`.",
        "- frame index shape/dtype checked against `96 / int32`.",
        "- padding indices checked to be `-1` only inside padding region.",
        "- valid indices checked for monotonic increase and duplicate absence.",
        "- NaN / Inf checked across all exported tensors.",
        "",
        "## Findings",
        "",
        f"- format or corruption failures: `{'none' if overall_fail == 0 else overall_fail}`",
        f"- glosses with val=0: `{', '.join(val_zero) if val_zero else 'none'}`",
        f"- glosses with test=0: `{', '.join(test_zero) if test_zero else 'none'}`",
        f"- split-weak glosses: `{', '.join(weak_glosses) if weak_glosses else 'none'}`",
        f"- suspicious sample count: `{len(suspicious_rows)}`",
        "",
        "## Interpretation",
        "",
        "- this dataset is structurally clean if QA failures remain zero.",
        "- main residual risk is split weakness, not export corruption.",
        "- val/test should still be treated as light engineering checks, not formal benchmark splits.",
        "",
        "## Recommendation",
        "",
        f"- core9_v1 training-prep entrance judgment: `{'yes' if overall_fail == 0 else 'no'}`",
        f"- sample exclusion needed before training prep: `{'yes' if exclusion_count > 0 else 'no'}`",
        "- next best step: finalize a training-prep manifest that keeps QA-pass samples and preserves split caveats.",
        "",
        "## Direct Answers",
        "",
        f"- core9_v1 sequence dataset 是否已可進入訓練前主入口：`{'yes' if overall_fail == 0 else 'no'}`",
        f"- 是否需要先排除部分樣本：`{'yes' if exclusion_count > 0 else 'no'}`",
        "- 是否需要先調整 split 解讀方式：`yes`",
        f"- 下一步是否應進入「訓練前資料入口定稿」：`{'yes' if overall_fail == 0 else 'no'}`",
    ]
    OUT_REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(OUT_OVERVIEW)
    print(OUT_GLOSS_SUMMARY)
    print(OUT_SPLIT_SUMMARY)
    print(OUT_SUSPICIOUS)
    print(OUT_REPORT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
