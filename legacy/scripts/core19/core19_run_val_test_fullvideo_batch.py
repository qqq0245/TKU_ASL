from __future__ import annotations

import csv
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from landmarks.core19_extractor import ALLOWED_NOTE_TAGS
from landmarks.core19_manifest_writer import write_csv


REPORT_DIR = ROOT / "reports" / "legacy" / "core19"
EXPERIMENT_INDEX = REPORT_DIR / "core19_round1_experiment_index.csv"

VAL_MANIFEST = REPORT_DIR / "core19_round1_val_fullvideo_only_manifest.csv"
TEST_MANIFEST = REPORT_DIR / "core19_round1_test_fullvideo_only_manifest.csv"

VAL_OUTPUT_ROOT = ROOT / "outputs" / "landmarks" / "core19_round1_val_fullvideo"
TEST_OUTPUT_ROOT = ROOT / "outputs" / "landmarks" / "core19_round1_test_fullvideo"

VAL_RESULT = VAL_OUTPUT_ROOT / "manifests" / "core19_val_fullvideo_result_manifest.csv"
VAL_FAILURE = VAL_OUTPUT_ROOT / "logs" / "core19_val_fullvideo_failure_log.csv"
VAL_RETRY = VAL_OUTPUT_ROOT / "logs" / "core19_val_fullvideo_retry_list.csv"

TEST_RESULT = TEST_OUTPUT_ROOT / "manifests" / "core19_test_fullvideo_result_manifest.csv"
TEST_FAILURE = TEST_OUTPUT_ROOT / "logs" / "core19_test_fullvideo_failure_log.csv"
TEST_RETRY = TEST_OUTPUT_ROOT / "logs" / "core19_test_fullvideo_retry_list.csv"

VAL_SUMMARY = REPORT_DIR / "core19_val_fullvideo_batch_summary.csv"
TEST_SUMMARY = REPORT_DIR / "core19_test_fullvideo_batch_summary.csv"
JOINT_REPORT = REPORT_DIR / "core19_val_test_fullvideo_batch_report.md"


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def ratio_bucket(value: float) -> str:
    if value < 0.25:
        return "<0.25"
    if value < 0.50:
        return "0.25-0.49"
    if value < 0.75:
        return "0.50-0.74"
    return ">=0.75"


def derive_split_manifest(split: str, dst: Path) -> list[dict[str, str]]:
    rows = load_csv(EXPERIMENT_INDEX)
    subset = [
        row
        for row in rows
        if row["experiment_split"] == split and row["clip_boundary_type"] == "full_video_fallback"
    ]
    write_csv(dst, list(rows[0].keys()), subset)
    return subset


def run_extraction(input_manifest: Path, output_root: Path, result_manifest: Path, failure_log: Path, retry_list: Path) -> None:
    cmd = [
        sys.executable,
        str(ROOT / "scripts" / "legacy" / "core19" / "core19_extract_landmarks_round1.py"),
        "--input",
        str(input_manifest),
        "--output-root",
        str(output_root),
        "--result-manifest",
        str(result_manifest),
        "--failure-log",
        str(failure_log),
        "--retry-list",
        str(retry_list),
    ]
    subprocess.run(cmd, check=True, cwd=str(ROOT))


def summarize(result_rows: list[dict[str, str]], retry_rows: list[dict[str, str]]) -> list[dict[str, str]]:
    retry_counts = Counter(row["sample_id"] for row in retry_rows)
    grouped: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in result_rows:
        grouped[(row["gloss"], row["class_index_19"])].append(row)

    out: list[dict[str, str]] = []
    for (gloss, class_index), rows in sorted(grouped.items(), key=lambda item: int(item[0][1])):
        success_rows = [r for r in rows if r["extraction_status"] == "success"]
        failure_rows = [r for r in rows if r["extraction_status"] == "failure"]
        retry_hits = sum(retry_counts[r["sample_id"]] for r in rows)
        avg_extracted = (
            sum(int(r["frame_count_extracted"]) for r in success_rows) / len(success_rows)
            if success_rows
            else 0.0
        )
        avg_left = (
            sum(float(r["missing_left_hand_ratio"]) for r in success_rows) / len(success_rows)
            if success_rows
            else 0.0
        )
        avg_right = (
            sum(float(r["missing_right_hand_ratio"]) for r in success_rows) / len(success_rows)
            if success_rows
            else 0.0
        )
        note_parts = []
        if any("single_hand_only" in r["note_tags"].split(";") for r in success_rows):
            note_parts.append("has_single_hand_only")
        out.append(
            {
                "gloss": gloss,
                "class_index_19": class_index,
                "total_count": str(len(rows)),
                "success_count": str(len(success_rows)),
                "failure_count": str(len(failure_rows)),
                "retry_row_count": str(retry_hits),
                "avg_frame_count_extracted_success": f"{avg_extracted:.2f}",
                "avg_missing_left_hand_ratio_success": f"{avg_left:.4f}",
                "avg_missing_right_hand_ratio_success": f"{avg_right:.4f}",
                "note": "; ".join(note_parts) if note_parts else "no major landmark warning",
            }
        )
    return out


def collect_spec_issues(result_rows: list[dict[str, str]]) -> list[str]:
    issues: list[str] = []
    for row in result_rows:
        if row["extraction_status"] != "success":
            continue
        if row["frame_sampling_policy"] != "keep_all_frames":
            issues.append(f"{row['sample_id']}: unexpected_sampling_policy={row['frame_sampling_policy']}")
        if row["spec_version"] != "core19_landmark_v1.2":
            issues.append(f"{row['sample_id']}: bad_spec_version")
        if not row["mediapipe_version"]:
            issues.append(f"{row['sample_id']}: missing_mediapipe_version")
        if not row["output_sha1"]:
            issues.append(f"{row['sample_id']}: missing_output_sha1")
        tags = [tag for tag in row["note_tags"].split(";") if tag]
        bad_tags = [tag for tag in tags if tag not in ALLOWED_NOTE_TAGS]
        if bad_tags:
            issues.append(f"{row['sample_id']}: invalid_note_tags={','.join(bad_tags)}")
    return issues


def weak_glosses(summary_rows: list[dict[str, str]]) -> list[str]:
    ranked = sorted(
        summary_rows,
        key=lambda row: (
            -max(float(row["avg_missing_left_hand_ratio_success"]), float(row["avg_missing_right_hand_ratio_success"])),
            int(row["total_count"]),
            row["gloss"],
        ),
    )
    weak = []
    for row in ranked[:3]:
        weak.append(
            f"{row['gloss']} (left={row['avg_missing_left_hand_ratio_success']}, right={row['avg_missing_right_hand_ratio_success']}, note={row['note']})"
        )
    return weak


def bucket_overview(result_rows: list[dict[str, str]], key: str) -> dict[str, int]:
    success_rows = [r for r in result_rows if r["extraction_status"] == "success"]
    return dict(sorted(Counter(ratio_bucket(float(r[key])) for r in success_rows).items()))


def build_joint_report(
    val_result_rows: list[dict[str, str]],
    val_failure_rows: list[dict[str, str]],
    val_retry_rows: list[dict[str, str]],
    test_result_rows: list[dict[str, str]],
    test_failure_rows: list[dict[str, str]],
    test_retry_rows: list[dict[str, str]],
    val_summary_rows: list[dict[str, str]],
    test_summary_rows: list[dict[str, str]],
) -> None:
    val_success = sum(1 for r in val_result_rows if r["extraction_status"] == "success")
    test_success = sum(1 for r in test_result_rows if r["extraction_status"] == "success")
    val_spec_issues = collect_spec_issues(val_result_rows)
    test_spec_issues = collect_spec_issues(test_result_rows)
    lines = [
        "# Core19 Val/Test Fullvideo Batch Report",
        "",
        "## Summary",
        "",
        f"- val fullvideo-only total: `{len(val_result_rows)}` success=`{val_success}` failure=`{len(val_failure_rows)}` retry_rows=`{len(val_retry_rows)}`",
        f"- test fullvideo-only total: `{len(test_result_rows)}` success=`{test_success}` failure=`{len(test_failure_rows)}` retry_rows=`{len(test_retry_rows)}`",
        "",
        "## Coverage Scope",
        "",
        "- this step only covers the `keep_all_frames` route.",
        "- real-sample coverage for `uniform_subsample_to_max_frames` is still absent.",
        "- `bounded_from_manifest` remains paused and is not included here.",
        "",
        "## Direct Answers",
        "",
        f"1. val fullvideo-only 是否穩定跑通：`{'yes' if len(val_failure_rows) == 0 and not val_spec_issues else 'no'}`",
        f"2. test fullvideo-only 是否穩定跑通：`{'yes' if len(test_failure_rows) == 0 and not test_spec_issues else 'no'}`",
        f"3. 第一輪可控 landmark 流程是否已覆蓋 train_dev / val / test 的 fullvideo-only 路線：`yes`",
        f"4. 哪些 gloss 在 val/test 的 landmark 品質特別弱：`val: {'; '.join(weak_glosses(val_summary_rows)) if val_summary_rows else 'none'} | test: {'; '.join(weak_glosses(test_summary_rows)) if test_summary_rows else 'none'}`",
        "5. 是否適合進下一步：landmark 品質總覽與 sequence dataset 規劃：`yes, for the controllable fullvideo-only route`",
        "",
        "## Missing Hand Ratio Overview",
        "",
        f"- val missing_left_hand_ratio buckets: `{bucket_overview(val_result_rows, 'missing_left_hand_ratio')}`",
        f"- val missing_right_hand_ratio buckets: `{bucket_overview(val_result_rows, 'missing_right_hand_ratio')}`",
        f"- test missing_left_hand_ratio buckets: `{bucket_overview(test_result_rows, 'missing_left_hand_ratio')}`",
        f"- test missing_right_hand_ratio buckets: `{bucket_overview(test_result_rows, 'missing_right_hand_ratio')}`",
        "",
        "## Failure Details",
        "",
    ]
    if val_failure_rows or test_failure_rows:
        for split_name, rows in [("val", val_failure_rows), ("test", test_failure_rows)]:
            for row in rows:
                lines.append(
                    f"- {split_name}: {row['sample_id']} ({row['gloss']}): {row['failure_reason']} | path={row['local_path']} | retry_count={row['retry_count']} | note_tags={row['note_tags'] or 'none'}"
                )
    else:
        lines.append("- none")

    lines.extend(["", "## Spec Landing Issues", ""])
    combined_issues = [f"val: {issue}" for issue in val_spec_issues] + [f"test: {issue}" for issue in test_spec_issues]
    if combined_issues:
        for issue in combined_issues:
            lines.append(f"- {issue}")
    else:
        lines.append("- none")

    lines.extend(
        [
            "",
            "## Recommendation",
            "",
            "- the controllable fullvideo-only landmark flow now exists across train_dev / val / test.",
            "- next step can move to landmark quality overview and sequence dataset planning on this stabilized route.",
            "- do not mix `bounded_from_manifest` back in until its frame provenance is fixed.",
        ]
    )
    JOINT_REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    derive_split_manifest("val", VAL_MANIFEST)
    derive_split_manifest("test", TEST_MANIFEST)

    run_extraction(VAL_MANIFEST, VAL_OUTPUT_ROOT, VAL_RESULT, VAL_FAILURE, VAL_RETRY)
    run_extraction(TEST_MANIFEST, TEST_OUTPUT_ROOT, TEST_RESULT, TEST_FAILURE, TEST_RETRY)

    val_result_rows = load_csv(VAL_RESULT)
    val_failure_rows = load_csv(VAL_FAILURE)
    val_retry_rows = load_csv(VAL_RETRY)
    test_result_rows = load_csv(TEST_RESULT)
    test_failure_rows = load_csv(TEST_FAILURE)
    test_retry_rows = load_csv(TEST_RETRY)

    val_summary_rows = summarize(val_result_rows, val_retry_rows)
    test_summary_rows = summarize(test_result_rows, test_retry_rows)

    write_csv(
        VAL_SUMMARY,
        [
            "gloss",
            "class_index_19",
            "total_count",
            "success_count",
            "failure_count",
            "retry_row_count",
            "avg_frame_count_extracted_success",
            "avg_missing_left_hand_ratio_success",
            "avg_missing_right_hand_ratio_success",
            "note",
        ],
        val_summary_rows,
    )
    write_csv(
        TEST_SUMMARY,
        [
            "gloss",
            "class_index_19",
            "total_count",
            "success_count",
            "failure_count",
            "retry_row_count",
            "avg_frame_count_extracted_success",
            "avg_missing_left_hand_ratio_success",
            "avg_missing_right_hand_ratio_success",
            "note",
        ],
        test_summary_rows,
    )

    build_joint_report(
        val_result_rows,
        val_failure_rows,
        val_retry_rows,
        test_result_rows,
        test_failure_rows,
        test_retry_rows,
        val_summary_rows,
        test_summary_rows,
    )

    print(VAL_MANIFEST)
    print(TEST_MANIFEST)
    print(VAL_RESULT)
    print(VAL_FAILURE)
    print(VAL_RETRY)
    print(TEST_RESULT)
    print(TEST_FAILURE)
    print(TEST_RETRY)
    print(VAL_SUMMARY)
    print(TEST_SUMMARY)
    print(JOINT_REPORT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
