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
INPUT_MANIFEST = REPORT_DIR / "core19_round1_train_dev_fullvideo_only_manifest.csv"
OUTPUT_ROOT = ROOT / "outputs" / "landmarks" / "core19_round1_train_dev_fullvideo"
RESULT_MANIFEST = OUTPUT_ROOT / "manifests" / "core19_train_dev_fullvideo_result_manifest.csv"
FAILURE_LOG = OUTPUT_ROOT / "logs" / "core19_train_dev_fullvideo_failure_log.csv"
RETRY_LIST = OUTPUT_ROOT / "logs" / "core19_train_dev_fullvideo_retry_list.csv"
SUMMARY_CSV = REPORT_DIR / "core19_train_dev_fullvideo_batch_summary.csv"
REPORT_MD = REPORT_DIR / "core19_train_dev_fullvideo_batch_report.md"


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


def run_extraction() -> None:
    cmd = [
        sys.executable,
        str(ROOT / "scripts" / "legacy" / "core19" / "core19_extract_landmarks_round1.py"),
        "--input",
        str(INPUT_MANIFEST),
        "--output-root",
        str(OUTPUT_ROOT),
        "--result-manifest",
        str(RESULT_MANIFEST),
        "--failure-log",
        str(FAILURE_LOG),
        "--retry-list",
        str(RETRY_LIST),
    ]
    subprocess.run(cmd, check=True, cwd=str(ROOT))


def build_summary(result_rows: list[dict[str, str]], retry_rows: list[dict[str, str]]) -> list[dict[str, str]]:
    retry_counts = Counter(row["sample_id"] for row in retry_rows)
    grouped: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in result_rows:
        grouped[(row["gloss"], row["class_index_19"])].append(row)

    summary_rows: list[dict[str, str]] = []
    for (gloss, class_index), rows in sorted(grouped.items(), key=lambda item: int(item[0][1])):
        success_rows = [r for r in rows if r["extraction_status"] == "success"]
        failure_rows = [r for r in rows if r["extraction_status"] == "failure"]
        retry_hits = sum(retry_counts[r["sample_id"]] for r in rows)
        avg_extracted = (
            sum(int(r["frame_count_extracted"]) for r in success_rows) / len(success_rows)
            if success_rows
            else 0.0
        )
        summary_rows.append(
            {
                "gloss": gloss,
                "class_index_19": class_index,
                "total_count": str(len(rows)),
                "success_count": str(len(success_rows)),
                "failure_count": str(len(failure_rows)),
                "retry_row_count": str(retry_hits),
                "avg_frame_count_extracted_success": f"{avg_extracted:.2f}",
            }
        )
    return summary_rows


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


def build_report(result_rows: list[dict[str, str]], failure_rows: list[dict[str, str]], retry_rows: list[dict[str, str]]) -> None:
    success_rows = [r for r in result_rows if r["extraction_status"] == "success"]
    spec_issues = collect_spec_issues(result_rows)
    avg_extracted = (
        sum(int(r["frame_count_extracted"]) for r in success_rows) / len(success_rows)
        if success_rows
        else 0.0
    )
    left_buckets = Counter(ratio_bucket(float(r["missing_left_hand_ratio"])) for r in success_rows)
    right_buckets = Counter(ratio_bucket(float(r["missing_right_hand_ratio"])) for r in success_rows)
    failure_by_error = Counter(row["last_error_type"] for row in failure_rows)

    grouped: dict[str, dict[str, int]] = defaultdict(lambda: {"success": 0, "failure": 0})
    for row in result_rows:
        grouped[row["gloss"]][row["extraction_status"]] += 1

    lines = [
        "# Core19 Train Dev Fullvideo Batch Report",
        "",
        "## Summary",
        "",
        f"- batch scope: `train_dev_fullvideo_only`",
        f"- total samples: `{len(result_rows)}`",
        f"- success count: `{len(success_rows)}`",
        f"- failure count: `{sum(1 for r in result_rows if r['extraction_status']=='failure')}`",
        f"- retry row count: `{len(retry_rows)}`",
        f"- average frame_count_extracted (success only): `{avg_extracted:.2f}`",
        "",
        "## Coverage Scope",
        "",
        "- this batch only covers `keep_all_frames`.",
        "- real-sample coverage for `uniform_subsample_to_max_frames` is still absent.",
        "- these results validate the batch extraction flow for the current `train_dev_fullvideo_only` subset, not every extractor branch in v1.2.",
        "",
        "## Missing Hand Ratio Overview",
        "",
        f"- missing_left_hand_ratio buckets: `{dict(sorted(left_buckets.items()))}`",
        f"- missing_right_hand_ratio buckets: `{dict(sorted(right_buckets.items()))}`",
        "",
        "## Gloss Success / Failure",
        "",
    ]
    for gloss in sorted(grouped, key=lambda g: next(int(r['class_index_19']) for r in result_rows if r['gloss'] == g)):
        counts = grouped[gloss]
        lines.append(f"- {gloss}: success={counts['success']} failure={counts['failure']}")

    lines.extend(
        [
            "",
            "## Failure Details",
            "",
        ]
    )
    if failure_rows:
        for row in failure_rows:
            lines.append(
                f"- {row['sample_id']} ({row['gloss']}): {row['failure_reason']} | path={row['local_path']} | retry_count={row['retry_count']} | note_tags={row['note_tags'] or 'none'}"
            )
        lines.append(f"- failure reason distribution: `{dict(sorted(failure_by_error.items()))}`")
    else:
        lines.append("- none")

    lines.extend(
        [
            "",
            "## Spec Landing Issues",
            "",
        ]
    )
    if spec_issues:
        for issue in spec_issues:
            lines.append(f"- {issue}")
    else:
        lines.append("- none")

    lines.extend(
        [
            "",
            "## Recommendation",
            "",
        ]
    )
    if failure_rows:
        lines.append("- failure exists; inspect failure log before expanding further.")
    else:
        lines.append("- batch extraction flow is stable enough to continue on the same `train_dev_fullvideo_only` subset.")
    lines.append("- `bounded_from_manifest` should remain paused.")

    REPORT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    run_extraction()
    result_rows = load_csv(RESULT_MANIFEST)
    failure_rows = load_csv(FAILURE_LOG)
    retry_rows = load_csv(RETRY_LIST)
    summary_rows = build_summary(result_rows, retry_rows)
    write_csv(
        SUMMARY_CSV,
        [
            "gloss",
            "class_index_19",
            "total_count",
            "success_count",
            "failure_count",
            "retry_row_count",
            "avg_frame_count_extracted_success",
        ],
        summary_rows,
    )
    build_report(result_rows, failure_rows, retry_rows)
    print(RESULT_MANIFEST)
    print(FAILURE_LOG)
    print(RETRY_LIST)
    print(SUMMARY_CSV)
    print(REPORT_MD)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
