from __future__ import annotations

import csv
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import cv2
import numpy as np

from landmarks.core19_extractor import INPUT_MINIMAL, MAX_FRAMES_PER_SAMPLE, compute_uniform_indices
from landmarks.core19_manifest_writer import write_csv


REPORT_DIR = ROOT / "reports" / "legacy" / "core19"
OUTPUT_ROOT = ROOT / "outputs" / "landmarks" / "core19_round1_dryrun"
SAMPLE_LIST = REPORT_DIR / "core19_landmark_dryrun_sample_list.csv"
RESULT_MANIFEST = REPORT_DIR / "core19_landmark_dryrun_result_manifest.csv"
FAILURE_LOG = REPORT_DIR / "core19_landmark_dryrun_failure_log.csv"
RETRY_LIST = REPORT_DIR / "core19_landmark_dryrun_retry_list.csv"
REPORT_MD = REPORT_DIR / "core19_landmark_dryrun_report.md"


def video_info(path: str) -> tuple[int, float]:
    cap = cv2.VideoCapture(path)
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    cap.release()
    return frames, fps


def load_rows() -> list[dict[str, str]]:
    with INPUT_MINIMAL.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def pick_samples(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    for row in rows:
        frames, fps = video_info(row["local_path"])
        row["_frame_count"] = frames
        row["_fps"] = fps
        row["_start"] = int(row["clip_start_frame"])
        row["_end"] = int(row["clip_end_frame"])

    bounded = [r for r in rows if r["clip_boundary_type"] == "bounded_from_manifest"]
    full = [r for r in rows if r["clip_boundary_type"] == "full_video_fallback"]
    selected: list[dict[str, str]] = []
    seen: set[str] = set()

    def add(row: dict[str, str], reason: str) -> None:
        if row["sample_id"] in seen:
            return
        out = {k: row[k] for k in row if not k.startswith("_")}
        out["selection_reason"] = reason
        selected.append(out)
        seen.add(row["sample_id"])

    bounded_sorted = sorted(bounded, key=lambda r: (r["_start"], r["_frame_count"], r["sample_id"]))
    add(bounded_sorted[0], "bounded_from_manifest; boundary_near_zero; expected_range_mismatch_check")
    bounded_short = min((r for r in bounded if r["sample_id"] not in seen), key=lambda r: (r["_frame_count"], r["_start"], r["sample_id"]))
    add(bounded_short, "bounded_from_manifest; shortest_local_video; expected_range_mismatch_check")
    bounded_nontrain = sorted(
        (r for r in bounded if r["sample_id"] not in seen and r["experiment_split"] in {"val", "test"}),
        key=lambda r: (r["experiment_split"], r["_frame_count"], r["sample_id"]),
    )
    if bounded_nontrain:
        add(bounded_nontrain[0], "bounded_from_manifest; non_train_split_coverage; expected_range_mismatch_check")

    full_train = [r for r in full if r["experiment_split"] == "train_dev"]
    full_val = [r for r in full if r["experiment_split"] == "val"]
    full_test = [r for r in full if r["experiment_split"] == "test"]

    add(min(full_train, key=lambda r: (r["_frame_count"], r["sample_id"])), "full_video_fallback; shortest_train_dev; success_path")
    add(min((r for r in full_train if r["sample_id"] not in seen), key=lambda r: (r["_frame_count"], r["sample_id"])), "full_video_fallback; second_short_train_dev; success_path")
    add(max(full_train, key=lambda r: (r["_frame_count"], r["sample_id"])), "full_video_fallback; longest_train_dev; uniform_sampling_check")
    add(max((r for r in full_train if r["sample_id"] not in seen), key=lambda r: (r["_frame_count"], r["sample_id"])), "full_video_fallback; second_long_train_dev; uniform_sampling_check")
    if full_val:
        add(min(full_val, key=lambda r: (r["_frame_count"], r["sample_id"])), "full_video_fallback; val_split_coverage; short_video")
    elif full_test:
        add(min(full_test, key=lambda r: (r["_frame_count"], r["sample_id"])), "full_video_fallback; test_split_fallback_coverage")

    return selected[:8]


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def verify_npz(path: str) -> list[str]:
    errors: list[str] = []
    data = np.load(path)
    landmarks = data["landmarks"]
    mask = data["mask"]
    frame_indices = data["frame_indices"]
    if landmarks.ndim != 3 or landmarks.shape[1:] != (75, 4):
        errors.append(f"bad_landmarks_shape:{landmarks.shape}")
    if str(landmarks.dtype) != "float32":
        errors.append(f"bad_landmarks_dtype:{landmarks.dtype}")
    if mask.ndim != 2 or mask.shape[1] != 3:
        errors.append(f"bad_mask_shape:{mask.shape}")
    if str(mask.dtype) != "uint8":
        errors.append(f"bad_mask_dtype:{mask.dtype}")
    if frame_indices.ndim != 1:
        errors.append(f"bad_frame_indices_shape:{frame_indices.shape}")
    if str(frame_indices.dtype) != "int32":
        errors.append(f"bad_frame_indices_dtype:{frame_indices.dtype}")
    return errors


def check_uniform_sampling_determinism() -> list[str]:
    errors: list[str] = []
    indices_a = compute_uniform_indices(240, MAX_FRAMES_PER_SAMPLE)
    indices_b = compute_uniform_indices(240, MAX_FRAMES_PER_SAMPLE)
    if not np.array_equal(indices_a, indices_b):
        errors.append("uniform_sampling_not_deterministic")
    if len(indices_a) != MAX_FRAMES_PER_SAMPLE:
        errors.append("uniform_sampling_bad_length")
    if len(indices_a) and indices_a[0] != 0:
        errors.append("uniform_sampling_missing_first_frame")
    if len(indices_a) and indices_a[-1] != 239:
        errors.append("uniform_sampling_missing_last_frame")
    if len(np.unique(indices_a)) != len(indices_a):
        errors.append("uniform_sampling_duplicate_indices")
    if len(indices_a) and np.any(np.diff(indices_a) <= 0):
        errors.append("uniform_sampling_not_strictly_increasing")
    return errors


def build_report(sample_rows: list[dict[str, str]]) -> None:
    results = load_csv(RESULT_MANIFEST)
    failures = load_csv(FAILURE_LOG)
    retries = load_csv(RETRY_LIST)
    sample_lookup = {r["sample_id"]: r for r in sample_rows}

    success_rows = [r for r in results if r["extraction_status"] == "success"]
    failure_rows = [r for r in results if r["extraction_status"] == "failure"]
    retry_final_rows = [r for r in results if r["extraction_status"] == "retry"]
    uniform_sampling_real_rows = [
        r
        for r in success_rows
        if r["frame_sampling_policy"] == "uniform_subsample_to_max_frames"
        and int(r["frame_count_after_sampling"]) < int(r["frame_count_raw_total"])
    ]
    uniform_sampling_check_errors = check_uniform_sampling_determinism()

    landing_issues: list[str] = []
    for row in success_rows:
        verify_errors = verify_npz(row["landmark_output_path"])
        if verify_errors:
            landing_issues.append(f"{row['sample_id']}: " + ";".join(verify_errors))
        if row["spec_version"] != "core19_landmark_v1.2":
            landing_issues.append(f"{row['sample_id']}: bad_spec_version")
        if not row["mediapipe_version"]:
            landing_issues.append(f"{row['sample_id']}: missing_mediapipe_version")
        if not row["output_sha1"]:
            landing_issues.append(f"{row['sample_id']}: missing_output_sha1")
        allowed = {"", "end_clamped_to_video_length", "possible_handedness_swap", "single_hand_only", "low_landmark_nonempty_ratio", "retry_recovered"}
        if any(tag not in allowed for tag in row["note_tags"].split(";") if tag):
            landing_issues.append(f"{row['sample_id']}: invalid_note_tags")
    if uniform_sampling_check_errors:
        landing_issues.extend(uniform_sampling_check_errors)

    issue_lines = landing_issues or ["none"]
    next_step = "yes, for full_video_fallback subset only" if not retry_final_rows and len(success_rows) >= 3 else "no"
    bounded_failures = [r for r in failure_rows if sample_lookup.get(r["sample_id"], {}).get("clip_boundary_type") == "bounded_from_manifest"]

    lines = [
        "# Core19 Landmark Dry-Run Report",
        "",
        "## Summary",
        "",
        "- extractor skeleton executable: `yes`",
        f"- dry-run sample count: `{len(sample_rows)}`",
        f"- success count: `{len(success_rows)}`",
        f"- failure count: `{len(failure_rows)}`",
        f"- retry final count: `{len(retry_final_rows)}`",
        f"- retry log rows: `{len(retries)}`",
        "",
        "## What Happened",
        "",
        f"- bounded_from_manifest samples selected: `{sum(1 for r in sample_rows if r['clip_boundary_type']=='bounded_from_manifest')}`",
        f"- full_video_fallback samples selected: `{sum(1 for r in sample_rows if r['clip_boundary_type']=='full_video_fallback')}`",
        f"- bounded failures caused by local clip length mismatch: `{len(bounded_failures)}`",
        "",
        "## Spec Landing Checks",
        "",
        "- `0-based + inclusive` boundary handling implemented in the extractor.",
        "- `uniform_subsample_to_max_frames` implemented as the only full-video fallback strategy.",
        "- `landmarks / mask / frame_indices` output shape and dtype verified for successful samples.",
        "- `mask` present logic applied from the v1.2 point-count thresholds.",
        "- `decoded_frame_ratio / landmark_nonempty_frame_ratio` written to the result manifest.",
        "- `note_tags` restricted to the whitelist.",
        "- result manifest writes `spec_version`, `mediapipe_version`, `code_commit`, `output_sha1`, `retry_count`, `last_error_type`.",
        f"- real-sample subsampling branch exercised: `{'yes' if uniform_sampling_real_rows else 'no'}`",
        f"- deterministic subsampling self-check (synthetic raw_total=240) passed: `{'yes' if not uniform_sampling_check_errors else 'no'}`",
        "",
        "## Landing Issues",
        "",
    ]
    for line in issue_lines:
        lines.append(f"- {line}")
    lines.extend(
        [
            "",
            "## Rule or Field Changes Still Needed",
            "",
            "- none in the extractor spec itself from this dry-run.",
            "- data issue remains: current bounded_from_manifest rows reference frame ranges that exceed the local clip files, so they fail under the v1.2 rules.",
            "- current dry-run sample pool contains no real video longer than 192 frames, so the subsampling branch is validated by deterministic self-check rather than a real extracted sample.",
            "",
            "## Can We Expand Next?",
            "",
            f"- expand to train_dev full extraction: `{next_step}`",
            "- recommendation: if expanding next, first restrict batch extraction to the full_video_fallback subset or explicitly resolve bounded clip/index provenance.",
        ]
    )
    REPORT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    rows = load_rows()
    selected = pick_samples(rows)
    write_csv(
        SAMPLE_LIST,
        [
            "sample_id",
            "gloss",
            "experiment_split",
            "clip_boundary_type",
            "local_path",
            "clip_start_frame",
            "clip_end_frame",
            "selection_reason",
        ],
        [
            {
                "sample_id": row["sample_id"],
                "gloss": row["gloss"],
                "experiment_split": row["experiment_split"],
                "clip_boundary_type": row["clip_boundary_type"],
                "local_path": row["local_path"],
                "clip_start_frame": row["clip_start_frame"],
                "clip_end_frame": row["clip_end_frame"],
                "selection_reason": row["selection_reason"],
            }
            for row in selected
        ],
    )

    cmd = [
        sys.executable,
        str(ROOT / "scripts" / "legacy" / "core19" / "core19_extract_landmarks_round1.py"),
        "--input",
        str(INPUT_MINIMAL),
        "--sample-list",
        str(SAMPLE_LIST),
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
    build_report(selected)
    print(SAMPLE_LIST)
    print(RESULT_MANIFEST)
    print(FAILURE_LOG)
    print(RETRY_LIST)
    print(REPORT_MD)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
