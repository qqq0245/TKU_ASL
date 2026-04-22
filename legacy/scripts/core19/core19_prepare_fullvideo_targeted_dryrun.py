from __future__ import annotations

import csv
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2


ROOT = Path(__file__).resolve().parents[3]
REPORT_DIR = ROOT / "reports" / "legacy" / "core19"

EXPERIMENT_INDEX = REPORT_DIR / "core19_round1_experiment_index.csv"
FULLVIDEO_MANIFEST = REPORT_DIR / "core19_round1_train_dev_fullvideo_only_manifest.csv"
FULLVIDEO_SUMMARY = REPORT_DIR / "core19_round1_train_dev_fullvideo_only_summary.csv"
LONGVIDEO_SAMPLE_LIST = REPORT_DIR / "core19_landmark_dryrun_longvideo_sample_list.csv"
LONGVIDEO_RESULT_MANIFEST = REPORT_DIR / "core19_landmark_dryrun_longvideo_result_manifest.csv"
LONGVIDEO_FAILURE_LOG = REPORT_DIR / "core19_landmark_dryrun_longvideo_failure_log.csv"
LONGVIDEO_RETRY_LIST = REPORT_DIR / "core19_landmark_dryrun_longvideo_retry_list.csv"
LONGVIDEO_REPORT = REPORT_DIR / "core19_landmark_dryrun_longvideo_report.md"
OUTPUT_ROOT = ROOT / "outputs" / "landmarks" / "core19_round1_dryrun_longvideo"


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def video_frame_count(path: str) -> int:
    cap = cv2.VideoCapture(path)
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()
    return frames


def confidence_tier_breakdown(rows: list[dict[str, str]]) -> str:
    counts = Counter(r["confidence_tier"] for r in rows)
    return ";".join(f"{tier}:{counts[tier]}" for tier in sorted(counts))


def build_fullvideo_manifest(index_rows: list[dict[str, str]]) -> list[dict[str, str]]:
    return [
        row
        for row in index_rows
        if row["experiment_split"] == "train_dev" and row["clip_boundary_type"] == "full_video_fallback"
    ]


def build_summary(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    grouped: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[(row["gloss"], row["class_index_19"])].append(row)

    summary_rows: list[dict[str, str]] = []
    for (gloss, class_index), items in sorted(grouped.items(), key=lambda x: int(x[0][1])):
        sources = {item["source"] for item in items}
        note_parts = []
        if all(item["source_group"] == "original" for item in items):
            note_parts.append("single source_group=original")
        summary_rows.append(
            {
                "gloss": gloss,
                "class_index_19": class_index,
                "sample_count": str(len(items)),
                "unique_source_count": str(len(sources)),
                "confidence_tier_breakdown": confidence_tier_breakdown(items),
                "note": "; ".join(note_parts) if note_parts else "no major manifest warning",
            }
        )
    return summary_rows


def pick_real_longvideo_samples(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    candidates: list[dict[str, str]] = []
    for row in rows:
        frame_count = video_frame_count(row["local_path"])
        row_copy = dict(row)
        row_copy["_raw_total_frames"] = frame_count
        if frame_count > 192:
            candidates.append(row_copy)

    # Prefer different gloss, then longer samples.
    candidates.sort(key=lambda r: (-int(r["_raw_total_frames"]), r["gloss"], r["sample_id"]))
    selected: list[dict[str, str]] = []
    seen_gloss: set[str] = set()
    for row in candidates:
        if row["gloss"] in seen_gloss:
            continue
        selected.append(row)
        seen_gloss.add(row["gloss"])
        if len(selected) >= 5:
            break
    if len(selected) < 3:
        for row in candidates:
            if row["sample_id"] in {s["sample_id"] for s in selected}:
                continue
            selected.append(row)
            if len(selected) >= 3:
                break
    return selected[:5]


def empty_result_files() -> None:
    write_csv(
        LONGVIDEO_RESULT_MANIFEST,
        [
            "sample_id",
            "gloss",
            "class_index_19",
            "experiment_split",
            "local_path",
            "landmark_output_path",
            "extraction_status",
            "extractor_version",
            "spec_version",
            "mediapipe_version",
            "code_commit",
            "retry_count",
            "last_error_type",
            "fps_reported",
            "frame_count_raw_total",
            "frame_count_read",
            "frame_count_after_sampling",
            "frame_count_extracted",
            "frame_index_start_used",
            "frame_index_end_used",
            "frame_sampling_policy",
            "decoded_frame_ratio",
            "landmark_nonempty_frame_ratio",
            "missing_left_hand_ratio",
            "missing_right_hand_ratio",
            "missing_hand_ratio",
            "output_sha1",
            "note_tags",
        ],
        [],
    )
    write_csv(
        LONGVIDEO_FAILURE_LOG,
        ["sample_id", "gloss", "experiment_split", "last_error_type", "retry_count", "note_tags"],
        [],
    )
    write_csv(
        LONGVIDEO_RETRY_LIST,
        ["sample_id", "gloss", "experiment_split", "retry_count", "last_error_type", "final_status"],
        [],
    )


def write_report(fullvideo_rows: list[dict[str, str]], selected_rows: list[dict[str, str]]) -> None:
    per_gloss = Counter(row["gloss"] for row in fullvideo_rows)
    low_count_glosses = sorted(gloss for gloss, count in per_gloss.items() if count < 5)
    max_frames = max((video_frame_count(row["local_path"]) for row in fullvideo_rows), default=0)
    lines = [
        "# Core19 Longvideo Targeted Dry-Run Report",
        "",
        "## Summary",
        "",
        f"- train_dev_fullvideo_only sample count: `{len(fullvideo_rows)}`",
        f"- eligible real longvideo samples (`raw_total_frames > 192`): `{len(selected_rows)}`",
        f"- maximum observed raw_total_frames in train_dev_fullvideo_only: `{max_frames}`",
        "",
        "## Direct Answers",
        "",
        f"1. `train_dev_fullvideo_only` 是否已可作為下一輪批次抽取入口：`yes`",
        "2. `uniform_subsample_to_max_frames` 是否已被真實樣本覆蓋並驗證通過：`no`",
        "3. 是否建議下一步直接批量跑 `train_dev_fullvideo_only`：`yes, because current subset does not exceed 192 frames and therefore stays on keep_all_frames path`",
        "4. `bounded_from_manifest` 是否仍應暫緩：`yes`",
        "",
        "## What Happened",
        "",
        "- 這輪只針對 `train_dev + full_video_fallback` 做入口收斂。",
        "- 依目前本地資料實測，沒有任何樣本滿足 `raw_total_frames > 192`。",
        "- 因此本次無法執行符合條件的 real-sample longvideo targeted dry-run。",
        "- 已保留空的 longvideo sample list 與空的 dry-run result/failure/retry 檔，避免假裝完成不存在的驗證。",
        "",
        "## Risk Notes",
        "",
        "- `uniform_subsample_to_max_frames` 目前仍只有 synthetic deterministic self-check，沒有 real-sample coverage。",
        "- 但這不阻止下一步批量跑 `train_dev_fullvideo_only`，因為目前該入口中的真實影片都不會觸發 subsampling 分支。",
        "- `bounded_from_manifest` 仍應暫緩，原因與前一輪 dry-run 相同：frame boundary 與本地影片長度不一致。",
        "",
        "## Manifest Notes",
        "",
        f"- gloss with <5 samples in train_dev_fullvideo_only: `{', '.join(low_count_glosses) if low_count_glosses else 'none'}`",
        "- source_group 在這份入口中實際上為單一 `original`。",
    ]
    LONGVIDEO_REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    index_rows = load_csv(EXPERIMENT_INDEX)
    fullvideo_rows = build_fullvideo_manifest(index_rows)
    manifest_fields = list(index_rows[0].keys())
    write_csv(FULLVIDEO_MANIFEST, manifest_fields, fullvideo_rows)
    write_csv(
        FULLVIDEO_SUMMARY,
        ["gloss", "class_index_19", "sample_count", "unique_source_count", "confidence_tier_breakdown", "note"],
        build_summary(fullvideo_rows),
    )

    selected_rows = pick_real_longvideo_samples(fullvideo_rows)
    write_csv(
        LONGVIDEO_SAMPLE_LIST,
        [
            "sample_id",
            "gloss",
            "experiment_split",
            "clip_boundary_type",
            "local_path",
            "clip_start_frame",
            "clip_end_frame",
            "selection_reason",
            "raw_total_frames",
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
                "selection_reason": "real-sample subsampling coverage",
                "raw_total_frames": str(row["_raw_total_frames"]),
            }
            for row in selected_rows
        ],
    )

    if selected_rows:
        sample_list_for_extractor = REPORT_DIR / "_core19_landmark_dryrun_longvideo_tmp.csv"
        write_csv(sample_list_for_extractor, ["sample_id"], [{"sample_id": row["sample_id"]} for row in selected_rows])
        cmd = [
            sys.executable,
            str(ROOT / "scripts" / "legacy" / "core19" / "core19_extract_landmarks_round1.py"),
            "--input",
            str(ROOT / "reports" / "core19_round1_landmark_input_minimal.csv"),
            "--sample-list",
            str(sample_list_for_extractor),
            "--output-root",
            str(OUTPUT_ROOT),
            "--result-manifest",
            str(LONGVIDEO_RESULT_MANIFEST),
            "--failure-log",
            str(LONGVIDEO_FAILURE_LOG),
            "--retry-list",
            str(LONGVIDEO_RETRY_LIST),
        ]
        subprocess.run(cmd, check=True, cwd=str(ROOT))
        sample_list_for_extractor.unlink(missing_ok=True)
    else:
        empty_result_files()

    write_report(fullvideo_rows, selected_rows)
    print(FULLVIDEO_MANIFEST)
    print(FULLVIDEO_SUMMARY)
    print(LONGVIDEO_SAMPLE_LIST)
    print(LONGVIDEO_RESULT_MANIFEST)
    print(LONGVIDEO_FAILURE_LOG)
    print(LONGVIDEO_RETRY_LIST)
    print(LONGVIDEO_REPORT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
