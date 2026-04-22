"""Process additional WLASL videos for pair-specific augmentation.
Targets: LEARN (32598, 32616, 70205), WANT (62241, 62259), STUDY (55356, 55375).
"""
import csv
import json
import sys
import time
from pathlib import Path

import mediapipe as mp
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from landmarks.core19_extractor import (
    ExtractionConfig,
    get_code_commit,
    run_sample_with_retries,
    validate_result_row,
)
from sequences.core9_sequence_export import SequenceExportConfig, export_sample

REPORTS = ROOT / "reports"
WLASL_VIDEO_DIR = ROOT / "datasets" / "wlasl" / "videos" / "final30"
LANDMARK_OUT = ROOT / "outputs" / "landmarks" / "core9_stage3_wlasl"
SEQUENCE_OUT = ROOT / "outputs" / "sequences" / "core9_stage3_wlasl"

CORE9_CLASS_INDEX_9 = {
    "TEACHER": 0, "STUDENT": 1, "FAMILY": 2, "WANT": 3, "GO": 4,
    "LEARN": 5, "STUDY": 6, "WORK": 7, "SCHOOL": 8,
}
CORE9_CLASS_INDEX_19 = {
    "TEACHER": 2, "STUDENT": 3, "FAMILY": 4, "WANT": 6, "GO": 7,
    "LEARN": 9, "STUDY": 10, "WORK": 11, "SCHOOL": 12,
}

# Videos to process: (gloss, video_id, source_hint)
TARGETS = [
    ("LEARN", "32598", "wlasl"),
    ("LEARN", "32616", "wlasl"),
    ("LEARN", "70205", "wlasl"),
    ("WANT", "62241", "wlasl"),
    ("WANT", "62259", "wlasl"),
    ("STUDY", "55356", "wlasl"),
    ("STUDY", "55375", "wlasl"),
]


def main():
    extraction_cfg = ExtractionConfig(
        output_root=LANDMARK_OUT,
        code_commit=get_code_commit(),
        mediapipe_version=getattr(mp, "__version__", "unknown"),
    )
    sequence_cfg = SequenceExportConfig(output_root=SEQUENCE_OUT)

    results = []
    training_rows = []

    for gloss, vid, source in TARGETS:
        gloss_lower = gloss.lower()
        video_path = WLASL_VIDEO_DIR / gloss_lower / f"{vid}.mp4"
        sample_id = f"{gloss_lower}__c{CORE9_CLASS_INDEX_19[gloss]:02d}__wlasl__{vid}__fullvideo"

        # Check if NPZ already exists
        npz_path = SEQUENCE_OUT / "aug_train" / gloss / f"{sample_id}.npz"
        if npz_path.exists():
            print(f"[SKIP] {sample_id} — NPZ already exists")
            training_rows.append({
                "sample_id": sample_id,
                "gloss": gloss,
                "class_index_19": str(CORE9_CLASS_INDEX_19[gloss]),
                "class_index_9": str(CORE9_CLASS_INDEX_9[gloss]),
                "experiment_split": "aug_train",
                "sequence_output_path": str(npz_path),
                "status": "already_exists",
            })
            continue

        if not video_path.exists():
            print(f"[SKIP] {sample_id} — video not on disk")
            continue

        print(f"[{gloss}] Processing {vid}...", end=" ", flush=True)

        sample = {
            "sample_id": sample_id,
            "gloss": gloss,
            "class_index_19": str(CORE9_CLASS_INDEX_19[gloss]),
            "experiment_split": "aug_train",
            "local_path": str(video_path),
            "clip_start_frame": "1",
            "clip_end_frame": "-1",
            "clip_boundary_type": "full_video_fallback",
        }

        try:
            result_row, _ = run_sample_with_retries(sample, extraction_cfg)
            errors = validate_result_row(result_row)
            status = result_row.get("extraction_status", "failure")

            if status != "success" or errors:
                print(f"FAIL: {status}, errors={errors}")
                results.append({"sample_id": sample_id, "status": "extraction_failed"})
                continue

            export_row = {
                "sample_id": result_row["sample_id"],
                "gloss": result_row["gloss"],
                "class_index_19": result_row["class_index_19"],
                "experiment_split": "aug_train",
                "landmark_output_path": result_row["landmark_output_path"],
                "landmark_nonempty_frame_ratio": result_row["landmark_nonempty_frame_ratio"],
                "missing_left_hand_ratio": result_row["missing_left_hand_ratio"],
                "missing_right_hand_ratio": result_row["missing_right_hand_ratio"],
                "missing_hand_ratio": result_row["missing_hand_ratio"],
            }
            seq_row = export_sample(export_row, sequence_cfg)
            frames = int(seq_row["frame_count_original"])
            short = "yes" if frames < 96 else "no"
            print(f"OK: frames={frames}, seq_len={seq_row['sequence_length']}")

            training_rows.append({
                "sample_id": seq_row["sample_id"],
                "gloss": seq_row["gloss"],
                "class_index_19": seq_row["class_index_19"],
                "class_index_9": str(CORE9_CLASS_INDEX_9[seq_row["gloss"]]),
                "experiment_split": "aug_train",
                "sequence_output_path": seq_row["sequence_output_path"],
                "sequence_length": seq_row["sequence_length"],
                "frame_count_original": seq_row["frame_count_original"],
                "frame_count_used": seq_row["frame_count_used"],
                "qa_pass": "yes",
                "review_flag": "yes",
                "review_reason": "stage3_pair_specific_augmentation",
                "split_caveat_gloss": "yes",
                "short_sequence_flag": short,
                "training_prep_status": "stage3_pair_aug_ready",
                "training_prep_note": f"pair_specific_aug;source={source};not_for_formal_benchmark",
                "manual_review_status": "stage3_auto_selected",
                "manual_keep_decision": "keep",
                "exclude_from_train": "no",
                "manual_review_note": f"video_id={vid};source={source};pair_specific=yes",
                "status": "newly_processed",
            })

        except Exception as e:
            print(f"ERROR: {e}")
            results.append({"sample_id": sample_id, "status": f"error:{e}"})

    print(f"\nProcessed: {len(training_rows)} successful")
    for r in training_rows:
        print(f"  {r['gloss']:>8} {r['sample_id']} — {r.get('status', 'ok')}")

    # Output the new manifest rows as JSON for downstream use
    output = REPORTS / "stage3_pair_specific_new_samples.json"
    output.write_text(json.dumps(training_rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nSaved to {output}")


if __name__ == "__main__":
    main()
