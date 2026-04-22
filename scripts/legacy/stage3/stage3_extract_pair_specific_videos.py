"""Extract NPZ sequences for unused WLASL videos needed by pair-specific experiments.

Target: 7 videos that have mp4 on disk but no NPZ yet.
Uses full_video_fallback approach consistent with existing stage3 WLASL augmentation.
"""
from __future__ import annotations
import csv, json, sys, time
from pathlib import Path

import mediapipe as mp
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from landmarks.core19_extractor import ExtractionConfig, get_code_commit, run_sample_with_retries
from sequences.core9_sequence_export import SequenceExportConfig, export_sample

WLASL_VIDEO_DIR = ROOT / "datasets" / "wlasl" / "videos" / "final30"
LANDMARK_OUT = ROOT / "outputs" / "landmarks" / "core9_stage3_wlasl"
SEQUENCE_OUT = ROOT / "outputs" / "sequences" / "core9_stage3_wlasl"

CORE9_CLASS_INDEX_9 = {"TEACHER": 0, "STUDENT": 1, "FAMILY": 2, "WANT": 3, "GO": 4, "LEARN": 5, "STUDY": 6, "WORK": 7, "SCHOOL": 8}
CORE9_CLASS_INDEX_19 = {"TEACHER": 2, "STUDENT": 3, "FAMILY": 4, "WANT": 6, "GO": 7, "LEARN": 9, "STUDY": 10, "WORK": 11, "SCHOOL": 12}

# Videos to extract: (gloss, video_id, source, signer_id)
TARGETS = [
    ("LEARN", "32616", "aslsearch", "12"),
    ("WORK", "63769", "asl5200", "9"),
    ("WORK", "63806", "aslsearch", "41"),
    ("WANT", "62259", "aslsearch", "41"),
    ("GO", "24857", "asl5200", "9"),
    ("GO", "24973", "aslsearch", "41"),
    ("STUDY", "55375", "aslsearch", "12"),
]


def main():
    extraction_cfg = ExtractionConfig(
        output_root=LANDMARK_OUT,
        code_commit=get_code_commit(),
        mediapipe_version=getattr(mp, "__version__", "unknown"),
    )
    sequence_cfg = SequenceExportConfig(output_root=SEQUENCE_OUT)

    results = []
    for gloss, vid, source, signer in TARGETS:
        gloss_lower = gloss.lower()
        c19 = CORE9_CLASS_INDEX_19[gloss]
        sample_id = f"{gloss_lower}__c{c19:02d}__wlasl__{vid}__fullvideo"
        video_path = WLASL_VIDEO_DIR / gloss_lower / f"{vid}.mp4"

        if not video_path.exists():
            print(f"SKIP {sample_id}: video not found at {video_path}")
            results.append({"sample_id": sample_id, "status": "skip_no_video"})
            continue

        npz_path = SEQUENCE_OUT / "aug_train" / gloss / f"{sample_id}.npz"
        if npz_path.exists():
            print(f"SKIP {sample_id}: NPZ already exists at {npz_path}")
            results.append({"sample_id": sample_id, "status": "already_exists"})
            continue

        print(f"Extracting {sample_id} from {video_path}...", flush=True)
        sample = {
            "sample_id": sample_id,
            "gloss": gloss,
            "class_index_19": str(c19),
            "experiment_split": "aug_train",
            "local_path": str(video_path),
            "clip_start_frame": "1",
            "clip_end_frame": "-1",
            "clip_boundary_type": "full_video_fallback",
        }

        try:
            t0 = time.time()
            lm_result, _retry_rows = run_sample_with_retries(sample, extraction_cfg)
            lm_ok = lm_result.get("extraction_status") == "success"
            if not lm_ok:
                print(f"  Landmark extraction failed: {lm_result.get('last_error_type', 'unknown')}")
                results.append({"sample_id": sample_id, "status": "landmark_fail", "error": str(lm_result.get("last_error_type", ""))})
                continue

            lm_path = lm_result.get("landmark_output_path")
            if not lm_path or not Path(lm_path).exists():
                print(f"  Landmark file not found: {lm_path}")
                results.append({"sample_id": sample_id, "status": "landmark_file_missing"})
                continue

            seq_input = {
                    "sample_id": sample_id,
                    "gloss": gloss,
                    "class_index_19": str(c19),
                    "experiment_split": "aug_train",
                    "landmark_output_path": str(lm_path),
                    "landmark_nonempty_frame_ratio": lm_result.get("landmark_nonempty_frame_ratio", ""),
                    "missing_left_hand_ratio": lm_result.get("missing_left_hand_ratio", ""),
                    "missing_right_hand_ratio": lm_result.get("missing_right_hand_ratio", ""),
                    "missing_hand_ratio": lm_result.get("missing_hand_ratio", ""),
                }
            seq_result = export_sample(seq_input, sequence_cfg)
            seq_ok = seq_result.get("sequence_status") == "ready"
            elapsed = time.time() - t0

            if seq_ok:
                fc = seq_result.get("frame_count_used", "?")
                print(f"  OK: {fc} frames, {elapsed:.1f}s")
                results.append({
                    "sample_id": sample_id,
                    "status": "success",
                    "frame_count": fc,
                    "source": source,
                    "signer": signer,
                    "elapsed": f"{elapsed:.1f}",
                })
            else:
                print(f"  Sequence export failed: {seq_result.get('error', 'unknown')}")
                results.append({"sample_id": sample_id, "status": "sequence_fail", "error": str(seq_result.get("error", ""))})
        except Exception as e:
            print(f"  ERROR: {e}")
            results.append({"sample_id": sample_id, "status": "error", "error": str(e)})

    print("\n=== Summary ===")
    for r in results:
        print(f"  {r['sample_id']}: {r['status']}")
    print(f"\nTotal: {len(results)}, Success: {sum(1 for r in results if r['status'] == 'success')}")


if __name__ == "__main__":
    main()
