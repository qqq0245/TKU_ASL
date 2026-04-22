"""Expand WLASL augmentation to all 9 core classes using full-video-fallback extraction.

Reads the WLASL instances manifest, finds available video files on disk,
runs MediaPipe landmark extraction → sequence export for all usable videos,
and generates comprehensive inventory and updated training manifests.
"""
from __future__ import annotations

import csv
import json
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mediapipe as mp
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from landmarks.core19_extractor import (
    ExtractionConfig,
    get_code_commit,
    run_sample_with_retries,
    validate_result_row,
)
from sequences.core9_sequence_export import SequenceExportConfig, export_sample

# Paths
REPORTS = ROOT / "reports"
WLASL_INSTANCES = ROOT / "datasets" / "wlasl" / "raw" / "final30" / "manifests" / "wlasl_final30_instances.csv"
WLASL_VIDEO_DIR = ROOT / "datasets" / "wlasl" / "videos" / "final30"
LANDMARK_OUT = ROOT / "outputs" / "landmarks" / "core9_stage3_wlasl"
SEQUENCE_OUT = ROOT / "outputs" / "sequences" / "core9_stage3_wlasl"
EXISTING_AUG_MANIFEST = REPORTS / "core9_stage3_wlasl_aug_training_manifest.csv"

# Output paths
INVENTORY_CSV = REPORTS / "stage3_wlasl_aug_inventory_expanded.csv"
BY_CLASS_CSV = REPORTS / "stage3_wlasl_aug_by_class.csv"
EXPANDED_SUMMARY = REPORTS / "stage3_wlasl_aug_expanded_summary.md"
EXPANDED_LANDMARK_RESULTS = REPORTS / "stage3_wlasl_aug_expanded_landmark_results.csv"
EXPANDED_TRAINING_MANIFEST = REPORTS / "core9_stage3_wlasl_aug_training_manifest_expanded.csv"

CORE9_GLOSSES = ["TEACHER", "STUDENT", "FAMILY", "WANT", "GO", "LEARN", "STUDY", "WORK", "SCHOOL"]
CORE9_CLASS_INDEX_9 = {g: i for i, g in enumerate(CORE9_GLOSSES)}
CORE9_CLASS_INDEX_19 = {
    "TEACHER": 2,
    "STUDENT": 3,
    "FAMILY": 4,
    "WANT": 6,
    "GO": 7,
    "LEARN": 9,
    "STUDY": 10,
    "WORK": 11,
    "SCHOOL": 12,
}

MIN_VIDEO_SIZE = 500  # bytes - skip placeholder files


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        if fieldnames:
            with path.open("w", encoding="utf-8", newline="") as f:
                csv.DictWriter(f, fieldnames=fieldnames).writeheader()
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames or list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def write_md(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_inventory() -> list[dict[str, Any]]:
    """Build complete inventory of WLASL videos for all 9 core classes."""
    instances = read_csv(WLASL_INSTANCES)

    # Get already-exported sample video IDs
    existing_rows = read_csv(EXISTING_AUG_MANIFEST)
    existing_video_ids = set()
    for r in existing_rows:
        # Extract video_id from manual_review_note field
        for part in r.get("manual_review_note", "").split(";"):
            if part.startswith("video_id="):
                existing_video_ids.add(part.split("=", 1)[1])

    inventory = []
    for gloss in CORE9_GLOSSES:
        gloss_lower = gloss.lower()
        video_dir = WLASL_VIDEO_DIR / gloss_lower

        # Get WLASL instances for this gloss
        gloss_instances = [r for r in instances if r["requested_gloss"].upper() == gloss]

        for inst in gloss_instances:
            vid = inst["video_id"]
            source = inst.get("source", "unknown")
            signer = inst.get("signer_id", "")
            split = inst.get("split", "unknown")
            fs = inst.get("frame_start", "1")
            fe = inst.get("frame_end", "-1")
            is_full_video = (fs == "1" and fe == "-1")

            video_path = video_dir / f"{vid}.mp4"
            on_disk = video_path.exists()
            file_size = video_path.stat().st_size if on_disk else 0
            is_placeholder = file_size <= MIN_VIDEO_SIZE
            already_exported = vid in existing_video_ids

            # Decide usability
            if not on_disk:
                status = "not_on_disk"
                rejection = "video_file_not_downloaded"
            elif is_placeholder:
                status = "placeholder"
                rejection = "file_too_small_likely_placeholder"
            elif not is_full_video:
                status = "bounded_only"
                rejection = "only_bounded_clip_available_frame_boundaries_unreliable"
            elif already_exported:
                status = "already_exported"
                rejection = ""
            else:
                status = "usable_candidate"
                rejection = ""

            sample_id = f"{gloss_lower}__c{CORE9_CLASS_INDEX_19[gloss]:02d}__wlasl__{vid}__fullvideo"

            inventory.append({
                "gloss": gloss,
                "class_index_9": CORE9_CLASS_INDEX_9[gloss],
                "class_index_19": CORE9_CLASS_INDEX_19[gloss],
                "video_id": vid,
                "source": source,
                "signer_id": signer,
                "wlasl_split": split,
                "is_full_video": "yes" if is_full_video else "no",
                "frame_start": fs,
                "frame_end": fe,
                "video_path": str(video_path) if on_disk else "",
                "on_disk": "yes" if on_disk else "no",
                "file_size_bytes": str(file_size),
                "is_placeholder": "yes" if is_placeholder else "no",
                "already_exported": "yes" if already_exported else "no",
                "status": status,
                "rejection_reason": rejection,
                "sample_id": sample_id,
            })

    return inventory


def extract_and_export(candidates: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """Run landmark extraction + sequence export for all usable candidates."""
    extraction_cfg = ExtractionConfig(
        output_root=LANDMARK_OUT,
        code_commit=get_code_commit(),
        mediapipe_version=getattr(mp, "__version__", "unknown"),
    )
    sequence_cfg = SequenceExportConfig(output_root=SEQUENCE_OUT)

    landmark_results = []
    training_rows = []

    total = len(candidates)
    for idx, cand in enumerate(candidates, 1):
        gloss = cand["gloss"]
        vid = cand["video_id"]
        sample_id = cand["sample_id"]
        print(f"[{idx}/{total}] Extracting {sample_id} ({gloss}, vid={vid})...", flush=True)

        sample = {
            "sample_id": sample_id,
            "gloss": gloss,
            "class_index_19": str(cand["class_index_19"]),
            "experiment_split": "aug_train",
            "local_path": cand["video_path"],
            "clip_start_frame": "1",
            "clip_end_frame": "-1",
            "clip_boundary_type": "full_video_fallback",
        }

        try:
            result_row, _ = run_sample_with_retries(sample, extraction_cfg)
            errors = validate_result_row(result_row)
            extraction_status = result_row.get("extraction_status", "failure")

            lm_result = {
                "sample_id": sample_id,
                "gloss": gloss,
                "video_id": vid,
                "source": cand["source"],
                "extraction_status": extraction_status,
                "frame_count_extracted": result_row.get("frame_count_extracted", "0"),
                "landmark_nonempty_frame_ratio": result_row.get("landmark_nonempty_frame_ratio", "0"),
                "missing_hand_ratio": result_row.get("missing_hand_ratio", "1"),
                "landmark_output_path": result_row.get("landmark_output_path", ""),
                "validation_errors": ";".join(errors) if errors else "",
                "last_error_type": result_row.get("last_error_type", "none"),
            }
            landmark_results.append(lm_result)

            if extraction_status != "success" or errors:
                print(f"  FAIL: {extraction_status}, errors={errors}")
                continue

            # Sequence export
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

            short_flag = "yes" if int(seq_row["frame_count_original"]) < int(seq_row["sequence_length"]) else "no"
            training_row = {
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
                "review_reason": "stage3_external_wlasl_augmentation",
                "split_caveat_gloss": "yes",
                "short_sequence_flag": short_flag,
                "training_prep_status": "stage3_wlasl_aug_ready",
                "training_prep_note": f"external_wlasl_aug;source={cand['source']};not_for_formal_benchmark",
                "manual_review_status": "stage3_auto_selected",
                "manual_keep_decision": "keep",
                "exclude_from_train": "no",
                "manual_review_note": f"video_id={vid};source={cand['source']};signer={cand['signer_id']};wlasl_split={cand['wlasl_split']}",
            }
            training_rows.append(training_row)
            print(f"  OK: frames={seq_row['frame_count_original']}, hand_miss={result_row.get('missing_hand_ratio', '?')}")

        except Exception as e:
            print(f"  ERROR: {e}")
            landmark_results.append({
                "sample_id": sample_id,
                "gloss": gloss,
                "video_id": vid,
                "source": cand["source"],
                "extraction_status": "error",
                "frame_count_extracted": "0",
                "landmark_nonempty_frame_ratio": "0",
                "missing_hand_ratio": "1",
                "landmark_output_path": "",
                "validation_errors": str(e),
                "last_error_type": type(e).__name__,
            })

    return landmark_results, training_rows


def build_class_summary(inventory: list[dict[str, Any]], new_training: list[dict[str, str]], existing_training: list[dict[str, str]]) -> list[dict[str, Any]]:
    """Build per-class summary."""
    rows = []
    for gloss in CORE9_GLOSSES:
        inv = [r for r in inventory if r["gloss"] == gloss]
        raw_total = len(inv)
        on_disk = sum(1 for r in inv if r["on_disk"] == "yes")
        usable = sum(1 for r in inv if r["status"] == "usable_candidate")
        already = sum(1 for r in inv if r["status"] == "already_exported")
        placeholder = sum(1 for r in inv if r["status"] == "placeholder")
        bounded = sum(1 for r in inv if r["status"] == "bounded_only")
        not_on_disk = sum(1 for r in inv if r["status"] == "not_on_disk")

        new_accepted = sum(1 for r in new_training if r["gloss"] == gloss)
        existing_accepted = sum(1 for r in existing_training if r["gloss"] == gloss)
        total_accepted = new_accepted + existing_accepted

        rejection_reasons = Counter(r["rejection_reason"] for r in inv if r["rejection_reason"])
        rejection_summary = "; ".join(f"{reason}={cnt}" for reason, cnt in rejection_reasons.most_common())

        rows.append({
            "gloss": gloss,
            "raw_available_in_manifest": raw_total,
            "on_disk": on_disk,
            "usable_candidates": usable,
            "already_exported_before": already,
            "newly_extracted_accepted": new_accepted,
            "total_accepted_train_aug": total_accepted,
            "placeholder_files": placeholder,
            "bounded_only_skipped": bounded,
            "not_on_disk": not_on_disk,
            "rejection_reason_summary": rejection_summary,
        })
    return rows


def main():
    print("=" * 60)
    print("Stage 3 Expanded WLASL Augmentation")
    print("=" * 60)

    # 1. Build inventory
    print("\n[1/4] Building inventory...")
    inventory = build_inventory()
    write_csv(INVENTORY_CSV, inventory)
    print(f"  Total inventory rows: {len(inventory)}")

    # 2. Select candidates for extraction
    candidates = [r for r in inventory if r["status"] == "usable_candidate"]
    print(f"\n[2/4] Usable candidates for extraction: {len(candidates)}")
    for gloss in CORE9_GLOSSES:
        cnt = sum(1 for c in candidates if c["gloss"] == gloss)
        print(f"  {gloss}: {cnt}")

    # 3. Extract and export
    print(f"\n[3/4] Running landmark extraction + sequence export...")
    landmark_results, new_training = extract_and_export(candidates)
    write_csv(EXPANDED_LANDMARK_RESULTS, landmark_results)

    # 4. Merge with existing augmentation
    existing_training = read_csv(EXISTING_AUG_MANIFEST)
    all_training = existing_training + new_training

    training_fields = [
        "sample_id", "gloss", "class_index_19", "class_index_9", "experiment_split",
        "sequence_output_path", "sequence_length", "frame_count_original", "frame_count_used",
        "qa_pass", "review_flag", "review_reason", "split_caveat_gloss", "short_sequence_flag",
        "training_prep_status", "training_prep_note", "manual_review_status",
        "manual_keep_decision", "exclude_from_train", "manual_review_note",
    ]
    write_csv(EXPANDED_TRAINING_MANIFEST, all_training, fieldnames=training_fields)

    # 5. Build per-class summary
    class_summary = build_class_summary(inventory, new_training, existing_training)
    write_csv(BY_CLASS_CSV, class_summary)

    # 6. Write summary
    total_new = len(new_training)
    total_existing = len(existing_training)
    total_all = len(all_training)
    per_gloss_new = Counter(r["gloss"] for r in new_training)
    per_gloss_all = Counter(r["gloss"] for r in all_training)

    extraction_success = sum(1 for r in landmark_results if r["extraction_status"] == "success")
    extraction_fail = sum(1 for r in landmark_results if r["extraction_status"] != "success")

    lines = [
        "# Stage 3 Expanded WLASL Augmentation Summary",
        "",
        f"- timestamp: `{time.strftime('%Y-%m-%d %H:%M:%S')}`",
        f"- inventory_csv: `{INVENTORY_CSV}`",
        f"- by_class_csv: `{BY_CLASS_CSV}`",
        f"- landmark_results_csv: `{EXPANDED_LANDMARK_RESULTS}`",
        f"- expanded_training_manifest: `{EXPANDED_TRAINING_MANIFEST}`",
        "",
        "## Extraction Statistics",
        "",
        f"- total_candidates_attempted: `{len(candidates)}`",
        f"- extraction_success: `{extraction_success}`",
        f"- extraction_failure: `{extraction_fail}`",
        f"- newly_accepted_for_training: `{total_new}`",
        f"- previously_existing_aug: `{total_existing}`",
        f"- total_aug_training_samples: `{total_all}`",
        "",
        "## Per-Class Augmentation (NEW + existing)",
        "",
    ]
    for gloss in CORE9_GLOSSES:
        new = per_gloss_new.get(gloss, 0)
        total = per_gloss_all.get(gloss, 0)
        lines.append(f"- `{gloss}`: new={new}, total={total}")

    lines += [
        "",
        "## Per-Class Detail",
        "",
        "| Gloss | Raw Manifest | On Disk | Usable | Already Exported | New Accepted | Total Aug |",
        "|-------|-------------|---------|--------|-----------------|-------------|-----------|",
    ]
    for row in class_summary:
        lines.append(
            f"| {row['gloss']} | {row['raw_available_in_manifest']} | {row['on_disk']} | "
            f"{row['usable_candidates']} | {row['already_exported_before']} | "
            f"{row['newly_extracted_accepted']} | {row['total_accepted_train_aug']} |"
        )

    lines += [
        "",
        "## Extraction Failures",
        "",
    ]
    failures = [r for r in landmark_results if r["extraction_status"] != "success"]
    if failures:
        for f_row in failures:
            lines.append(f"- `{f_row['sample_id']}`: {f_row['extraction_status']} ({f_row['last_error_type']})")
    else:
        lines.append("- none")

    write_md(EXPANDED_SUMMARY, lines)
    print(f"\n[4/4] Done!")
    print(f"  New training samples: {total_new}")
    print(f"  Total training samples (including existing): {total_all}")
    print(f"  Per-class totals: {dict(per_gloss_all)}")
    print(f"  Inventory: {INVENTORY_CSV}")
    print(f"  Summary: {EXPANDED_SUMMARY}")
    print(f"  Training manifest: {EXPANDED_TRAINING_MANIFEST}")


if __name__ == "__main__":
    main()
