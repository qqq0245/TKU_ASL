from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import mediapipe as mp

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from landmarks.core19_extractor import ExtractionConfig, get_code_commit, run_sample_with_retries, validate_result_row
from sequences.core9_sequence_export import SequenceExportConfig, export_sample


REPORTS_DIR = ROOT / "reports"
FINAL_MANIFEST = REPORTS_DIR / "core9_v1_training_manifest_final.csv"
OBS_EVAL_MANIFEST = REPORTS_DIR / "core9_obs_eval_manifest.csv"
EXPERIMENT_INDEX = REPORTS_DIR / "legacy" / "core19" / "core19_round1_experiment_index.csv"
VIDEOS_ROOT = ROOT.parent / "videos" / "TKU_ASL_test"
TEST_VIDEO_DIR = VIDEOS_ROOT / "test_video"
ARTIFACTS_DIR = ROOT / "artifacts" / "core9_stage3"
LANDMARK_OUTPUT_ROOT = ROOT / "outputs" / "landmarks" / "core9_stage3_wlasl"
SEQUENCE_OUTPUT_ROOT = ROOT / "outputs" / "sequences" / "core9_stage3_wlasl"

SPLIT_POLICY_CSV = REPORTS_DIR / "core9_stage3_split_policy.csv"
SPLIT_POLICY_SUMMARY = REPORTS_DIR / "core9_stage3_split_policy_summary.md"
FULL9_MANIFEST_CSV = REPORTS_DIR / "core9_stage3_full9_eval_manifest.csv"
FULL9_MANIFEST_SUMMARY = REPORTS_DIR / "core9_stage3_full9_eval_manifest_summary.md"
LOCAL_TEST_MANIFEST_CSV = REPORTS_DIR / "core9_stage3_local_test_video_manifest.csv"
LOCAL_TEST_MANIFEST_SUMMARY = REPORTS_DIR / "core9_stage3_local_test_video_manifest_summary.md"
WLASL_AUG_CANDIDATES_CSV = REPORTS_DIR / "core9_stage3_wlasl_aug_candidates.csv"
WLASL_AUG_LANDMARK_RESULTS_CSV = REPORTS_DIR / "core9_stage3_wlasl_aug_landmark_results.csv"
WLASL_AUG_RETRY_CSV = REPORTS_DIR / "core9_stage3_wlasl_aug_retry_log.csv"
WLASL_AUG_SEQUENCE_CSV = REPORTS_DIR / "core9_stage3_wlasl_aug_sequence_manifest.csv"
WLASL_AUG_TRAINING_MANIFEST = REPORTS_DIR / "core9_stage3_wlasl_aug_training_manifest.csv"
WLASL_AUG_SUMMARY = REPORTS_DIR / "core9_stage3_wlasl_aug_summary.md"
STACK_SINGLE_CONFIG = ARTIFACTS_DIR / "stage3_best_single_stack.json"
STACK_ENSEMBLE_CONFIG = ARTIFACTS_DIR / "stage3_best_ensemble_stack.json"
BEST_KNOWN_STACK = REPORTS_DIR / "core9_stage3_best_known_stack.json"
STACK_SUMMARY = REPORTS_DIR / "core9_stage3_stack_summary.md"
RECOVERY_DECISION = REPORTS_DIR / "core9_recovery_decision.md"

CORE9_CLASSES = ["TEACHER", "STUDENT", "FAMILY", "WANT", "GO", "LEARN", "STUDY", "WORK", "SCHOOL"]
CORE9_CLASS_INDEX = {gloss: idx for idx, gloss in enumerate(CORE9_CLASSES)}
LEARN_WORK_GLOSSES = {"LEARN", "WORK"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare Stage 3 manifests, deploy configs, and WLASL augmentation assets")
    parser.add_argument("--folds", type=int, default=3)
    parser.add_argument("--max-aug-per-class", type=int, default=4)
    return parser.parse_args()


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        if fieldnames is None:
            path.write_text("", encoding="utf-8")
            return
        with path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames or list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _write_md(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _frame_count_score(row: dict[str, str]) -> int:
    return int(row.get("frame_count_used") or row.get("frame_count_after_sampling") or 0)


def _val_choice_score(row: dict[str, str]) -> tuple[int, int, int, str]:
    return (
        1 if row["experiment_split"] == "val" else 0,
        1 if row.get("review_flag", "yes") == "no" else 0,
        _frame_count_score(row),
        row["sample_id"],
    )


def _candidate_score(row: dict[str, str]) -> tuple[int, int, int, str]:
    confidence_score = {"high": 2, "medium": 1, "low": 0}.get(row.get("confidence_tier", "").lower(), 0)
    boundary_score = 1 if row.get("clip_boundary_type") == "bounded_from_manifest" else 0
    file_size = int(row.get("file_size_bytes") or 0)
    return (confidence_score, boundary_score, file_size, row["sample_id"])


def _build_recovery_decision() -> None:
    lines = [
        "# Core9 Recovery Decision",
        "",
        "- current_global_best_run: `stage2_ensemble_s2_004_s2_003`",
        "- current_phase_status: `stage3_launch_after_stage2_ensemble_completion`",
        "- root_problem_hypothesis: `teacher_student_is_fixed_but_single_model_capacity_plus_data_diversity_is_still_insufficient_for_the_learn_work_tradeoff`",
        "- remaining_allowed_change_scope: `freeze_best_stage2_stack_then_do_split_policy_repair_full9_coverage_and_minimal_wlasl_learn_work_augmentation_for_single_model_convergence`",
        "- recommended_recovery_path: `formalize_stage2_best_stack_then_train_stage3_single_model_from_s2_004_with_repaired_fold_policy_and_train_only_wlasl_learn_work_augmentation`",
        "- why_not_resume_phase2_directly: `stage2_already_reached_its_goal_with_ensemble_but_did_not_produce_a_single_model_solution_so_the_next_step_is_an_isolated_stage3_convergence_line`",
        "- next_action_type: `training`",
        "- manual_intervention_required_after_review: `no`",
        "",
        "## Answers",
        "",
        "- Is the current model family still worth continuing?: `yes_but_only_with_s2_004_as_the_frozen_backbone_reference_and_with_added_learn_work_diversity`",
        "- Under V10 constraints, what allowed changes remain insufficiently explored?: `explicit_stage3_fold_policy_repair_full9_eval_and_external_train_only_learn_work_augmentation_have_not_been_formalized_yet`",
        "- Are OBS failures more likely due to training weakness, inference weakness, or both?: `the_remaining_stage2_gap_is_mainly_training_weakness_on_learn_work_because_inference_switching_only_masks_the_single_model_tradeoff`",
        "- What is the next best action?: `freeze_the_ensemble_as_deployable_best_known_stack_then_run_stage3_single_model_convergence_with_wlasl_learn_work_augmentation`",
    ]
    _write_md(RECOVERY_DECISION, lines)


def _build_split_policy(final_rows: list[dict[str, str]], folds: int) -> list[dict[str, Any]]:
    active_rows = [row for row in final_rows if row["exclude_from_train"] == "no"]
    non_test_rows = [row for row in active_rows if row["experiment_split"] in {"train_dev", "val"}]
    by_gloss: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in non_test_rows:
        by_gloss[row["gloss"]].append(row)

    repaired_val_ids: set[str] = set()
    repaired_reason: dict[str, str] = {}
    for gloss in CORE9_CLASSES:
        candidates = by_gloss.get(gloss, [])
        if not candidates:
            continue
        chosen = max(candidates, key=_val_choice_score)
        repaired_val_ids.add(chosen["sample_id"])
        repaired_reason[chosen["sample_id"]] = "preserve_existing_val" if chosen["experiment_split"] == "val" else "promote_train_dev_to_val"

    fold_assignments: dict[str, int] = {}
    for gloss in CORE9_CLASSES:
        candidates = sorted(by_gloss.get(gloss, []), key=lambda row: row["sample_id"])
        for idx, row in enumerate(candidates):
            fold_assignments[row["sample_id"]] = idx % folds

    policy_rows: list[dict[str, Any]] = []
    for row in active_rows:
        sample_id = row["sample_id"]
        if row["experiment_split"] == "test":
            stage3_split = "holdout_test"
            stage3_fold = ""
            reason = "preserve_existing_test_holdout"
        elif sample_id in repaired_val_ids:
            stage3_split = "val_repaired"
            stage3_fold = str(fold_assignments[sample_id])
            reason = repaired_reason[sample_id]
        else:
            stage3_split = "train_repaired"
            stage3_fold = str(fold_assignments[sample_id])
            reason = "remaining_non_test_pool"
        policy_rows.append(
            {
                "sample_id": sample_id,
                "gloss": row["gloss"],
                "original_split": row["experiment_split"],
                "stage3_repaired_split": stage3_split,
                "stage3_cv_fold": stage3_fold,
                "selection_reason": reason,
                "review_flag": row["review_flag"],
                "frame_count_used": row["frame_count_used"],
                "exclude_from_train": row["exclude_from_train"],
            }
        )

    _write_csv(SPLIT_POLICY_CSV, policy_rows)

    original_val_classes = sorted({row["gloss"] for row in active_rows if row["experiment_split"] == "val"})
    repaired_val_classes = sorted({row["gloss"] for row in policy_rows if row["stage3_repaired_split"] == "val_repaired"})
    original_missing = [gloss for gloss in CORE9_CLASSES if gloss not in original_val_classes]
    repaired_missing = [gloss for gloss in CORE9_CLASSES if gloss not in repaired_val_classes]
    fold_coverages: dict[int, list[str]] = defaultdict(list)
    for gloss in CORE9_CLASSES:
        gloss_rows = [row for row in policy_rows if row["gloss"] == gloss and row["stage3_cv_fold"] != ""]
        for fold_idx in range(folds):
            if any(int(row["stage3_cv_fold"]) == fold_idx for row in gloss_rows):
                fold_coverages[fold_idx].append(gloss)

    lines = [
        "# Core9 Stage 3 Split Policy Summary",
        "",
        f"- source_manifest: `{FINAL_MANIFEST}`",
        f"- repaired_policy_csv: `{SPLIT_POLICY_CSV}`",
        f"- non_test_samples_considered: `{len(non_test_rows)}`",
        f"- repaired_val_count: `{len(repaired_val_ids)}`",
        f"- original_missing_val_classes: `{', '.join(original_missing) if original_missing else 'none'}`",
        f"- repaired_missing_val_classes: `{', '.join(repaired_missing) if repaired_missing else 'none'}`",
        "",
        "## Repaired Validation Coverage",
        "",
    ]
    for gloss in CORE9_CLASSES:
        chosen = next((row for row in policy_rows if row["gloss"] == gloss and row["stage3_repaired_split"] == "val_repaired"), None)
        if chosen is None:
            continue
        lines.append(f"- `{gloss}` -> `{chosen['sample_id']}` ({chosen['selection_reason']})")

    lines += ["", "## Fold Coverage", ""]
    for fold_idx in range(folds):
        coverage = ", ".join(sorted(fold_coverages.get(fold_idx, [])))
        lines.append(f"- fold `{fold_idx}` covers: `{coverage}`")
    _write_md(SPLIT_POLICY_SUMMARY, lines)
    return policy_rows


def _build_local_test_manifest() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for video_path in sorted(TEST_VIDEO_DIR.glob("*.mp4")):
        label = video_path.stem.split("_", 1)[0].upper()
        rows.append(
            {
                "video_id": video_path.stem,
                "video_path": str(video_path),
                "expected_label": label,
                "source_split": "stage3_local_testvideo",
                "used_for_training": "no",
                "notes": f"source=test_video_dir;file={video_path.name}",
                "sample_id": "",
                "clip_start_frame": "",
                "clip_end_frame": "",
            }
        )
    _write_csv(LOCAL_TEST_MANIFEST_CSV, rows)
    summary_lines = [
        "# Core9 Stage 3 Local Test Video Manifest Summary",
        "",
        f"- manifest: `{LOCAL_TEST_MANIFEST_CSV}`",
        f"- total_videos: `{len(rows)}`",
        f"- covered_labels: `{', '.join(sorted({row['expected_label'] for row in rows})) if rows else 'none'}`",
    ]
    _write_md(LOCAL_TEST_MANIFEST_SUMMARY, summary_lines)
    return rows


def _build_full9_manifest(final_rows: list[dict[str, str]], experiment_rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    final_row_lookup = {row["sample_id"]: row for row in final_rows}
    sample_id_to_index = {row["sample_id"]: row for row in experiment_rows}
    final_sample_ids = {row["sample_id"] for row in final_rows}

    base_rows: list[dict[str, Any]] = []
    for row in _read_csv(OBS_EVAL_MANIFEST):
        base_rows.append(dict(row))

    covered_labels = {row["expected_label"] for row in base_rows}
    missing_labels = [gloss for gloss in CORE9_CLASSES if gloss not in covered_labels]

    selected_external: list[dict[str, str]] = []
    for gloss in missing_labels:
        candidates = [
            row for row in experiment_rows
            if row["gloss"] == gloss
            and Path(row["local_path"]).exists()
            and (
                row["sample_id"] not in final_sample_ids
                or final_row_lookup.get(row["sample_id"], {}).get("experiment_split") in {"val", "test"}
            )
        ]
        if not candidates:
            continue
        chosen = max(candidates, key=_candidate_score)
        selected_external.append(chosen)
        selection_tag = "stage3_external_full9_fill"
        if chosen["sample_id"] in final_row_lookup:
            selection_tag = f"stage3_final_{final_row_lookup[chosen['sample_id']]['experiment_split']}_fill"
        base_rows.append(
            {
                "video_id": chosen["video_id"],
                "video_path": chosen["local_path"],
                "expected_label": chosen["gloss"],
                "source_split": "stage3_external_eval",
                "used_for_training": "no",
                "notes": (
                    f"sample_id={chosen['sample_id']};selection={selection_tag};"
                    f"source={chosen['source']};confidence_tier={chosen['confidence_tier']};"
                    f"clip_boundary_type={chosen['clip_boundary_type']}"
                ),
                "sample_id": chosen["sample_id"],
                "clip_start_frame": chosen["clip_start_frame"],
                "clip_end_frame": chosen["clip_end_frame"],
            }
        )

    base_rows.sort(key=lambda row: (CORE9_CLASSES.index(row["expected_label"]), str(row["video_id"])))
    _write_csv(FULL9_MANIFEST_CSV, base_rows)

    summary_lines = [
        "# Core9 Stage 3 Full 9-Class Eval Manifest Summary",
        "",
        f"- manifest: `{FULL9_MANIFEST_CSV}`",
        f"- total_videos: `{len(base_rows)}`",
        f"- preserved_official_obs_rows: `{len(_read_csv(OBS_EVAL_MANIFEST))}`",
        f"- external_fill_count: `{len(selected_external)}`",
        f"- missing_labels_after_fill: `{', '.join([gloss for gloss in CORE9_CLASSES if gloss not in {row['expected_label'] for row in base_rows}]) or 'none'}`",
        "",
        "## External Fill Choices",
        "",
    ]
    if selected_external:
        for row in selected_external:
            summary_lines.append(
                f"- `{row['gloss']}` -> `{row['sample_id']}` video_id=`{row['video_id']}` source=`{row['source']}` confidence=`{row['confidence_tier']}`"
            )
    else:
        summary_lines.append("- none")
    _write_md(FULL9_MANIFEST_SUMMARY, summary_lines)
    return base_rows


def _select_wlasl_aug_candidates(final_rows: list[dict[str, str]], experiment_rows: list[dict[str, str]], max_aug_per_class: int) -> list[dict[str, Any]]:
    final_sample_ids = {row["sample_id"] for row in final_rows}
    selected: list[dict[str, Any]] = []
    for gloss in sorted(LEARN_WORK_GLOSSES):
        candidates = [
            row for row in experiment_rows
            if row["gloss"] == gloss
            and row["sample_id"] not in final_sample_ids
            and Path(row["local_path"]).exists()
        ]
        candidates = sorted(candidates, key=_candidate_score, reverse=True)[:max_aug_per_class]
        for rank, row in enumerate(candidates, start=1):
            selected.append(
                {
                    **row,
                    "selection_rank": rank,
                    "selection_reason": "stage3_learn_work_external_augmentation",
                }
            )
    _write_csv(WLASL_AUG_CANDIDATES_CSV, selected)
    return selected


def _build_aug_training_manifest_row(sequence_row: dict[str, str], candidate_row: dict[str, str]) -> dict[str, str]:
    short_sequence_flag = "yes" if int(sequence_row["frame_count_original"]) < int(sequence_row["sequence_length"]) else "no"
    return {
        "sample_id": sequence_row["sample_id"],
        "gloss": sequence_row["gloss"],
        "class_index_19": sequence_row["class_index_19"],
        "class_index_9": str(CORE9_CLASS_INDEX[sequence_row["gloss"]]),
        "experiment_split": "aug_train",
        "sequence_output_path": sequence_row["sequence_output_path"],
        "sequence_length": sequence_row["sequence_length"],
        "frame_count_original": sequence_row["frame_count_original"],
        "frame_count_used": sequence_row["frame_count_used"],
        "qa_pass": "yes",
        "review_flag": "yes",
        "review_reason": "stage3_external_wlasl_augmentation",
        "split_caveat_gloss": "yes",
        "short_sequence_flag": short_sequence_flag,
        "training_prep_status": "stage3_wlasl_aug_ready",
        "training_prep_note": f"external_wlasl_aug;source={candidate_row['source']};not_for_formal_benchmark",
        "manual_review_status": "stage3_auto_selected",
        "manual_keep_decision": "keep",
        "exclude_from_train": "no",
        "manual_review_note": (
            f"video_id={candidate_row['video_id']};confidence_tier={candidate_row['confidence_tier']};"
            f"clip_boundary_type={candidate_row['clip_boundary_type']}"
        ),
    }


def _run_wlasl_augmentation_pipeline(candidates: list[dict[str, Any]]) -> list[dict[str, str]]:
    extraction_cfg = ExtractionConfig(
        output_root=LANDMARK_OUTPUT_ROOT,
        code_commit=get_code_commit(),
        mediapipe_version=getattr(mp, "__version__", "unknown"),
    )
    sequence_cfg = SequenceExportConfig(output_root=SEQUENCE_OUTPUT_ROOT)

    landmark_rows: list[dict[str, Any]] = []
    retry_rows: list[dict[str, Any]] = []
    sequence_rows: list[dict[str, str]] = []
    training_rows: list[dict[str, str]] = []

    for candidate in candidates:
        sample = {
            "sample_id": candidate["sample_id"],
            "gloss": candidate["gloss"],
            "class_index_19": candidate["class_index_19"],
            "experiment_split": "aug_train",
            "local_path": candidate["local_path"],
            "clip_start_frame": candidate["clip_start_frame"],
            "clip_end_frame": candidate["clip_end_frame"],
            "clip_boundary_type": candidate["clip_boundary_type"],
        }
        result_row, sample_retry_rows = run_sample_with_retries(sample, extraction_cfg)
        merged_landmark_row = {**candidate, **result_row}
        errors = validate_result_row(result_row)
        if errors:
            merged_landmark_row["validation_errors"] = ";".join(errors)
        else:
            merged_landmark_row["validation_errors"] = ""
        landmark_rows.append(merged_landmark_row)
        retry_rows.extend(sample_retry_rows)

        if result_row["extraction_status"] != "success" or errors:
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
        sequence_row = export_sample(export_row, sequence_cfg)
        sequence_rows.append(sequence_row)
        training_rows.append(_build_aug_training_manifest_row(sequence_row, candidate))

    _write_csv(WLASL_AUG_LANDMARK_RESULTS_CSV, landmark_rows)
    _write_csv(WLASL_AUG_RETRY_CSV, retry_rows, fieldnames=["sample_id", "gloss", "experiment_split", "retry_count", "last_error_type", "final_status"])
    _write_csv(WLASL_AUG_SEQUENCE_CSV, sequence_rows)
    _write_csv(WLASL_AUG_TRAINING_MANIFEST, training_rows, fieldnames=[
        "sample_id", "gloss", "class_index_19", "class_index_9", "experiment_split", "sequence_output_path",
        "sequence_length", "frame_count_original", "frame_count_used", "qa_pass", "review_flag", "review_reason",
        "split_caveat_gloss", "short_sequence_flag", "training_prep_status", "training_prep_note",
        "manual_review_status", "manual_keep_decision", "exclude_from_train", "manual_review_note",
    ])

    per_gloss = Counter(row["gloss"] for row in training_rows)
    summary_lines = [
        "# Core9 Stage 3 WLASL Augmentation Summary",
        "",
        f"- candidates_csv: `{WLASL_AUG_CANDIDATES_CSV}`",
        f"- landmark_results_csv: `{WLASL_AUG_LANDMARK_RESULTS_CSV}`",
        f"- sequence_manifest_csv: `{WLASL_AUG_SEQUENCE_CSV}`",
        f"- training_manifest_csv: `{WLASL_AUG_TRAINING_MANIFEST}`",
        f"- candidate_count: `{len(candidates)}`",
        f"- successful_sequence_exports: `{len(training_rows)}`",
        f"- per_gloss_success: `{'; '.join(f'{gloss}:{per_gloss[gloss]}' for gloss in sorted(per_gloss)) if per_gloss else 'none'}`",
        "",
        "## Selection",
        "",
    ]
    if candidates:
        for row in candidates:
            summary_lines.append(
                f"- `{row['sample_id']}` gloss=`{row['gloss']}` source=`{row['source']}` confidence=`{row['confidence_tier']}` boundary=`{row['clip_boundary_type']}`"
            )
    else:
        summary_lines.append("- none")
    _write_md(WLASL_AUG_SUMMARY, summary_lines)
    return training_rows


def _build_stack_configs() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    single_cfg = {
        "stack_id": "stage3_best_single_s2_004",
        "stack_type": "single",
        "run_reference": "stage2_run_s2_004",
        "threshold": 0.25,
        "stability_ratio_min": 0.35,
        "false_trigger_ratio_max": 0.60,
        "decision_mode": "accepted_majority",
        "default_manifest_path": str(FULL9_MANIFEST_CSV),
        "notes": "frozen best single from stage2 before any stage3 single-model convergence attempt",
    }
    ensemble_cfg = {
        "stack_id": "stage3_best_ensemble_s2_004_s2_003",
        "stack_type": "ensemble",
        "primary_run_reference": "stage2_run_s2_004",
        "secondary_run_reference": "stage2_run_s2_003",
        "switch_from_label": "WORK",
        "switch_to_label": "LEARN",
        "threshold": 0.25,
        "stability_ratio_min": 0.35,
        "false_trigger_ratio_max": 0.60,
        "decision_mode": "accepted_majority",
        "default_manifest_path": str(FULL9_MANIFEST_CSV),
        "notes": "frozen best two-model ensemble from stage2 with work-to-learn secondary confirmation",
    }
    STACK_SINGLE_CONFIG.write_text(json.dumps(single_cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    STACK_ENSEMBLE_CONFIG.write_text(json.dumps(ensemble_cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    best_known = {
        "timestamp": __import__("time").strftime("%Y-%m-%d %H:%M:%S"),
        "best_single": {
            "run_reference": "stage2_run_s2_004",
            "stack_config_path": str(STACK_SINGLE_CONFIG),
            "legacy_test_video_score": "7/9",
            "status": "frozen_stage2_leader_before_stage3_single_model_attempts",
        },
        "best_ensemble": {
            "run_reference": "stage2_ensemble_s2_004_s2_003",
            "stack_config_path": str(STACK_ENSEMBLE_CONFIG),
            "legacy_test_video_score": "9/9",
            "status": "frozen_stage2_leader_and_initial_best_known_stack",
        },
        "best_known_stack_type": "ensemble",
        "default_full9_manifest": str(FULL9_MANIFEST_CSV),
        "default_local_test_manifest": str(LOCAL_TEST_MANIFEST_CSV),
    }
    BEST_KNOWN_STACK.write_text(json.dumps(best_known, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    summary_lines = [
        "# Core9 Stage 3 Stack Summary",
        "",
        f"- best_single_config: `{STACK_SINGLE_CONFIG}`",
        f"- best_ensemble_config: `{STACK_ENSEMBLE_CONFIG}`",
        f"- best_known_stack_json: `{BEST_KNOWN_STACK}`",
        "",
        "## Frozen Baselines",
        "",
        "- best_single: `stage2_run_s2_004` (7/9 legacy test_video)",
        "- best_ensemble: `stage2_ensemble_s2_004_s2_003` (9/9 legacy test_video)",
    ]
    _write_md(STACK_SUMMARY, summary_lines)


def main() -> int:
    args = parse_args()
    final_rows = _read_csv(FINAL_MANIFEST)
    experiment_rows = _read_csv(EXPERIMENT_INDEX)

    _build_recovery_decision()
    _build_split_policy(final_rows, args.folds)
    _build_local_test_manifest()
    _build_full9_manifest(final_rows, experiment_rows)
    aug_candidates = _select_wlasl_aug_candidates(final_rows, experiment_rows, args.max_aug_per_class)
    _run_wlasl_augmentation_pipeline(aug_candidates)
    _build_stack_configs()

    print(RECOVERY_DECISION)
    print(SPLIT_POLICY_CSV)
    print(FULL9_MANIFEST_CSV)
    print(LOCAL_TEST_MANIFEST_CSV)
    print(WLASL_AUG_TRAINING_MANIFEST)
    print(STACK_SINGLE_CONFIG)
    print(STACK_ENSEMBLE_CONFIG)
    print(BEST_KNOWN_STACK)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())