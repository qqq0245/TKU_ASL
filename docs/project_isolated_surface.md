# Project Isolated Surface

- Last updated: 2026-04-20
- Purpose: record the first physical isolation batch that moved non-mainline scripts out of the root `scripts/` surface

## Isolation Policy

This batch only moved scripts that met both of these conditions:

1. not listed as current runtime/eval entrypoints in the active inventory
2. no references found in the current `docs/`, `stitch/app/`, `configs/`, or `scripts/README.md` control surface

These files are preserved for traceability, but they are no longer part of the first-glance active script surface.

## 1. Phase 2 historical collection utilities

Moved to `scripts/legacy/phase2/`:

- `aslfex_collection_guide.py`
- `fetch_asllvd_supplementary.py`
- `handspeak_curation_guide.py`
- `phase2_collect.py`
- `phase2_collection_orchestrator.py`
- `phase2_collection_tools.py`
- `phase2_dedup.py`
- `phase2_merge_manifest.py`
- `phase2_supplementation.py`

## 2. Core9 historical utilities

Moved to `scripts/legacy/core9/`:

- `core9_export_sequence_v1.py`
- `core9_obs_eval.py`
- `core9_sequence_quality_qa.py`
- `core9_stage3_eval_stack.py`
- `core9_stage3_expand_wlasl_aug.py`
- `core9_stage3_finalize_run.py`
- `core9_stage3_prepare_assets.py`
- `review_core9_sequence_spotcheck.py`

## 3. Stage3 historical experiment utilities

Moved to `scripts/legacy/stage3/`:

- `stage3_batch_eval.py`
- `stage3_extract_pair_specific_videos.py`
- `stage3_finalize_pair_convergence.py`
- `stage3_generate_pair_manifests.py`
- `stage3_pair_convergence_report.py`
- `stage3_postfreeze_inference_tuning.py`
- `stage3_process_pair_aug.py`
- `stage3_run_pair_experiments.py`
- `stage3_wlasl_inventory.py`

## 4. Other isolated historical utilities

- `scripts/legacy/self_recorded/analyze_failed_self_recorded_cases.py`
- `scripts/legacy/workspace/organize_workspace_catalog.py`
- `scripts/legacy/literature/build_literature_report.py`
- `scripts/legacy/wlasl/wlasl_inventory.py`

## 5. Follow-up Rule

If any future report or workflow still needs one of these files, reference it via its new `scripts/legacy/...` path and do not silently move it back into the root `scripts/` surface.
