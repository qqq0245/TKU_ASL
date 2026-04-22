# Project Inventory

- Last updated: 2026-04-23

## Top-Level Active Areas

| path | role | current note |
| --- | --- | --- |
| `configs/` | runtime and experiment configs | contains demo, route, llm, training, profile configs |
| `scripts/` | training, eval, showcase, preprocessing, diagnostics | active and legacy scripts are mixed |
| `llm/` | Ollama client and sentence postprocess | active in UI postprocessing path |
| `stitch/app/` | desktop UI, controllers, services | active primary UI codebase |
| `reports/` | experiment and acceptance evidence | large historical surface; needs latest/archive indexing |
| `demo_outputs/` | showcase and UI run artifacts | active evidence store for sentence demo |
| `checkpoints/` | model checkpoints | includes final29 and demo8 |
| `dataset/` | manifests, processed outputs, demo inputs | verified processed metadata present |
| `ui/` | compatibility shim surface | retained only for older lightweight imports; not the primary UI codebase |
| portable bundle scripts/docs | cleaned handoff/export surface | use `scripts/create_portable_bundle.py`, `scripts/verify_portable_bundle.py`, `README_PORTABLE_BUNDLE.md`, `docs/portable_bundle_inventory.md` |
| `.github/` | GitHub-ready repository structure | lightweight structure check workflow for upload handoff |

## Active Runtime Boundary

- Canonical active surface: `docs/project_runtime_surface.md`
- First isolated script batch: `docs/project_isolated_surface.md`

## Key Runtime Entry Points

| entry | purpose | status |
| --- | --- | --- |
| `stitch/app/main.py` | desktop app entry | active |
| `scripts/infer_sentence_demo.py` | sentence inference engine | active |
| `scripts/run_demo_showcase.py` | showcase batch runner | active, route-aware and freshly revalidated |
| `scripts/stitch_smoke_test.py` | headless UI smoke tests | active |
| `scripts/capture_ui_layout_snapshots.py` | offscreen UI layout artifact capture | active verification helper |
| `scripts/capture_ui_runtime_walkthrough.py` | offscreen UI walkthrough capture | active verification helper |
| `scripts/capture_ui_interactive_validation.py` | near-interactive GUI validation for route defaults and correction flow | active verification helper |
| `scripts/diagnose_runtime_env.py` | runtime diagnostics | active |
| `scripts/create_portable_bundle.py` | build a cleaned portable handoff folder outside repo root | active handoff helper |
| `scripts/verify_portable_bundle.py` | run machine validation from the portable bundle root | active handoff helper |
| `docs/portable_bundle_inventory.md` | portable handoff surface definition | active bundle inventory reference |
| `docs/github_upload_strategy.md` | GitHub upload constraints and policy | active handoff reference |
| `reports/portable_bundle_validation/portable_bundle_validation_latest.md` | stable latest machine-validation report | active handoff verification reference |
| `reports/portable_bundle_validation/portable_bundle_validation_latest.json` | stable latest machine-validation JSON summary | active handoff verification reference |
| `scripts/evaluate_demo_mode_ab.py` | final29 vs demo8 A/B | active research verification |
| `scripts/tune_sentence_decoder.py` | constrained-demo tuning sweep | active research verification |
| `scripts/evaluate_hard_negative_pairs.py` | named hard-negative audit | active verification helper |

## Module Inventory

### `scripts/`

- Active app/demo runtime:
  - `infer_sentence_demo.py`
  - `run_demo_showcase.py`
  - `stitch_smoke_test.py`
  - `capture_ui_layout_snapshots.py`
  - `capture_ui_runtime_walkthrough.py`
  - `capture_ui_interactive_validation.py`
  - `diagnose_runtime_env.py`
- Active training/eval:
  - `train_skeleton.py`
  - `train_rgb.py`
  - `train_fusion.py`
  - `eval_skeleton.py`
  - `eval_rgb.py`
  - `eval_fusion.py`
- Active showcase validation / research:
  - `evaluate_self_recorded_demo.py`
  - `evaluate_new_failed_only_recordings.py`
  - `evaluate_demo_mode_ab.py`
  - `tune_sentence_decoder.py`
  - `evaluate_hard_negative_pairs.py`
  - `infer_clip.py`
- Active data pipeline:
  - `build_manifest.py`
  - `preprocess_videos.py`
  - `extract_skeletons.py`
  - `export_demo_assets.py`
- Supporting shared module:
  - `final29_train_common.py`
- Legacy / historical:
  - `scripts/legacy/`
  - `scripts/legacy/README.md`
  - `scripts/legacy/phase2/`
  - `scripts/legacy/core9/`
  - `scripts/legacy/stage3/`
  - `scripts/legacy/self_recorded/`
  - `scripts/legacy/workspace/`
  - `scripts/legacy/literature/`
- Non-source clutter to avoid treating as entrypoints:
  - `scripts/__pycache__/`

### `llm/`

- Active runtime package:
  - `postprocess_sentence.py`
  - `ollama_client.py`
  - `prompt_templates.py`
- Export surface:
  - `llm/__init__.py` exposes `SentencePostProcessor`
- Non-source clutter:
  - `llm/__pycache__/`

### `stitch/app/`

- App bootstrap:
  - `main.py`
  - `README.md`
- Controllers:
  - `controllers/navigation_controller.py`
  - `controllers/video_controller.py`
  - `controllers/realtime_controller.py`
- Services:
  - `services/inference_service.py`
  - `services/inference_bridge.py`
  - `services/llm_correction_worker.py`
  - `services/video_inference_worker.py`
  - `services/realtime_inference_worker.py`
  - `services/profile_loader.py`
- UI pages:
  - `ui/main_window.py`
  - `ui/pages/video_page.py`
  - `ui/pages/realtime_page.py`
  - `ui/pages/history_page.py`
  - `ui/pages/home_page.py`
  - `ui/pages/settings_page.py`
  - `ui/pages/tutorials_page.py`
- Reusable widgets:
  - `ui/widgets/candidate_list.py`
  - `ui/widgets/result_card.py`
  - `ui/widgets/uncertainty_panel.py`
  - `ui/widgets/upload_dropzone.py`
  - `ui/widgets/video_preview_widget.py`
  - `ui/widgets/camera_preview_widget.py`
  - `ui/widgets/collapsible_panel.py`
  - `ui/widgets/quality_tip_card.py`
  - `ui/widgets/side_nav.py`
  - `ui/widgets/status_chip.py`
  - `ui/widgets/top_nav.py`
- Theme assets:
  - `resources/qss/theme.qss`
- Compatibility shims:
  - `ui/uncertainty_panel.py`
  - `ui/inference_bridge.py`
  - `ui/README.md`
  - repo-root shim retained so older imports continue working while the active widget now lives under `stitch/app/ui/widgets/`
- Non-source clutter:
  - `__pycache__/` folders throughout the tree

## Model / Artifact Inventory

| artifact | location | note |
| --- | --- | --- |
| final29 skeleton checkpoint | `checkpoints/final29/skeleton/best.pt` | present |
| final29 rgb checkpoint | `checkpoints/final29/rgb/best.pt` | present |
| final29 fusion checkpoint | `checkpoints/final29/fusion/best.pt` | present |
| portable bundle validation evidence | `reports/portable_bundle_validation/` | present after bundle-local verification |
| final29 manifest | `dataset/manifests/final29_manifest.csv` | present |
| phase2 latest manifest | `dataset/manifests/phase2/final29_manifest_phase2_latest.csv` | present |
| demo inputs v2 | `dataset/processed/final29/demo_inputs_v2/` | present |
| showcase outputs | `demo_outputs/final29_showcase/` | present |
| route fallback attempt evidence | `demo_outputs/final29_showcase/ui_runs/20260420_144136_629996/run_summary.json` | attempted but not selected |
| route fallback adopted evidence | `demo_outputs/final29_showcase/ui_runs/20260420_145554_831714/run_summary.json` | fallback selected by current bridge logic |
| interactive route-default evidence | `demo_outputs/final29_showcase/ui_runs/20260420_164100_387741/run_summary.json` | GUI quick-demo default aligned with route policy |
| interactive slow-correction evidence | `demo_outputs/final29_showcase/ui_runs/20260420_164113_323257/llm/corrected_result.json` | near-interactive correction success artifact |
| interactive timeout evidence | `demo_outputs/final29_showcase/ui_runs/20260420_164158_191139/llm/corrected_result.json` | near-interactive timeout failure artifact |
| interactive stale-state evidence | `demo_outputs/final29_showcase/ui_runs/20260420_164242_335934/llm/corrected_result.json` | rapid re-click now preserves latest token state |
| ui_runs logical archive manifest | `demo_outputs/final29_showcase/ui_runs/archive_alias_manifest.json` | classifies pinned and historical batches without moving frozen historical paths |
| root reports archive batches | `reports/archive/transient_logs/20260420_batch1/` ... `20260420_batch5/` | staged low-risk archive batches have reduced root transient clutter to the cited diagnosis pair |

## Verified Counts

| item | value | source |
| --- | --- | --- |
| preprocess metadata rows | 776 | `dataset/processed/final29/metadata/preprocess_metadata.csv` |
| skeleton metadata rows | 776 | `dataset/processed/final29/metadata/skeleton_metadata.csv` |
| preprocess failure rows | 0 | `reports/phase3/preprocess_failures.csv` |
| skeleton failure rows | 0 | `reports/phase3/skeleton_failures.csv` |

## Immediate Cleanup Targets

1. Keep active runtime/eval scripts in place, but document `__pycache__` and `scripts/legacy/` as non-entrypoint surfaces before any file move.
2. Distinguish active showcase outputs from archived `demo_outputs` runs, with the two route-fallback acceptance runs kept as named reference artifacts.
3. Consolidate report pointers in `docs/` so later report-writing agents do not need to rediscover the evidence tree.
4. Keep newly isolated `scripts/legacy/*` paths out of the root active surface unless a later regression-tested reason requires restoration.
