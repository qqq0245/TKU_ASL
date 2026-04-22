# Project Runtime Surface

- Last updated: 2026-04-20
- Purpose: isolate the current ASL final29 demo/runtime surface from historical research and collection utilities

## 1. Desktop/UI Runtime

These paths are the current user-facing system and should be treated as the primary runtime surface.

- `stitch/app/main.py`
- `stitch/app/ui/main_window.py`
- `stitch/app/ui/pages/video_page.py`
- `stitch/app/controllers/video_controller.py`
- `stitch/app/services/inference_service.py`
- `stitch/app/services/inference_bridge.py`
- `stitch/app/services/llm_correction_worker.py`
- `stitch/app/services/video_inference_worker.py`
- `llm/postprocess_sentence.py`
- `llm/ollama_client.py`

## 2. Runtime Verification / Acceptance

- `scripts/stitch_smoke_test.py`
- `scripts/capture_ui_interactive_validation.py`
- `scripts/capture_ui_layout_snapshots.py`
- `scripts/capture_ui_runtime_walkthrough.py`
- `scripts/diagnose_runtime_env.py`

## 3. Sentence Demo / Showcase Runtime

- `scripts/infer_sentence_demo.py`
- `scripts/run_demo_showcase.py`
- `configs/final29_demo_config.json`
- `configs/final29_demo_route_config.json`
- `dataset/processed/final29/demo_inputs_v2/`
- `demo_outputs/final29_showcase/`

## 4. Current Research / Evaluation Surface

These scripts are still considered active because they support current final29 verification, tuning, or comparison work.

- `scripts/evaluate_self_recorded_demo.py`
- `scripts/evaluate_new_failed_only_recordings.py`
- `scripts/retry_failed_self_recorded_cases.py`
- `scripts/evaluate_demo_mode_ab.py`
- `scripts/tune_sentence_decoder.py`
- `scripts/evaluate_hard_negative_pairs.py`
- `scripts/infer_clip.py`
- `scripts/build_demo8_subset.py`
- `scripts/train_demo8_fusion.py`
- `scripts/eval_demo8_fusion.py`

## 5. Current Data / Model Pipeline Surface

- `scripts/build_manifest.py`
- `scripts/preprocess_videos.py`
- `scripts/extract_skeletons.py`
- `scripts/export_demo_assets.py`
- `scripts/train_skeleton.py`
- `scripts/train_rgb.py`
- `scripts/train_fusion.py`
- `scripts/eval_skeleton.py`
- `scripts/eval_rgb.py`
- `scripts/eval_fusion.py`
- `scripts/final29_train_common.py`

## 6. Guardrail

If a future cleanup changes any path in this file, rerun at minimum:

1. `python -m py_compile` for the changed runtime files
2. `QT_QPA_PLATFORM=offscreen python scripts/stitch_smoke_test.py`
3. `python scripts/run_demo_showcase.py --tag <new_tag>`
