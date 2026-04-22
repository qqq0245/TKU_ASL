# Scripts Layout

This folder now keeps the active `final29` sentence-demo surface at the root and moves historical utilities under `scripts/legacy/`.

## Active Runtime Surface

- `infer_sentence_demo.py`
  - Main sentence-level inference engine used by the UI bridge and showcase tooling.
- `run_demo_showcase.py`
  - Route-aware formal showcase batch runner for the three locked demo sentences.
- `stitch_smoke_test.py`
  - Headless UI smoke test entrypoint.
- `capture_ui_layout_snapshots.py`
  - Offscreen multi-viewport UI snapshot generator for layout evidence.
- `capture_ui_runtime_walkthrough.py`
  - Offscreen walkthrough capture for selected / in-progress / completed UI states using a real inference run.
- `capture_ui_interactive_validation.py`
  - Near-interactive GUI validation for quick-demo route defaults, slow correction, timeout failure, and rapid re-click stale-state protection.
- `diagnose_runtime_env.py`
  - Runtime environment diagnostics for the desktop/UI path.

## Active Training and Evaluation

- `train_skeleton.py`
- `train_rgb.py`
- `train_fusion.py`
- `eval_skeleton.py`
- `eval_rgb.py`
- `eval_fusion.py`
- `infer_clip.py`
  - Single-clip classifier probe for current checkpoints.

## Active Demo Verification and Research Helpers

- `evaluate_self_recorded_demo.py`
- `evaluate_new_failed_only_recordings.py`
- `evaluate_demo_mode_ab.py`
- `tune_sentence_decoder.py`
- `evaluate_hard_negative_pairs.py`
- `build_demo8_subset.py`
- `train_demo8_fusion.py`
- `eval_demo8_fusion.py`

## Active Data / Asset Pipeline

- `build_manifest.py`
- `preprocess_videos.py`
- `extract_skeletons.py`
- `export_demo_assets.py`

## Shared Support Module

- `final29_train_common.py`
  - Shared dataset/model helpers used by the training and evaluation scripts.

## Historical / Non-Primary Surface

- `scripts/legacy/`
  - Older `core19`, `core21`, `core6`, `wlasl`, and `borderline9` utilities kept for traceability.
- `scripts/legacy/phase2/`
  - older phase2 supplementary collection helpers
- `scripts/legacy/core9/`
  - older core9-specific sequence/eval/stage3 helpers
- `scripts/legacy/stage3/`
  - older stage3 pair-convergence and postfreeze experiments
- `scripts/legacy/self_recorded/`
  - older self-recorded failure analysis helper
- `scripts/legacy/workspace/`
  - older workspace catalog utility
- `scripts/legacy/literature/`
  - older literature/report-building helper
- `__pycache__/`
  - Compiled artifacts only; not entrypoints.

## Cleanup Rule

Before moving or deleting anything in `scripts/`, check:

1. Whether it is referenced by `stitch/app/`, `configs/`, or a current docs/report path.
2. Whether it is part of the formal demo route or UI smoke path.
3. Whether a compatibility shim is needed because an old report still points at that filename.
