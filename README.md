# TKU_ASL

ASL video recognition project with a PyQt6 desktop UI, final29 sentence-demo runtime, route-aware Fusion/RGB fallback, and optional Ollama LLM post-processing.

## Repository Focus

This repository is organized around the current verified `final29` mainline:

- `stitch/app/`: active desktop UI
- `scripts/`: active training, evaluation, demo, and verification entrypoints
- `configs/`: runtime, route, LLM, and training configs
- `llm/`: local Ollama post-processing
- `checkpoints/final29/`: mainline checkpoints
- `dataset/processed/final29/`: processed data used by current eval/demo flow
- `demo_outputs/final29_showcase/`: current showcase outputs
- `legacy/` inside the portable bundle: preserved historical code that is not part of the active runnable surface

## Quick Start

Install dependencies:

```bash
pip install -r requirements_portable.txt
```

Run the verified showcase route:

```bash
python scripts/run_demo_showcase.py
```

Run the desktop UI:

```bash
python stitch/app/main.py
```

Run the machine validation set:

```bash
python scripts/verify_portable_bundle.py
```

The latest machine-validation evidence is written to:

- `reports/portable_bundle_validation/portable_bundle_validation_latest.json`
- `reports/portable_bundle_validation/portable_bundle_validation_latest.md`

## Main Verified Flows

1. Checkpoint-based evaluation smoke:
   `python scripts/eval_skeleton.py --smoke`
   `python scripts/eval_rgb.py --smoke`
   `python scripts/eval_fusion.py --smoke`
2. Sentence showcase route:
   `python scripts/run_demo_showcase.py`
3. UI smoke and near-interactive validation:
   `python scripts/stitch_smoke_test.py`
   `python scripts/capture_ui_interactive_validation.py`
4. Optional desktop launch:
   `python stitch/app/main.py`

## Portable Bundle

To create the cleaned handoff folder outside the current workspace:

```bash
python scripts/create_portable_bundle.py --force
```

The generated folder includes active code, required data/checkpoints, evidence docs, and a `legacy/` area for historical code preservation.

## GitHub Upload Note

The portable bundle currently weighs about 1.0 GB including processed data and checkpoints. That is still below GitHub's hard 2 GB push limit, but it is already around the size range where GitHub recommends keeping repositories smaller for healthier performance. If future assets grow, move large binary assets such as processed datasets, videos, and checkpoints to Git LFS or GitHub Releases instead of normal Git history.

GitHub references:

- [Repository limits](https://docs.github.com/en/repositories/creating-and-managing-repositories/repository-limits)
- [About Git Large File Storage](https://docs.github.com/repositories/working-with-files/managing-large-files/about-git-large-file-storage)
