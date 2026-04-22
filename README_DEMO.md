# Demo Run Guide (Final29 Showcase)

## Required files
- `checkpoints/final29/fusion/best.pt`
- `checkpoints/final29/rgb/best.pt`
- `configs/final29_demo_config.json`
- `dataset/processed/final29/demo_inputs_v2/` (3 demo sentence videos)

## Run command
- Default route-aware showcase run:
```bash
python scripts/run_demo_showcase.py
```
- Windows shortcut:
```bat
run_demo_showcase.bat
```

## Output locations
- `demo_outputs/final29_showcase/json/`
- `demo_outputs/final29_showcase/csv/`
- `demo_outputs/final29_showcase/text/showcase_summary.txt`

## Optional explicit model override
- Fusion: `python scripts/run_demo_showcase.py --model fusion`
- RGB: `python scripts/run_demo_showcase.py --model rgb`
- Contrast check for a non-route run: `python scripts/run_demo_showcase.py --model fusion --also-run-contrast`

## Common troubleshooting
- If GPU not available, inference still runs on CPU but slower.
- If output is empty, check input folder contains `.mp4/.mov/.avi/.mkv/.webm/.m4v`.
- If checkpoint load fails, confirm files exist under `checkpoints/final29/.../best.pt`.
- If constrained output is wrong, verify `decode_mode` and templates in `configs/final29_demo_config.json`.
- If you want the current verified handoff package, create it with `python scripts/create_portable_bundle.py --force`.
