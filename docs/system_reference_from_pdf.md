# System Reference From PDF

- Source reference: `C:/Users/qqq0245/Downloads/1.pdf`
- Extracted on: 2026-04-22
- Purpose: map the user-provided planning PDF into the current verified repo/runtime surface

## PDF Requirements Mapped To Current Repo

| PDF requirement | Current repo surface |
| --- | --- |
| Fusion as primary ASL model | `checkpoints/final29/fusion/best.pt`, `scripts/infer_sentence_demo.py`, `configs/final29_demo_route_config.json` |
| RGB as fallback / backup model | `checkpoints/final29/rgb/best.pt`, route policy and fallback wiring in `stitch/app/services/inference_bridge.py` |
| 29-class ASL recognition | `configs/final29_data_config.json`, `dataset/manifests/final29_manifest.csv`, `dataset/manifests/phase2/final29_manifest_phase2_latest.csv` |
| Confidence-based decision and fallback | `scripts/infer_sentence_demo.py`, `stitch/app/services/inference_bridge.py`, `stitch/app/services/inference_service.py` |
| PyQt6 desktop UI | `stitch/app/main.py`, `stitch/app/ui/` |
| Uncertain candidate interaction | `stitch/app/ui/pages/video_page.py`, `stitch/app/ui/widgets/uncertainty_panel.py` |
| LLM postprocess with Ollama | `llm/postprocess_sentence.py`, `llm/ollama_client.py`, `configs/final29_llm_config.json` |
| Demo route with three fixed sentences | `configs/final29_demo_route_config.json`, `dataset/processed/final29/demo_inputs_v2/`, `scripts/run_demo_showcase.py` |
| Multi-stage training / evaluation | `scripts/train_skeleton.py`, `scripts/train_rgb.py`, `scripts/train_fusion.py`, `scripts/eval_skeleton.py`, `scripts/eval_rgb.py`, `scripts/eval_fusion.py` |

## Packaging Decision

The portable handoff bundle keeps the full active final29 runtime plus the processed data and checkpoints needed to execute:

1. checkpoint-based evaluation smoke checks
2. sentence showcase inference
3. UI smoke and near-interactive validation
4. optional desktop launch

Historical code that is useful for traceability but not required for the active runtime is preserved under `legacy/` inside the portable bundle.
