# stitch/app Runtime Guide

This is the active desktop UI codebase for the current ASL sentence-demo path.

## Primary Entry Points

- `main.py`
  - desktop app bootstrap
- `ui/main_window.py`
  - main assembled UI shell
- `services/inference_service.py`
  - UI-facing inference service
- `services/inference_bridge.py`
  - subprocess bridge into `scripts/infer_sentence_demo.py`

## Key Active UI Pages

- `ui/pages/video_page.py`
  - sentence-demo upload, candidate interaction, correction loop
- `ui/pages/realtime_page.py`
  - realtime mock/live surface

## Key Active Support Services

- `services/llm_correction_worker.py`
  - background LLM correction rerun
- `services/video_inference_worker.py`
  - background video inference worker
- `services/realtime_inference_worker.py`
  - background realtime worker
- `services/profile_loader.py`
  - runtime profile selection

## Non-Source Clutter

- `__pycache__/`
  - compiled artifacts only

## Cleanup Rule

Before moving or deleting anything under `stitch/app/`, verify:

1. `scripts/stitch_smoke_test.py` still passes
2. `stitch/app/main.py` still launches
3. `docs/project_execution_master.md` and `docs/project_artifact_index.md` do not point at the old path
