# UI Inference Integration (final29)

## Prerequisites
- `checkpoints/final29/fusion/best.pt`
- `checkpoints/final29/rgb/best.pt`
- `configs/final29_demo_config.json`
- Python environment with PyQt6, PyTorch, OpenCV, MediaPipe

## Start UI
```bash
python stitch/app/main.py
```

## Run Video Recognition In UI
1. Open `影片辨識` page.
2. Select a video (or click one of the 3 quick demo buttons).
3. Choose `模型`:
   - `fusion（預設）`
   - `rgb（備援）`
4. `模式` is now fixed to `constrained_demo` on the desktop UI surface.
5. Keep fallback enabled if you want automatic route-aware fallback such as `fusion -> rgb`.
6. Click `開始辨識`.
7. Read outputs on the right panel:
   - final sentence
   - model used
   - decode mode
   - fallback status
   - result summary path
   - subprocess log path

## Extra UI Actions
- `開啟影片位置`: open the selected input folder.
- `複製影片路徑`: copy the selected video path.
- `開啟結果摘要`: open the latest `run_summary.json`.
- `開啟 log`: open the latest subprocess log.
- `開啟輸出資料夾`: open the latest UI run folder.
- `執行環境診斷`: regenerate `reports/ui_runtime_diagnosis.txt`.

## Output Files
Each UI inference run writes files to:
- `demo_outputs/final29_showcase/ui_runs/<run_id>/request.json`
- `demo_outputs/final29_showcase/ui_runs/<run_id>/run_summary.json`
- `demo_outputs/final29_showcase/ui_runs/<run_id>/subprocess.log`
- `demo_outputs/final29_showcase/ui_runs/<run_id>/*_sequence_outputs.csv`
- `demo_outputs/final29_showcase/ui_runs/<run_id>/*_window_predictions.csv`
- `demo_outputs/final29_showcase/ui_runs/<run_id>/run_summary.json`

## Notes
- CLI pipeline remains unchanged (`scripts/infer_sentence_demo.py`, `scripts/run_demo_showcase.py`).
- UI uses a bridge layer (`stitch/app/services/inference_bridge.py`) that calls existing inference logic.
- Realtime page is unchanged; this integration targets `影片辨識` mode.
- The current video page intentionally locks desktop UI inference to `constrained_demo`; `unconstrained` still exists only at lower-level script/service surfaces.
