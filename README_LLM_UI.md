# LLM UI Post-Processing

## Start Ollama
```bash
ollama serve
```

## Pull Models
```bash
ollama pull qwen2.5:1.5b
ollama pull llama3.2:1b
```

## Start UI
```bash
python stitch/app/main.py
```

---

## Use LLM Re-ranking In UI
1. Open the `影片辨識` page.
2. Select a video or click one of the demo quick buttons.
3. Keep `啟用 LLM 重組（Ollama）` checked.
4. Click `開始辨識`.
5. Read:
   - original tokens (raw vision output)
   - LLM final text (natural sentence from Ollama)
   - fallback / LLM status
   - uncertain segment options (if any)

---

## Manual Token Correction Flow

When uncertain segments appear in the panel:

1. Click one of the candidate buttons for a segment.
2. The result card and LLM label update **immediately** to the corrected token
   sequence (e.g. `STUDENT STUDY BOOK`) — no waiting.
3. In the background the LLM layer re-runs with the corrected tokens.
4. Once it completes (typically 1–5 s with Ollama running), the display
   updates again to the regenerated natural sentence
   (e.g. `The student is studying from a book.`).
5. You can correct another segment while the LLM is re-running; the previous
   background job is cancelled and a new one starts. Corrections accumulate
   correctly across multiple clicks.

### What triggers an LLM re-run
- Any button click in the Uncertain Segments panel.
- The controller accumulates all corrections made during a single inference run
  so later corrections always see the full corrected token sequence.

### When Ollama is offline
- The immediate token-substitution display still works.
- The background worker still fires, but skips the HTTP call to avoid a 60 s
  timeout.
- A deterministic natural sentence is generated from `fallback_natural_text()`.
- All artifacts (`corrected_result.json`, `final_result.txt`) are still saved.
- The UI shows the natural sentence and a status message noting LLM was offline.

---

## Confidence Meanings
- `Raw Model` is the average per-window model confidence before the sentence
  rule is applied.
- `信心分數` is the final decision confidence used by the UI.
- Final decision confidence combines:
  - segment average top1 confidence
  - top1-top2 margin
  - segment consistency
  - constrained template match
  - repeated-token collapse stability
  - fallback penalty awareness

---

## Uncertain Segments
Vision-side uncertain segments are triggered by:
- low final decision confidence
- low top1-top2 margin
- constrained template ambiguity

The LLM may surface additional uncertain segments when it detects low
confidence even for correct-looking tokens.

---

## Saved Files

All artifacts go under:
```
demo_outputs/final29_showcase/ui_runs/<run_id>/llm/
```

| File | Written when |
|------|-------------|
| `raw_inference.json` | Every LLM call (initial + each correction) |
| `llm_request.json` | Ollama online |
| `llm_response.json` | Ollama online |
| `final_result.txt` | Every correction (updated in-place) |
| `corrected_result.json` | Every correction, includes `natural_text`, `llm_reconstruction_available` flag |

Each correction **overwrites** the previous `corrected_result.json` and
`final_result.txt` for that run; earlier vision-model artifacts are never
touched.

---

## Troubleshooting
- If Ollama is not running, the UI shows an LLM unavailable message instead of
  crashing. Manual corrections still work and deterministic natural text is
  generated.
- Run `python scripts/diagnose_runtime_env.py` for runtime checks.
- Open the latest `subprocess.log` from the UI when vision inference fails.
- If the uncertainty panel shows no segments, the model was confident for all
  tokens. Use the raw tokens label to verify the output.
