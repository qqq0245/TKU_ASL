# Machine-Validated Interactive Acceptance Checklist

- Last updated: 2026-04-20
- Scope: strongest desktop-executable evidence available without claiming human-observed local-display acceptance

## Acceptance Policy

- `machine-validated`
  - near-interactive desktop execution, screenshots, runtime artifacts, and smoke checks all pass
- `human-acceptance-pending`
  - no human-observed local-display sign-off is claimed yet

## Covered Cases

### 1. Route default alignment

- Status: `machine-validated`
- Evidence:
  - `reports/ui_interactive_validation/route_default_01_selected.png`
  - `reports/ui_interactive_validation/route_default_02_result.png`
  - `reports/ui_interactive_validation/interactive_validation_summary.json`
  - `demo_outputs/final29_showcase/ui_runs/20260420_164100_387741/run_summary.json`
- Verified points:
  - quick-demo selection for `MOTHER DRINK WATER` requests `rgb`
  - runtime completes with `model_used=rgb`
  - `decode_mode=constrained_demo`
  - no unintended fallback is recorded

### 2. Slow correction rerun

- Status: `machine-validated`
- Evidence:
  - `reports/ui_interactive_validation/correction_slow_01_result.png`
  - `reports/ui_interactive_validation/correction_slow_02_in_progress.png`
  - `reports/ui_interactive_validation/correction_slow_03_completed.png`
  - `demo_outputs/final29_showcase/ui_runs/20260420_164113_323257/llm/corrected_result.json`
- Verified points:
  - corrected text remains visible while rerun is in progress
  - success artifact writes `status=llm_rerun_complete`
  - corrected tokens remain aligned with the selected replacement token

### 3. Timeout / failure correction UX

- Status: `machine-validated`
- Evidence:
  - `reports/ui_interactive_validation/correction_timeout_01_result.png`
  - `reports/ui_interactive_validation/correction_timeout_02_in_progress.png`
  - `reports/ui_interactive_validation/correction_timeout_03_error.png`
  - `demo_outputs/final29_showcase/ui_runs/20260420_164158_191139/llm/corrected_result.json`
- Verified points:
  - UI shows a failure state instead of freezing
  - current corrected text is preserved
  - failure artifact writes `status=llm_rerun_failed`
  - timeout message is preserved in `llm_error_message`

### 4. Rapid re-click stale-state protection

- Status: `machine-validated`
- Evidence:
  - `reports/ui_interactive_validation/interactive_validation_summary.json`
  - `demo_outputs/final29_showcase/ui_runs/20260420_164242_335934/llm/corrected_result.json`
- Verified points:
  - stale worker output no longer leaves older token choices behind
  - latest accepted token choice wins at the artifact layer

## Remaining Human Acceptance

- Status: `human-acceptance-pending`
- What is still not claimed:
  - a human-observed local-display walkthrough
  - a local-display fullscreen visual sign-off

## Supporting Regression Check

- `QT_QPA_PLATFORM=offscreen python scripts/stitch_smoke_test.py`
- Latest result after the interactive-validation fixes: `73/73` pass
