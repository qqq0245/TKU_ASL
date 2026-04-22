# Phase 7C Showcase Report

## Default showcase mode
- `fusion constrained_demo` on `dataset/processed/final29/demo_inputs_v2`

## Official outputs (3 sentences)
- STUDENT GO SCHOOL -> STUDENT GO SCHOOL
- STUDENT STUDY BOOK -> STUDENT STUDY BOOK
- MOTHER DRINK WATER -> MOTHER DRINK WATER

## Backup mode
- `rgb constrained_demo` (comparison only)
  - STUDENT GO SCHOOL -> STUDENT STUDY BOOK
  - STUDENT STUDY BOOK -> STUDENT STUDY BOOK
  - MOTHER DRINK WATER -> MOTHER DRINK WATER

## Locked parameters
- config: `configs/final29_demo_config.json`
- window_size=40, stride=6, smoothing_window=5
- confidence_threshold=0.2, min_token_run=1, blank_gap_frames=6
- low_margin_threshold=0.04, fallback_enabled=True, fallback_model=rgb

## Official files for presentation
- summary: `demo_outputs\final29_showcase\text\showcase_summary.txt`
- fusion sequence csv: `demo_outputs\final29_showcase\csv\showcase_sequence_fusion_20260408_110656.csv`
- rgb sequence csv: `demo_outputs\final29_showcase\csv\showcase_sequence_rgb_20260408_110656.csv`
- json result: `demo_outputs\final29_showcase\json\showcase_result.json`

## One-click rerun
- `python scripts/run_demo_showcase.py --model fusion --also-run-contrast`
- Windows launcher: `run_demo_showcase.bat`

## Delivery status
- Deliverable showcase ready: yes
