# Portable Bundle Inventory

- Last updated: 2026-04-23
- Goal: define the cleaned handoff folder created outside the repo root for direct carry-away and GitHub upload

## Output Folder

- default generated location: parent of repo root, folder name `TKU_ASL_portable_bundle_YYYYMMDD`
- creation script: `scripts/create_portable_bundle.py`
- validation script: `scripts/verify_portable_bundle.py`

## Active Included Surface

- root docs and run guides:
  - `AGENTS.md`
  - `.gitignore`
  - `README.md`
  - `README_DEMO.md`
  - `README_UI_INFERENCE.md`
  - `README_LLM_UI.md`
  - `README_PORTABLE_BUNDLE.md`
  - `requirements_portable.txt`
  - `.github/workflows/repo-structure-check.yml`
- runtime/config/code:
  - `configs/`
  - `scripts/`
  - `llm/`
  - `stitch/`
- required runtime/model/data:
  - `checkpoints/final29/`
  - `dataset/manifests/final29_manifest.csv`
  - `dataset/manifests/phase2/final29_manifest_phase2_latest.csv`
  - `dataset/processed/final29/`
  - `demo_outputs/final29_showcase/`
- evidence/docs:
  - `docs/project_execution_master.md`
  - `docs/project_verification_matrix.md`
  - `docs/project_inventory.md`
  - `docs/project_runtime_surface.md`
  - `docs/project_isolated_surface.md`
  - `docs/report_inventory.md`
  - `docs/system_reference_from_pdf.md`
  - `docs/github_upload_strategy.md`
  - `reports/phase4/`
  - `reports/phase5/`
  - `reports/phase6/`
  - `reports/phase7/`
  - `reports/ui_interactive_validation/`
  - `reports/ui_snapshots/`
  - `reports/hard_negative_pairs/`
  - `reports/self_recorded_eval/`

## Historical Included Surface

- `legacy/src/`
- `legacy/scripts/`
- `legacy/root_scripts/`

## Validation Standard

The portable bundle is considered ready only after validation is run from the generated bundle and confirms:

1. active Python files compile
2. `scripts/stitch_smoke_test.py` passes
3. checkpoint-based eval smoke scripts run
4. `scripts/run_demo_showcase.py` runs successfully
5. `scripts/capture_ui_interactive_validation.py` runs successfully

## Generated Validation Evidence

- validation output directory: `reports/portable_bundle_validation/`
- tagged run evidence:
  - `portable_bundle_validation_<tag>.json`
  - `portable_bundle_validation_<tag>.md`
- stable handoff pointers:
  - `portable_bundle_validation_latest.json`
  - `portable_bundle_validation_latest.md`

The stable `latest` files are rewritten on every successful `scripts/verify_portable_bundle.py` run so a reviewer does not need to guess which tagged report is current.
