# GitHub Upload Strategy

- Last updated: 2026-04-23
- Remote target: `https://github.com/qqq0245/TKU_ASL.git`

## Current bundle status

- Portable bundle path: `C:/Users/qqq0245/Desktop/TKU_ASL_portable_bundle_20260422`
- Measured bundle size: about `1,037,656,530` bytes
- Bundle is already GitHub-ready in structure after adding:
  - `README.md`
  - `.gitignore`
  - `.github/workflows/repo-structure-check.yml`

## Practical guidance

1. The current bundle can be initialized as a normal Git repository and connected to the target remote.
2. Individual files must remain below GitHub's normal Git hard limit of 100 MiB.
3. The overall bundle is already large enough that future binary growth should move to Git LFS or Releases.
4. Before any GitHub upload, rerun `python scripts/verify_portable_bundle.py` from this bundle root and keep the refreshed stable evidence files:
   - `reports/portable_bundle_validation/portable_bundle_validation_latest.json`
   - `reports/portable_bundle_validation/portable_bundle_validation_latest.md`

## Current machine-validation anchor

- latest successful full-bundle validation is tracked through:
  - `reports/portable_bundle_validation/portable_bundle_validation_latest.json`
  - `reports/portable_bundle_validation/portable_bundle_validation_latest.md`
- tagged historical validation evidence remains in the same folder for traceability

## Recommended asset policy

- keep source code, configs, docs, manifests, and small verification artifacts in normal Git
- monitor binary growth in:
  - `checkpoints/`
  - `dataset/processed/`
  - `demo_outputs/`
- if the repo grows further, migrate checkpoints and large processed assets to Git LFS first
