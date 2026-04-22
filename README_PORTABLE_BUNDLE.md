# ASL Portable Bundle Guide

This repo now supports creating a cleaned handoff bundle outside the current workspace for GitHub upload or direct delivery.

## What the portable bundle keeps

- Active runtime/config surface for the current final29 ASL system
- Final29 checkpoints
- Final29 processed data needed by the current demo and evaluation path
- UI, showcase, and evaluation evidence folders used by the verified mainline
- Historical code moved into `legacy/` inside the bundle so it is preserved without polluting the runnable root

## What the bundle intentionally excludes

- local virtual environments
- cache folders and `__pycache__`
- large frozen archives unrelated to the active final29 runtime
- temporary logs and ad-hoc workspace clutter

## Create the bundle

```bash
python scripts/create_portable_bundle.py --force
```

Default output:

```text
../TKU_ASL_portable_bundle_YYYYMMDD
```

You can also choose your own destination:

```bash
python scripts/create_portable_bundle.py --output C:\path\to\TKU_ASL_portable_bundle --force
```

## Verify the bundle

Run these commands inside the generated bundle root:

```bash
python scripts/verify_portable_bundle.py
python scripts/run_demo_showcase.py --tag portable_manual_check
python stitch/app/main.py
```

## Suggested GitHub upload scope

- upload the generated portable bundle folder, not the original messy workspace
- keep `bundle_manifest.json` in the upload so receivers can see what was preserved
- keep `legacy/` in the upload if you want historical code traceability
