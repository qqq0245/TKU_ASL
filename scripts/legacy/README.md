# Legacy Scripts Guide

This folder contains historical utilities kept for traceability and older experiments.

## Current Rule

- Do not treat these as active `final29` runtime entrypoints.
- Do not delete them casually; some historical reports may still reference them.

## Subfolders

- `borderline9/`
  - older borderline-class experiments
- `core19/`
  - older core19 pipeline helpers
- `core21/`
  - older core21 pipeline helpers
- `core6/`
  - older core6 utilities
- `wlasl/`
  - older WLASL-related utilities
- `phase2/`
  - older phase2 supplementary collection helpers
- `core9/`
  - older core9 sequence/evaluation/stage3 helpers
- `stage3/`
  - older stage3 pair-convergence and postfreeze experiment helpers
- `self_recorded/`
  - older self-recorded failure-analysis helper
- `workspace/`
  - older workspace-catalog helper
- `literature/`
  - older literature/report-building helper

## Before Any Cleanup

Check whether the candidate file is referenced by:

1. `reports/legacy/`
2. root-level historical reports under `reports/`
3. older dataset/model comparison notes

If not, archive planning can happen later, but only with a separate verification pass.
