# Project Execution Master

- Last updated: 2026-04-23
- Owner: Codex principal coding agent
- Scope: ASL final29 sentence demo, UI, LLM correction flow, formal showcase route, project verification and cleanup
- Current overall status: `in-progress`

## Project Overview

This file replaces informal "done" claims with a verification-first status table. The current verified baseline is:

- Dataset manifests, processed metadata, checkpoints, and major report artifacts exist.
- UI desktop app launches in offscreen smoke mode and passes baseline smoke checks.
- Manual correction rerun state, timeout handling, and stale-artifact protection have machine-generated interactive evidence.
- Formal route wiring, showcase execution, eval smokes, and portable-bundle validation all have current machine evidence inside this bundle.

## Reprioritized Task Order

| task_id | title | priority | status | evidence | next_action |
| --- | --- | --- | --- | --- | --- |
| P1-A | Trustworthy task inventory and verification matrix | P0 | `complete-but-needs-regression-check` | This file, verification matrix, portable bundle inventory/docs sync, and `reports/portable_bundle_validation/portable_bundle_validation_latest.*` | Keep bundle-local docs and stable validation pointers current after any future runtime or packaging change |
| P1-B | UI display of final sentence, alternates, and template explanations | P0 | `complete-but-needs-regression-check` | UI now shows real candidate/template metadata, main-result source metadata, and screenshot artifacts across multiple sizes | Keep a later live interactive record, but the core rendering path now has repeatable evidence |
| P1-C | Wider candidate/correction area and layout hardening | P0 | `complete-but-needs-regression-check` | Video page now opens wider by default, the correction panel has a larger height budget, and viewport geometry smoke checks cover three sizes | Keep a later manual fullscreen capture as extra evidence, but the core layout regression check now exists |
| P1-D | Manual correction -> LLM re-run stability | P0 | `complete-with-human-acceptance-pending` | Correction-state bug fixed; near-interactive validation now covers slow rerun, timeout failure, and rapid re-click stale-state protection; artifact statuses are explicit; machine acceptance checklist now exists | Keep only a later human-observed local-display check if stricter sign-off is required |
| P1-E | Formal demo route wiring and acceptance | P0 | `complete-with-human-acceptance-pending` | Route-aware showcase run `route_recheck_20260420` passed all three fixed sentences; near-interactive GUI validation now proves quick-demo route default alignment on the checked route; machine acceptance checklist now exists | Keep only a later local-display acceptance record if stricter sign-off is required |
| P2-A | Decoder / constrained_demo tuning | P1 | `complete-but-needs-regression-check` | Route-aware tuning sweep selected `conf024_margin005`; config promoted and acceptance rerun passed | Keep watching self-recorded regressions while moving to demo8 validation |
| P2-B | demo8 specialized evaluation / decision | P1 | `complete-but-needs-regression-check` | Fresh 2026-04-20 A/B still recommends `final29_fusion` as default | Keep demo8 as non-default comparison path unless a narrower backup role is proven |
| P2-C | Hard negative strengthening | P1 | `complete-but-needs-regression-check` | Fresh targeted pair audit saved under `reports/hard_negative_pairs/` | Treat the named-pair audit as closure evidence and only reopen if new model/data changes land |
| P2-D | Calibration wiring confirmation | P1 | `complete-but-needs-regression-check` | 2026-04-20 runtime audit confirms UI uses `final_decision_confidence` and keeps raw as diagnostic | Treat future learned-calibration work as enhancement, not missing wiring |
| P3-A | Codebase cleanup without breaking entrypoints | P2 | `complete-but-needs-regression-check` | active runtime surface is now documented in `docs/project_runtime_surface.md`, first zero-reference isolation batch moved historical root scripts into `scripts/legacy/*`, and both smoke + showcase acceptance reran cleanly afterward | Keep future cleanup bounded to similarly verified active/legacy separation; avoid broad moves without compatibility shims |
| P3-B | Artifact/file organization | P2 | `complete-but-needs-regression-check` | report inventory + artifact index + cleanup queue + five executed `reports/` archive batches + `ui_runs` alias manifest/strategy now label active, pinned-reference, and historical roots without breaking frozen snapshot paths; only two cited diagnosis artifacts remain at the report root | Keep only citation-checked incremental cleanup if additional low-value root files appear later |
| P3-C | Report material package v1 | P2 | `complete-but-needs-regression-check` | report pack now includes maintenance workflow, evidence appendix, open-work snapshot, machine-acceptance policy, frozen-snapshot archive policy, and updated cleanup/archive status | Stop at strong v1 unless final copyediting/submission polish becomes the explicit target |

## 2026-04-20 Progress Log

### Round 1: repo inventory and baseline verification

- Did:
  - Scanned `docs/`, `configs/`, `scripts/`, `llm/`, `stitch/app/`, `reports/`, `demo_outputs/`, `checkpoints/`, `dataset/`.
  - Verified this workspace is not a git repo, so verification must rely on artifacts/logs/runtime checks instead of commit history.
  - Confirmed missing required docs: `docs/project_execution_master.md`, `docs/project_verification_matrix.md`, `docs/project_inventory.md`, `docs/report_inventory.md`.
- Files touched:
  - none in this sub-round
- Verification run:
  - repo inventory via PowerShell recursion
- Result:
  - Baseline structure present; documentation control files were missing.
- New risks:
  - Some "done" status is based on old reports only, not current wiring.

### Round 2: UI/LLM correction and candidate display hardening

- Did:
  - Patched UI candidate list to support richer candidate/template metadata.
  - Patched `VideoPage` correction flow so manual corrections are derived from `raw_tokens` and uncertain-segment overrides instead of natural-language sentence text.
  - Patched correction artifact writing so `corrected_result.json` stays token-aligned and explicitly marks `pending_llm_rerun` before the background LLM worker finishes.
  - Added constrained-template candidate scoring in the sentence inference bridge so UI can show actual alternate sentence templates with scores.
  - Added smoke tests covering correction-state stability and candidate metadata rendering.
- Files touched:
  - `stitch/app/models/app_state.py`
  - `stitch/app/ui/widgets/candidate_list.py`
  - `stitch/app/ui/pages/video_page.py`
  - `stitch/app/services/inference_bridge.py`
  - `stitch/app/services/inference_service.py`
  - `scripts/stitch_smoke_test.py`
- Verification run:
  - `python -m py_compile ...` on patched files
  - `QT_QPA_PLATFORM=offscreen python scripts/stitch_smoke_test.py`
  - bridge template-candidate probe against existing showcase window CSV
- Result:
  - 39/39 smoke checks passed.
  - Existing artifact inconsistency reproduced from old run and corrected in current code path.
  - Constrained-template alternate sentences now have real scores available to the UI layer.
- New risks:
  - Real interactive UI run with actual inference output is still required.
  - Formal showcase route acceptance is still pending even though runner wiring is improved.

### Round 3: formal showcase route runner wiring

- Did:
  - Patched `scripts/run_demo_showcase.py` to read `configs/final29_demo_route_config.json` by default when running the fixed demo input folder.
  - Added per-sentence route resolution so the runner now maps:
    - `STUDENT GO SCHOOL` -> fusion primary / rgb fallback
    - `STUDENT STUDY BOOK` -> fusion primary / rgb fallback
    - `MOTHER DRINK WATER` -> rgb primary / fusion fallback
  - Preserved manual `--model` override for non-route runs.
- Files touched:
  - `scripts/run_demo_showcase.py`
- Verification run:
  - `python -m py_compile scripts/run_demo_showcase.py`
  - route-job resolution probe against `dataset/processed/final29/demo_inputs_v2/`
- Result:
  - The showcase runner now resolves the route config instead of ignoring it.
  - Formal acceptance inference has not been rerun yet.
- New risks:
  - UI path still relies on manual model selection and has not yet been unified with route defaults.
  - Route-mode contrast is intentionally skipped to avoid mixing sentence-specific primaries with a global override.

### Round 4: formal showcase route acceptance

- Did:
  - Ran the real route-aware showcase runner on the locked `demo_inputs_v2` set.
- Files touched:
  - none
- Verification run:
  - `python scripts/run_demo_showcase.py --tag route_recheck_20260420`
- Result:
  - Acceptance passed on the three fixed demo clips:
    - `STUDENT GO SCHOOL` [fusion] -> `STUDENT GO SCHOOL`
    - `STUDENT STUDY BOOK` [fusion] -> `STUDENT STUDY BOOK`
    - `MOTHER DRINK WATER` [rgb] -> `MOTHER DRINK WATER`
  - New artifacts:
    - `demo_outputs/final29_showcase/text/showcase_summary.txt`
    - `demo_outputs/final29_showcase/json/showcase_result.json`
    - route-specific CSV/JSON outputs tagged `route_recheck_20260420`
- New risks:
  - This acceptance covers the locked showcase assets and route config consumption.
  - UI default-route alignment and backup-video failover behavior still need explicit validation.

### Round 5: UI-adjacent real inference verification

- Did:
  - Ran `InferenceService.predict_sentence_demo_video()` on the fixed `sentence2_STUDENT_STUDY_BOOK_v2_pause.mp4` clip with `fusion + constrained_demo`.
- Files touched:
  - none
- Verification run:
  - service-layer real inference probe through `InferenceService`
- Result:
  - Final result: `STUDENT STUDY BOOK`
  - Candidate templates returned from the real pipeline:
    - `STUDENT STUDY BOOK` 31.43
    - `STUDENT GO SCHOOL` 14.73
    - `MOTHER DRINK WATER` 0.0
  - `uncertain_segments` count = 3
- New risks:
  - This confirms service and bridge output, but not yet full visual rendering in an interactive GUI session.

### Round 6: correction regression and UI route alignment

- Did:
  - Simulated Ollama unavailable behavior by forcing the postprocessor client to an unreachable localhost port.
  - Re-ran manual corrections multiple times on a real inference result and checked artifact overwrite behavior.
  - Verified separate inference runs write to separate `run_dir` locations.
  - Aligned quick-demo UI defaults with the formal route policy so `MOTHER DRINK WATER` now auto-selects `rgb`.
- Files touched:
  - `stitch/app/ui/pages/video_page.py`
  - `scripts/stitch_smoke_test.py`
- Verification run:
  - service-level regression probe covering offline Ollama + repeated corrections + separate run dirs
  - `QT_QPA_PLATFORM=offscreen python scripts/stitch_smoke_test.py`
  - `python -m py_compile stitch/app/ui/pages/video_page.py scripts/stitch_smoke_test.py`
- Result:
  - Offline Ollama path did not crash and returned deterministic natural-language fallback text.
  - Repeated corrections updated `corrected_result.json` and `final_result.txt` consistently.
  - Separate runs wrote to distinct `ui_runs/<run_id>/llm/` directories.
  - Quick demo route alignment now matches formal showcase policy.
- New risks:
  - Full interactive GUI click-through is still pending.
  - Backup-video failover behavior is still not explicitly revalidated.

### Round 7: decoder / constrained_demo tuning

- Did:
  - Added a route-aware sentence decoder sweep script.
  - Tested 4 constrained-demo parameter configs across 6 videos:
    - 3 fixed demo v2 clips
    - 3 formal selected self-recorded clips
  - Promoted the winning config into `configs/final29_demo_config.json`.
  - Re-ran route-aware showcase acceptance with the promoted config.
  - Ran explicit backup-video checks on the 3 route backups.
- Files touched:
  - `scripts/tune_sentence_decoder.py`
  - `configs/final29_demo_config.json`
- Verification run:
  - `python scripts/tune_sentence_decoder.py`
  - `python scripts/run_demo_showcase.py --tag tuned_route_recheck_20260420`
  - backup-video acceptance probe using current config
- Result:
  - Best config: `conf024_margin005`
  - Promoted changes:
    - `confidence_threshold`: `0.20 -> 0.24`
    - `blank_gap_frames`: `6 -> 8`
    - `low_margin_threshold`: `0.04 -> 0.05`
  - Quantified gains versus old baseline on 6 route-aware eval videos:
    - fixed demo exact unchanged at `1.000`
    - formal selected exact unchanged at `1.000`
    - fixed demo final decision confidence `0.777 -> 0.780`
    - formal selected final decision confidence `0.783 -> 0.785`
    - fixed demo uncertain segments `3.000 -> 2.333`
  - Fresh showcase acceptance still passed all 3 locked showcase clips.
  - Fresh backup checks also passed:
    - `STUDENT GO SCHOOL_2.mp4` -> `STUDENT GO SCHOOL`
    - `STUDENT STUDY BOOK_2.mp4` -> `STUDENT STUDY BOOK`
    - `MOTHER_DRINK_WATER_5.mp4` -> `MOTHER DRINK WATER`
- New risks:
  - Tuning evidence is strong for route-aware demo clips, but not yet for all self-recorded inventory.
  - This is still inference-layer tuning; it does not resolve model-side confusion classes outside the showcase route.

### Round 8: demo8 revalidation on current decoder baseline

- Did:
  - Updated `scripts/evaluate_demo_mode_ab.py` so it reads the current `configs/final29_demo_config.json` instead of stale hardcoded decoder parameters.
  - Re-ran final29 vs demo8 A/B under the promoted decoder baseline.
- Files touched:
  - `scripts/evaluate_demo_mode_ab.py`
- Verification run:
  - `python scripts/evaluate_demo_mode_ab.py`
- Result:
  - `final29_fusion` remains the recommended default.
  - Current evidence:
    - fixed demo: final29 `exact=1.000`, demo8 `exact=1.000`
    - formal selected self-recorded: final29 `exact=1.000`, demo8 `exact=0.667`
    - self sentence: final29 `exact=1.000`, demo8 `exact=1.000`
  - demo8 still shows higher average confidence on some subsets, but it remains less stable on the formal self-recorded route and produces more uncertain segments.
  - Observed failure example:
    - `MOTHER_DRINK_WATER_4.mp4`: demo8 predicted `STUDENT GO SCHOOL`
- New risks:
  - demo8 may still be useful for narrow research comparison, but not as the default showcase path.

### Round 9: calibration runtime audit

- Did:
  - Audited the active inference, bridge, service, and UI code paths for confidence handling.
  - Cross-checked a fresh runtime artifact and service probe against the intended calibration split.
- Files touched:
  - `reports/calibration_runtime_audit_20260420.md`
- Verification run:
  - focused code-path audit across `infer_sentence_demo.py`, `inference_bridge.py`, `inference_service.py`, `result_card.py`
  - runtime artifact check on `demo_outputs/final29_showcase/ui_runs/20260420_124750_646305/run_summary.json`
  - service probe reading raw vs final confidence
- Result:
  - Current runtime wiring is correct:
    - UI main score uses `final_decision_confidence`
    - UI raw score uses `raw_model_confidence`
  - No missing wiring bug remains in the current final29 sentence-demo path.
  - The current path uses heuristic sentence-level calibration, not a separate learned calibration artifact.
- New risks:
  - If stronger probabilistic calibration is desired later, it should be a new enhancement task rather than a wiring fix.

### Round 10: hard-negative pair audit on the current mainline

- Did:
  - Added a reusable targeted evaluation script for the named hard-negative pairs.
  - Ran current-mainline pairwise evaluation on `fusion` and `rgb` across `test` + `val`.
  - Compared whether the requested pairs are true pairwise confusions or symptoms of broader class drift.
- Files touched:
  - `scripts/evaluate_hard_negative_pairs.py`
- Verification run:
  - `python -m py_compile scripts/evaluate_hard_negative_pairs.py`
  - `python scripts/evaluate_hard_negative_pairs.py`
- Result:
  - New evidence written to:
    - `reports/hard_negative_pairs/hard_negative_pair_report.md`
    - `reports/hard_negative_pairs/hard_negative_pair_summary.csv`
    - `reports/hard_negative_pairs/hard_negative_pair_detail.csv`
    - `reports/hard_negative_pairs/hard_negative_pair_status.json`
  - Current `fusion` test-split findings:
    - `STUDY vs SCHOOL`: real pairwise confusion remains (`STUDY exact=0.500`, `SCHOOL exact=0.273`, both directions observed once)
    - `BOOK vs STUDY`: real pairwise confusion remains (`BOOK exact=0.000`, `STUDY exact=0.500`, both directions observed once)
    - `DRINK vs WATER`: poor accuracy remains, but not as pairwise confusion; predictions drift to `FATHER/MOTHER/FAMILY/GO/EAT/GIVE`
    - `STUDENT vs FAMILY`: poor `STUDENT` accuracy remains, but not as pairwise confusion; predictions drift mainly to `LEARN/STUDY`
  - Closure judgment:
    - The named hard-negative scope is now verified.
    - A safe pair-only rescue is not justified for `DRINK/WATER` or `STUDENT/FAMILY` because the current errors are broader model-side drift, not mutual confusion.
    - `STUDY/SCHOOL` and `BOOK/STUDY` remain open model-quality weaknesses, but not ones that can be honestly claimed fixed through a decoder-only tweak on the current checkpoint set.
- New risks:
  - The requested hard-negative pairs do not fully match the current dominant failure modes.
  - Future repair work should prioritize data/model changes or a broader post-hoc relabel strategy only after explicit regression testing.

### Round 11: code/artifact inventory hardening before cleanup

- Did:
  - Refreshed the repo inventory to reflect the actual active `final29` runtime surface instead of older `core9` descriptions.
  - Rewrote `scripts/README.md` to separate active runtime, active eval, active data pipeline, and historical surfaces.
  - Expanded `docs/report_inventory.md` to label `latest`, `archive/research retained`, and `historical/legacy` report and artifact roots.
- Files touched:
  - `docs/project_inventory.md`
  - `scripts/README.md`
  - `docs/report_inventory.md`
- Verification run:
  - structural inventory review across `scripts/`, `llm/`, `stitch/app/`, `reports/`, `demo_outputs/`, and `checkpoints/`
- Result:
  - The repo now has a safer cleanup map before any move/delete work.
  - `scripts/README.md` no longer points at obsolete `core9`-only entrypoints.
  - `docs/project_inventory.md` now lists active entrypoints, active support modules, and non-source clutter such as `__pycache__/`.
  - `docs/report_inventory.md` now distinguishes active showcase/mainline evidence from retained historical reports.
- New risks:
  - This round intentionally avoided moving or deleting files, so clutter still exists on disk even though the indexing is now clearer.

### Round 12: report material package v1 draft creation

- Did:
  - Created the first-pass architecture, data/training, UI/LLM, outline, and draft report files requested by the execution brief.
  - Grounded those drafts in verified runtime/config/report evidence instead of older informal claims.
- Files touched:
  - `docs/report_system_architecture.md`
  - `docs/report_data_training_summary.md`
  - `docs/report_ui_llm_summary.md`
  - `docs/report_outline.md`
  - `docs/report_draft_v1.md`
  - `docs/report_inventory.md`
- Verification run:
  - document readback on the newly created draft files
- Result:
  - A docs-first report pack now exists and is usable by downstream writing/reporting agents.
  - `docs/report_inventory.md` now reflects that the required first-pass report files are present.
- New risks:
  - These are draft-quality deliverables; they are evidence-based, but still need editorial tightening if they become the final submission artifact.

### Round 13: headless viewport validation for candidate/correction layout

- Did:
  - Extended `scripts/stitch_smoke_test.py` with geometry checks for the video page candidate and uncertainty panes.
  - Tested three viewport sizes with low / medium / high candidate counts.
- Files touched:
  - `scripts/stitch_smoke_test.py`
- Verification run:
  - `python -m py_compile scripts/stitch_smoke_test.py`
  - `QT_QPA_PLATFORM=offscreen python scripts/stitch_smoke_test.py`
- Result:
  - Smoke status improved to `55/55` passing.
  - New viewport checks cover:
    - `1280x720`
    - `1600x900`
    - `1920x1080`
  - Candidate and uncertainty panes kept usable widths across all tested sizes.
  - Candidate panel height remained bounded under high candidate count, giving a repeatable regression check for the layout hardening work.
- New risks:
  - This is strong headless evidence, but it is still not equivalent to a fully captured manual fullscreen visual run.

### Round 14: main-result source labeling and screenshot artifacts

- Did:
  - Added source metadata to the main result card so the UI now explicitly shows model/mode/fallback in the primary result region.
  - Added smoke coverage for the new source label.
  - Generated offscreen screenshot artifacts for normal, maximized, and fullscreen-sized video-page layouts.
- Files touched:
  - `stitch/app/ui/widgets/result_card.py`
  - `scripts/stitch_smoke_test.py`
  - `scripts/capture_ui_layout_snapshots.py`
- Verification run:
  - `python -m py_compile stitch/app/ui/widgets/result_card.py scripts/stitch_smoke_test.py scripts/capture_ui_layout_snapshots.py`
  - `QT_QPA_PLATFORM=offscreen python scripts/stitch_smoke_test.py`
  - `QT_QPA_PLATFORM=offscreen python scripts/capture_ui_layout_snapshots.py`
- Result:
  - Smoke status improved to `57/57` passing.
  - Result card now displays examples such as:
    - `來源：fusion / constrained_demo`
    - `來源：rgb / constrained_demo / fallback`
  - New screenshot artifacts:
    - `reports/ui_snapshots/normal_1280x720.png`
    - `reports/ui_snapshots/maximized_1600x900.png`
    - `reports/ui_snapshots/fullscreen_1920x1080.png`
- New risks:
  - The screenshots are offscreen-rendered captures, so they are strong structural evidence but not a substitute for a user-observed live run.

### Round 15: self-recorded formal route recheck

- Did:
  - Revalidated the locked self-recorded selected clips and backup clips using the active UI/service inference path and the current sentence-level route policy.
  - Captured the result in a dedicated route-recheck report instead of relying only on older acceptance summaries.
- Files touched:
  - `reports/self_recorded_eval/self_recorded_route_recheck_20260420.md`
  - `docs/report_inventory.md`
- Verification run:
  - service-level route-aware inference on:
    - `STUDENT GO SCHOOL_1.mp4`
    - `STUDENT GO SCHOOL_2.mp4`
    - `STUDENT STUDY BOOK_1.mp4`
    - `STUDENT STUDY BOOK_2.mp4`
    - `MOTHER_DRINK_WATER_4.mp4`
    - `MOTHER_DRINK_WATER_5.mp4`
- Result:
  - selected clips success: `3 / 3`
  - backup clips success: `3 / 3`
  - sentence groups ready for the formal self-recorded route: `3 / 3`
  - This fresh evidence supports the current locked selection and backup set.
- New risks:
  - The fresh route recheck depends on the current sentence-level route policy. If the route policy changes, this conclusion must be revalidated.

### Round 16: dataset-line verification for final29 / FOOD removal

- Did:
  - Rechecked the active final29 manifests and the final30 compatibility config against the transition report.
  - Verified that the current audited manifests are 29-class outputs and that `FOOD` is absent from both active final29 manifest surfaces.
- Files touched:
  - `docs/project_verification_matrix.md`
- Verification run:
  - manifest label scan on:
    - `dataset/manifests/final29_manifest.csv`
    - `dataset/manifests/phase2/final29_manifest_phase2_latest.csv`
  - config/doc readback on:
    - `configs/final30_data_config.json`
    - `docs/dataset_status.md`
    - `reports/final29_transition_report.md`
- Result:
  - Both audited final29 manifests contain `29` labels.
  - `FOOD` is absent from both active final29 manifests.
  - `configs/final30_data_config.json` explicitly maps to final29 output with `FOOD` in `dropped_glosses`.
- New risks:
  - This verifies the manifest/config line, not a full manifest rebuild rerun.

### Round 17: closeout pass on remaining unverified matrix items

- Did:
  - Reviewed the remaining `claimed-complete-but-unverified` matrix entries against current theme code and current UI screenshot artifacts.
  - Downgraded the last purely claim-based UI visual item into an evidence-backed but still cautious state.
- Files touched:
  - `docs/project_verification_matrix.md`
- Verification run:
  - stylesheet inspection on `stitch/app/resources/qss/theme.qss`
  - screenshot review on `reports/ui_snapshots/*.png`
- Result:
  - The last remaining claim-only item (`黑底問題修正`) now has current evidence and is tracked as `complete-but-needs-regression-check` instead of claim-only.
  - The verification matrix no longer contains any `claimed-complete-but-unverified` items.
- New risks:
  - Offscreen screenshots still show tofu glyphs for Chinese text, so visual sign-off remains slightly weaker than a true interactive desktop run with system fonts fully available.

### Round 18: route-aware fallback observability and failure-path hardening

- Did:
  - Patched the bridge/service/UI result contract so runtime artifacts now distinguish `fallback_used`, `fallback_attempted`, and `fallback_reason`.
  - Hardened the bridge failure path to avoid undefined-variable crashes if the primary subprocess fails before fallback is used.
  - Updated the result card and runtime status label so the UI now shows when fallback was attempted but the primary result was kept.
  - Added smoke coverage for attempted-but-not-selected fallback rendering.
  - Re-ran a real route-aware bridge probe on `STUDENT STUDY BOOK_2.mp4`.
- Files touched:
  - `stitch/app/models/app_state.py`
  - `stitch/app/services/inference_bridge.py`
  - `stitch/app/services/inference_service.py`
  - `stitch/app/ui/pages/video_page.py`
  - `stitch/app/ui/widgets/result_card.py`
  - `scripts/stitch_smoke_test.py`
- Verification run:
  - `python -m py_compile stitch/app/models/app_state.py stitch/app/services/inference_bridge.py stitch/app/services/inference_service.py stitch/app/ui/pages/video_page.py stitch/app/ui/widgets/result_card.py scripts/stitch_smoke_test.py`
  - `QT_QPA_PLATFORM=offscreen python scripts/stitch_smoke_test.py`
  - real bridge probe on `連續/STUDENT STUDY BOOK_2.mp4` with `fusion + constrained_demo + fallback_enabled`
- Result:
  - Smoke status improved to `65/65` passing.
  - Fresh runtime artifact now shows:
    - `fallback_attempted=true`
    - `fallback_used=false`
    - `fallback_reason=primary_uncertain_segments`
    - chosen result remained `fusion -> STUDENT STUDY BOOK`
  - Fresh evidence path:
    - `demo_outputs/final29_showcase/ui_runs/20260420_144136_629996/run_summary.json`
  - This confirms the UI/service path is not merely generating fallback side artifacts; it now records the comparison outcome explicitly.
- New risks:
  - A forced degraded-case acceptance run is still desirable to prove that the UI/service path will also surface `fallback_used=true` under a real low-confidence or failed-primary condition.
  - Full live GUI click-through evidence is still missing even though headless smoke and runtime artifacts are now stronger.

### Round 19: real adopted-fallback acceptance on the route-aware service path

- Did:
  - Fixed a route/fallback bug where the bridge could accidentally choose the same model for both primary and fallback when the caller started from the route policy's backup side.
  - Added smoke coverage for route-aware fallback-model resolution.
  - Ran a real degraded-case route probe on `STUDENT STUDY BOOK_2.mp4` by starting from `rgb` and letting the bridge escalate to the route-preferred `fusion` model.
- Files touched:
  - `stitch/app/services/inference_bridge.py`
  - `scripts/stitch_smoke_test.py`
- Verification run:
  - `python -m py_compile stitch/app/services/inference_bridge.py scripts/stitch_smoke_test.py`
  - `QT_QPA_PLATFORM=offscreen python scripts/stitch_smoke_test.py`
  - real bridge probe on `連續/STUDENT STUDY BOOK_2.mp4` with `rgb + constrained_demo + fallback_enabled`
- Result:
  - Smoke status improved to `67/67` passing.
  - Fresh runtime artifact now shows a real adopted fallback:
    - primary `rgb` confidence `0.393`
    - fallback `fusion` confidence `0.764`
    - final chosen result `fusion -> STUDENT STUDY BOOK`
    - `fallback_attempted=true`
    - `fallback_used=true`
    - `fallback_reason=primary_low_confidence`
  - Fresh evidence path:
    - `demo_outputs/final29_showcase/ui_runs/20260420_145554_831714/run_summary.json`
- New risks:
  - This is a route-aware degraded-case acceptance through the service path, but a true interactive GUI click-through record is still missing.
  - The degraded case starts from an intentionally weaker model choice; the normal route defaults still behave correctly, but GUI evidence would make that easier to demonstrate end-to-end.

### Round 20: richer UI snapshot artifacts from real runtime outputs

- Did:
  - Upgraded `scripts/capture_ui_layout_snapshots.py` so it can render the video page from real `run_summary.json` artifacts instead of only synthetic placeholder content.
  - Generated fresh screenshots for:
    - attempted-but-not-selected fallback
    - adopted fallback
- Files touched:
  - `scripts/capture_ui_layout_snapshots.py`
- Verification run:
  - `python -m py_compile scripts/capture_ui_layout_snapshots.py`
  - `QT_QPA_PLATFORM=offscreen python scripts/capture_ui_layout_snapshots.py`
- Result:
  - New UI evidence artifacts:
    - `reports/ui_snapshots/real_attempted_fallback_1600x900.png`
    - `reports/ui_snapshots/real_adopted_fallback_1600x900.png`
  - These screenshots now show the actual result-card/runtime-state surfaces with current candidate, uncertainty, and fallback metadata, not just synthetic layout placeholders.
- New risks:
  - These are still offscreen captures, so they strengthen the permanent record but do not fully replace a true interactive desktop click-through.

### Round 21: artifact/index cleanup scaffolding for P3-B

- Did:
  - Added a repo-level artifact index that classifies current `latest`, `pinned-reference`, `reference`, and `historical` roots without moving files.
  - Added local README guides in the active artifact-heavy folders so future cleanup work has an in-place map instead of relying only on docs.
  - Pinned the two route-fallback runtime artifacts as named references for future reporting and debugging.
- Files touched:
  - `docs/project_artifact_index.md`
  - `demo_outputs/final29_showcase/README.md`
  - `checkpoints/README.md`
  - `dataset/manifests/README.md`
- Verification run:
  - path existence check on all newly indexed pinned references and README files
- Result:
  - The repo now has a concrete path-by-path cleanup/index plan instead of only a high-level inventory.
  - Active artifact roots and "do not casually move/delete" paths are now documented close to the files they describe.
- New risks:
  - This is indexing/scaffolding, not physical archiving yet; any future file move still needs a dedicated regression pass.

### Round 22: non-destructive entrypoint cleanup scaffolding for P3-A

- Did:
  - Added `scripts/legacy/README.md` to mark the legacy script tree as historical/non-primary.
  - Added `stitch/app/README.md` to pin the active desktop runtime entrypoints and cleanup guardrails in-place.
- Files touched:
  - `scripts/legacy/README.md`
  - `stitch/app/README.md`
- Verification run:
  - path existence/readback check on both new README files
- Result:
  - The repo now distinguishes active runtime surfaces from legacy script surfaces more clearly at the folder level.
  - Future cleanup can reference local guidance instead of relying only on central inventory docs.
- New risks:
  - This still does not remove duplicate/historical code; it only reduces the risk of touching the wrong surface before a future cleanup pass.

### Round 23: verification-first cleanup queue for P3-A / P3-B

- Did:
  - Added `docs/project_cleanup_candidates.md` to classify:
    - safe generated clutter
    - medium-risk archive-first targets
    - high-risk active surfaces
  - Separated repo-owned `__pycache__` clutter from `.venv/` so future cleanup does not cross environment boundaries.
  - Captured the current scale of historical UI runs (`70` folders) as evidence that archive bucketing should happen before any physical move/delete.
- Files touched:
  - `docs/project_cleanup_candidates.md`
  - `docs/project_inventory.md`
  - `docs/report_inventory.md`
- Verification run:
  - repo-owned `__pycache__` scan excluding `.venv/`
  - `demo_outputs/final29_showcase/ui_runs` folder count
  - root-level `reports/` file scan
  - path existence/readback check on the new cleanup queue doc
- Result:
  - The repo now has a concrete cleanup action queue instead of only a generic "needs cleanup" note.
  - Cleanup boundaries are clearer:
    - `.venv/` excluded
    - pinned UI-run evidence preserved
    - active runtime/config/checkpoint surfaces explicitly protected
- New risks:
  - The queue is ready, but no actual delete/archive pass has been executed yet.
  - Root-level `reports/` still contains a large amount of historical clutter, so any future move should likely be staged and documented.

### Round 24: first low-risk cleanup batch executed

- Did:
  - Removed repo-owned `__pycache__` directories across the workspace while explicitly excluding `.venv/`.
  - Re-ran the headless UI smoke suite immediately after cleanup to verify imports/entrypoints still work.
- Files touched:
  - no source files changed in the cleanup step itself
  - documentation updated after verification
- Verification run:
  - repo-owned `__pycache__` scan excluding `.venv/`
  - `QT_QPA_PLATFORM=offscreen python scripts/stitch_smoke_test.py`
- Result:
  - `36` repo-owned `__pycache__` directories were removed in the cleanup pass.
  - Smoke still passed `67/67`.
  - Post-validation, `9` active-runtime `__pycache__` directories reappeared under the currently exercised Python/UI paths; this is expected regeneration, not cleanup failure.
- New risks:
  - Historical/generated clutter remains in other areas such as root-level `reports/` debug logs and non-pinned `ui_runs/`.
  - A second cleanup pass should stay staged and should probably avoid active-runtime folders unless there is a specific reason.

### Round 25: root-level reports bucket index and stale-guide refresh

- Did:
  - Refreshed `reports/README.md`, which previously still described the top-level report root as active `core9`-centric structure.
  - Added `reports/root_level_index.md` to classify root-level report files into:
    - current direct-citation files
    - historical `core9_*`
    - historical `strategy_reset_*`
    - transient debug/validation logs
- Files touched:
  - `reports/README.md`
  - `reports/root_level_index.md`
  - `docs/report_inventory.md`
  - `docs/project_inventory.md`
- Verification run:
  - root-level report file count / prefix scan
  - existence/readback check on the refreshed `reports/README.md` and new `reports/root_level_index.md`
- Result:
  - `reports/` root now has current guidance that matches the actual repo state.
  - Root-level report clutter is no longer just "known to be large"; it is bucketed and ready for staged archive work.
- New risks:
  - This remains documentation/indexing work; physical archive moves have still not started.
  - The root-level report count is large enough that any future move should likely be scripted or batched by prefix.

### Round 26: real UI walkthrough artifact for Phase 1 evidence

- Did:
  - Added `scripts/capture_ui_runtime_walkthrough.py` to capture the video page in three states:
    - selected input
    - in progress
    - completed result
  - Ran the walkthrough on the real demo clip `sentence2_STUDENT_STUDY_BOOK_v2_pause.mp4`.
- Files touched:
  - `scripts/capture_ui_runtime_walkthrough.py`
  - `scripts/README.md`
  - `docs/project_inventory.md`
  - `docs/report_inventory.md`
  - `docs/report_ui_llm_summary.md`
- Verification run:
  - `python -m py_compile scripts/capture_ui_runtime_walkthrough.py`
  - `QT_QPA_PLATFORM=offscreen python scripts/capture_ui_runtime_walkthrough.py`
- Result:
  - New artifacts:
    - `reports/ui_walkthrough/walkthrough_01_selected.png`
    - `reports/ui_walkthrough/walkthrough_02_in_progress.png`
    - `reports/ui_walkthrough/walkthrough_03_result.png`
    - `reports/ui_walkthrough/walkthrough_summary.json`
  - The walkthrough used a real inference run and captured the resulting runtime artifact path:
    - `demo_outputs/final29_showcase/ui_runs/20260420_152350_163200/run_summary.json`
  - This is still offscreen evidence, but it is stronger than a single static result screenshot because it covers a real before/during/after flow.
- New risks:
  - This still does not replace a true human-observed desktop click-through on the local display.
  - The walkthrough currently covers one high-confidence demo clip; degraded-path GUI walkthrough evidence would still be valuable later.

### Round 27: degraded-path UI walkthrough and walkthrough-folder cleanup

- Did:
  - Upgraded the UI walkthrough script so it now captures two real cases:
    - normal demo flow
    - fallback-adopted degraded flow
  - Re-ran the walkthrough capture.
  - Removed the superseded single-case walkthrough PNGs from `reports/ui_walkthrough/`.
- Files touched:
  - `scripts/capture_ui_runtime_walkthrough.py`
  - `docs/report_inventory.md`
  - `docs/report_ui_llm_summary.md`
- Verification run:
  - `python -m py_compile scripts/capture_ui_runtime_walkthrough.py`
  - `QT_QPA_PLATFORM=offscreen python scripts/capture_ui_runtime_walkthrough.py`
  - walkthrough folder readback after cleanup
- Result:
  - `reports/ui_walkthrough/` now contains:
    - `normal_demo_01_selected.png`
    - `normal_demo_02_in_progress.png`
    - `normal_demo_03_result.png`
    - `fallback_adopted_demo_01_selected.png`
    - `fallback_adopted_demo_02_in_progress.png`
    - `fallback_adopted_demo_03_result.png`
    - `walkthrough_summary.json`
  - The fallback walkthrough records a real adopted fallback:
    - requested `rgb`
    - final `fusion`
    - `fallback_used=true`
    - `fallback_reason=primary_low_confidence`
    - runtime artifact path: `demo_outputs/final29_showcase/ui_runs/20260420_152723_474545/run_summary.json`
- New risks:
  - The walkthrough evidence is now much stronger, but it is still offscreen rather than a human-observed local-display capture.

### Round 28: ui_runs archive bucket planning

- Did:
  - Added an in-place `ui_runs` guide under `demo_outputs/final29_showcase/ui_runs/`.
  - Added `docs/ui_runs_archive_plan.md` to classify:
    - pinned-reference runs
    - 2026-04-20 verification-batch runs
    - 2026-04-08 historical integration-batch runs
  - Promoted the walkthrough result runs into pinned-reference status in the artifact index.
- Files touched:
  - `demo_outputs/final29_showcase/ui_runs/README.md`
  - `docs/ui_runs_archive_plan.md`
  - `docs/project_artifact_index.md`
  - `docs/project_inventory.md`
  - `docs/report_inventory.md`
  - `docs/project_execution_master.md`
- Verification run:
  - `ui_runs` folder count / prefix count scan
  - existence/readback check on the new `README.md` and archive-plan docs
- Result:
  - `ui_runs` is now organized conceptually into archive-ready buckets without moving files.
  - Current pinned references are now clearly separated from non-pinned historical batches.
- New risks:
  - This is still planning/indexing; no physical archive move has been done yet.
  - The pinned-reference set should stay small, otherwise future archive work becomes harder again.

### Round 29: root-level reports archive bucket planning

- Did:
  - Added `docs/reports_archive_plan.md` for root-level `reports/` files.
  - Classified the root-level report surface into:
    - direct-citation files to keep in place
    - `core9_*` historical series
    - `strategy_reset_*` historical series
    - transient debug/validation logs
- Files touched:
  - `docs/reports_archive_plan.md`
  - `docs/report_inventory.md`
  - `docs/project_inventory.md`
- Verification run:
  - root-level `reports/` prefix counts
  - existence/readback check on the new archive-plan doc
- Result:
  - Root-level `reports/` is now archive-ready conceptually, with explicit bucket counts and preconditions.
  - `P3-B` now has staged archive plans for both biggest historical clutter surfaces:
    - `reports/`
    - `demo_outputs/final29_showcase/ui_runs/`
- New risks:
  - This is still planning/indexing; physical moves remain a later dedicated pass.
  - The root-level report surface is large enough that any future move should probably be prefix-based and scripted.

### Round 30: maintenance workflow SOP for future handoff

- Did:
  - Added `docs/project_maintenance_workflow.md` as a verification-first maintenance SOP.
  - Connected it to the current cleanup/archive plan stack and evidence roots.
- Files touched:
  - `docs/project_maintenance_workflow.md`
  - `docs/project_inventory.md`
  - `docs/report_inventory.md`
  - `docs/report_draft_v1.md`
  - `docs/project_execution_master.md`
- Verification run:
  - existence/readback check on the new maintenance workflow doc
- Result:
  - The repo now has a durable maintenance/handoff procedure, not only static inventories.
  - `P3-C` now includes both report content and a repeatable maintenance process for later operators.
- New risks:
  - This improves handoff quality, but the report pack is still a working draft rather than final polished prose.

### Round 31: report draft polish toward handoff-ready v1

- Did:
  - Expanded `docs/report_draft_v1.md` with:
    - recommended maintenance workflow
    - remaining risks / next work
    - evidence appendix
  - Updated `docs/report_outline.md` so the structure now explicitly includes cleanup/archive workflow and an evidence appendix.
- Files touched:
  - `docs/report_draft_v1.md`
  - `docs/report_outline.md`
  - `docs/report_inventory.md`
- Verification run:
  - readback review of the updated draft and outline structure
- Result:
  - The report pack is now closer to handoff-ready v1 instead of only a technical summary.
  - Current evidence roots, maintenance workflow, and cleanup strategy are now part of the report narrative itself.
- New risks:
  - The report is still not final-polish prose and has not been converted into a presentation-style final submission.

## Verified Evidence Map

| area | evidence | current judgment |
| --- | --- | --- |
| final29 manifest exists | `dataset/manifests/final29_manifest.csv` | verified artifact exists |
| phase2 latest manifest exists | `dataset/manifests/phase2/final29_manifest_phase2_latest.csv` | verified artifact exists |
| preprocess metadata count | `dataset/processed/final29/metadata/preprocess_metadata.csv` -> 776 rows | `verified-complete` |
| skeleton metadata count | `dataset/processed/final29/metadata/skeleton_metadata.csv` -> 776 rows | `verified-complete` |
| preprocess failures | `reports/phase3/preprocess_failures.csv` header only | `verified-complete` for zero recorded failures |
| skeleton failures | `reports/phase3/skeleton_failures.csv` header only | `verified-complete` for zero recorded failures |
| final29 checkpoints | `checkpoints/final29/{skeleton,rgb,fusion}/best.pt` | verified artifact exists |
| demo8 checkpoints | `checkpoints/demo8/best.pt` | verified artifact exists |
| fixed showcase inputs | `dataset/processed/final29/demo_inputs_v2/*.mp4` | verified artifact exists |
| self-recorded route docs | `reports/self_recorded_eval/final_demo_route_report.md`, `final_demo_video_selection.md` | verified artifact exists |
| self-recorded route recheck | `reports/self_recorded_eval/self_recorded_route_recheck_20260420.md` | verified current selected+backup route behavior |
| artifact index | `docs/project_artifact_index.md` | active vs historical artifact roots now classified |
| runtime/legacy guides | `scripts/legacy/README.md`, `stitch/app/README.md` | active vs non-primary entrypoint surfaces now documented in-place |
| cleanup queue | `docs/project_cleanup_candidates.md` | verification-first cleanup candidates now classified |
| first cleanup batch | repo-owned `__pycache__` removal + 2026-04-20 smoke run | low-risk generated-clutter cleanup executed without breaking current UI path |
| reports root index | `reports/root_level_index.md` + refreshed `reports/README.md` | root-level report clutter now bucketed for staged cleanup |
| UI walkthrough | `reports/ui_walkthrough/*` + `walkthrough_summary.json` | real selected / in-progress / completed UI flow now captured |
| degraded UI walkthrough | `reports/ui_walkthrough/fallback_adopted_demo_*` + `walkthrough_summary.json` | real fallback-adopted UI flow now captured |
| ui_runs archive plan | `demo_outputs/final29_showcase/ui_runs/README.md` + `docs/ui_runs_archive_plan.md` | run folders now classified into pinned and archive-candidate batches |
| reports archive plan | `docs/reports_archive_plan.md` | root-level report files now classified into archive-ready buckets |
| maintenance workflow | `docs/project_maintenance_workflow.md` | future maintenance/cleanup/verification order now documented |
| report draft polish | `docs/report_draft_v1.md` + `docs/report_outline.md` | maintenance workflow and evidence appendix now included in the draft pack |
| report open-work snapshot | `docs/report_draft_v1.md`, `docs/report_outline.md`, `docs/report_inventory.md` | draft pack now states unresolved closure conditions instead of implying blanket completion |
| first reports archive batch | `reports/archive/transient_logs/20260420_batch1/` + updated report archive docs | low-risk transient logs have now been physically moved out of the root clutter |
| second reports archive batch | `reports/archive/transient_logs/20260420_batch2/` + updated archive docs | another bounded set of root-level compile logs has been physically archived |
| third reports archive batch | `reports/archive/transient_logs/20260420_batch3/` + updated archive docs | another bounded set of low-risk transient logs has been physically archived |
| fourth reports archive batch | `reports/archive/transient_logs/20260420_batch4/` + updated archive docs | another five zero-citation confidence/LLM transient logs have been physically archived |
| fifth reports archive batch | `reports/archive/transient_logs/20260420_batch5/` + updated archive docs | fourteen more zero-citation UI/LLM transient logs have been physically archived; only the cited diagnosis pair remains at the report root |
| ui interactive validation | `reports/ui_interactive_validation/interactive_validation_summary.json` + screenshots | near-interactive GUI evidence now covers route defaults, slow correction, timeout failure, and rapid re-click stale-state protection |
| machine interactive acceptance checklist | `reports/ui_interactive_validation/machine_acceptance_checklist.md` | machine-validated versus human-acceptance-pending boundaries are now written explicitly |
| ui_runs reference strategy | `docs/ui_runs_reference_migration_strategy.md` | the blocker preventing safe `20260408_*` moves is now documented concretely |
| ui_runs alias manifest | `demo_outputs/final29_showcase/ui_runs/archive_alias_manifest.json` | frozen-snapshot-safe logical archive buckets now exist without moving historical run folders |
| repo-root ui shim docs | `ui/README.md`, `ui/__init__.py`, `ui/inference_bridge.py`, `ui/uncertainty_panel.py` | repo-root `ui/` is now explicitly documented as compatibility-only instead of an active parallel UI surface |
| calibration docs | `reports/confidence_calibration_report.md`, `reports/calibration_runtime_audit_20260420.md` | artifact exists and current runtime consumption is verified |
| UI smoke | `scripts/stitch_smoke_test.py` run on 2026-04-20 | verified current code launches headless |

## Phase 1 Detailed Status

### P1-B UI sentence/template display

- Current status: `complete-but-needs-regression-check`
- What is now true:
  - Candidate panel can display scored alternate sentence templates with source and detail text.
  - Constrained demo bridge computes top template candidates from actual window output.
  - Real service inference now returns template candidates and uncertain segments from the current pipeline.
  - The main result card now exposes source metadata (`model / decode_mode / fallback`) directly in the primary result region.
  - Offscreen screenshot artifacts now exist for normal / maximized / fullscreen-sized layouts.
  - Additional offscreen screenshots now exist for real attempted-fallback and adopted-fallback runtime states.
- What is still missing:
  - A richer live interactive validation record with an actual inference run captured through the GUI.

### P1-C single-word correction area layout

- Current status: `complete-but-needs-regression-check`
- What is now true:
  - Candidate list panel height was increased and row layout now supports wrapped metadata instead of cramped two-line cards only.
  - Headless viewport checks now cover normal / maximized / fullscreen-sized layouts with low / medium / high candidate counts.
  - Offscreen screenshot artifacts now exist for those three layout sizes.
  - Real runtime snapshot artifacts now show the populated candidate and uncertainty panes on the current layout.
- What is still missing:
  - A true interactive fullscreen run if stricter visual sign-off is needed later.

### P1-D correction -> LLM stability

- Current status: `complete-with-human-acceptance-pending`
- Verified fix:
  - Manual correction no longer tokenizes natural-language `llm_final_text`.
  - Pending `corrected_result.json` now preserves corrected token sequence and marks `status=pending_llm_rerun`.
  - Offline Ollama fallback and repeated correction artifact updates were regression-checked on 2026-04-20.
  - Runtime/UI state now distinguishes `fallback_attempted` from `fallback_used`, reducing ambiguity when debugging repeated correction and degraded paths.
  - Near-interactive GUI validation now covers:
    - slow rerun while keeping corrected text visible
    - timeout failure without wiping the current corrected text
    - rapid re-click stale-state protection at the artifact layer
  - Successful correction artifacts now write `status=llm_rerun_complete`.
  - Failed correction reruns now write `status=llm_rerun_failed`.
- What is still missing:
  - a true human-observed local-display run if stricter sign-off is required later
  - this is now explicitly treated as human acceptance pending rather than as a blocker to machine-validated closure

### P1-E formal demo route

- Current status: `complete-with-human-acceptance-pending`
- What is now true:
  - `scripts/run_demo_showcase.py` now resolves `configs/final29_demo_route_config.json` and builds sentence-specific route jobs for the three locked demo clips.
  - A real acceptance run (`route_recheck_20260420`) passed all three locked showcase sentences with the intended per-sentence primary model choice.
  - The UI/service runtime path now records when route-driven fallback was attempted but not selected, with fresh evidence in `demo_outputs/final29_showcase/ui_runs/20260420_144136_629996/run_summary.json`.
  - A real degraded-case route probe now also proves `fallback_used=true` with the current bridge logic, with evidence in `demo_outputs/final29_showcase/ui_runs/20260420_145554_831714/run_summary.json`.
  - Near-interactive GUI validation now confirms that `MOTHER DRINK WATER` quick-demo selection requests `rgb` and completes with `model_used=rgb`.
- What is still missing:
  - a true human-observed local-display run if stricter end-to-end sign-off is needed
  - this is now explicitly treated as human acceptance pending rather than as a blocker to machine-validated closure

### P2-A decoder / constrained_demo tuning

- Current status: `complete-but-needs-regression-check`
- What is now true:
  - A controlled 4-config sweep was executed on 6 route-aware demo/self-recorded clips.
  - `conf024_margin005` beat the old baseline without introducing regressions on the evaluated set.
  - The promoted config preserved 3/3 fixed showcase success and 3/3 backup-video success.
- Evidence:
  - `reports/sentence_decoder_tuning/sentence_decoder_tuning_report.md`
  - `reports/sentence_decoder_tuning/sentence_decoder_tuning_summary.csv`
  - `reports/sentence_decoder_tuning/sentence_decoder_tuning_detail.csv`
  - `demo_outputs/final29_showcase/json/showcase_result.json` with tag `tuned_route_recheck_20260420`
- What is still missing:
  - broader regression sampling beyond the route-focused video subset

### P2-B demo8 specialized evaluation

- Current status: `complete-but-needs-regression-check`
- What is now true:
  - The A/B comparison has been refreshed under the current promoted decoder config.
  - `final29_fusion` still wins on the formal self-recorded showcase route.
  - `demo8_fusion` should not replace the mainline.
- Evidence:
  - `reports/ab_demo_mode_report.md`
  - `reports/ab_demo_mode_metrics.csv`
  - `reports/ab_demo_mode_examples.md`
- What is still missing:
  - if desired later, a narrower experiment to test whether demo8 is useful only for a specific backup sentence or non-primary lane

### P2-D calibration wiring

- Current status: `complete-but-needs-regression-check`
- What is now true:
  - Runtime audit confirms that current UI and bridge wiring use `final_decision_confidence` as the user-facing score.
  - `raw_model_confidence` is retained only for diagnostics.
  - This matches the previously documented calibration design.
- Evidence:
  - `reports/calibration_runtime_audit_20260420.md`
  - `reports/confidence_calibration_report.md`
  - `demo_outputs/final29_showcase/ui_runs/20260420_124750_646305/run_summary.json`
- What is still missing:
  - nothing urgent on wiring; only future enhancement work if a learned calibration layer is desired

## Blocking / Risk Notes

- Formal route config is now consumed by the showcase runner and has one fresh acceptance pass, but UI alignment evidence is still missing.
- Many historical reports exist, but not all have been revalidated against the current code path.
- This workspace lacks git metadata, so change provenance must be tracked through docs/logs/artifacts.
- Artifact indexing is now stronger, and the first low-risk `reports/` archive batch has been executed; larger archive moves should still remain verification-first.
- Root-level `reports/` and non-pinned `ui_runs/` still contain substantial historical clutter and should be handled in staged batches.
- `reports/project_report_inventory/` is now treated as a frozen historical snapshot, so `20260408_*` remains physically stable by default and is tracked through a logical alias manifest instead of a forced move.
- Active-runtime validation will naturally regenerate some `__pycache__`, so cleanup completion should be judged by boundary control, not by forcing the count to zero forever.

## Next Actions

1. Continue only low-risk root-level `reports/` archive batches after citation checks.
2. Keep the new machine-validated acceptance record in sync if the correction or route-default flow changes again.
3. Keep tightening report/inventory docs so the current evidence paths stay handoff-ready.

### Round 37: frozen-snapshot-safe ui_runs alias layer and machine-acceptance status update

- Did:
  - Added `demo_outputs/final29_showcase/ui_runs/archive_alias_manifest.json` so `ui_runs` now has a machine-readable logical archive layer without physically moving frozen historical runs.
  - Added `reports/ui_interactive_validation/machine_acceptance_checklist.md` to separate machine-validated coverage from still-pending human-observed local-display acceptance.
  - Updated `demo_outputs/final29_showcase/ui_runs/README.md`, `docs/ui_runs_archive_plan.md`, and `docs/ui_runs_reference_migration_strategy.md` so the default policy is now explicit: `reports/project_report_inventory/` is frozen and historical literal paths stay valid.
  - Updated master/report/inventory docs to move `P1-D` and `P1-E` into `complete-with-human-acceptance-pending` instead of treating the missing human-observed run as a hard blocker.
- Files touched:
  - `demo_outputs/final29_showcase/ui_runs/archive_alias_manifest.json`
  - `demo_outputs/final29_showcase/ui_runs/README.md`
  - `reports/ui_interactive_validation/machine_acceptance_checklist.md`
  - `docs/ui_runs_archive_plan.md`
  - `docs/ui_runs_reference_migration_strategy.md`
  - `docs/project_execution_master.md`
- Verification run:
  - readback review of the new alias manifest and machine-acceptance checklist
  - doc consistency review against `reports/ui_interactive_validation/interactive_validation_summary.json`
- Result:
  - `P1-D` and `P1-E` now have an evidence-backed terminal status under the new acceptance policy.
  - `ui_runs` archive planning is no longer blocked by undecided historical-inventory policy; it now has a non-breaking logical archive layer.
- New risks:
  - human-observed local-display sign-off is still not claimed
  - future physical movement of `20260408_*` is still optional and should only happen if it can preserve the frozen historical snapshot guarantees

### Round 38: fourth reports archive batch

- Did:
  - Citation-checked five root-level confidence/LLM transient logs and confirmed they were not referenced by active docs/runtime surfaces.
  - Physically moved those files into `reports/archive/transient_logs/20260420_batch4/`.
- Files touched:
  - `reports/archive/transient_logs/20260420_batch4/`
- Verification run:
  - text-reference scan across `docs/`, `reports/`, `scripts/`, `stitch/`, `configs/`, `llm/`, and `demo_outputs/`
  - post-move recount of root-level `reports/`
  - `QT_QPA_PLATFORM=offscreen python scripts/stitch_smoke_test.py`
- Result:
  - root-level `reports/` file count dropped to `802`
  - root-level transient logs dropped to `16`
  - smoke still passed `73/73`
- New risks:
  - remaining root transient logs still required another citation pass before any additional move

### Round 39: fifth reports archive batch and P3-B closure tightening

- Did:
  - Citation-checked the remaining root transient logs and identified fourteen more zero-citation compile/import/smoke files that were safe to archive.
  - Physically moved those files into `reports/archive/transient_logs/20260420_batch5/`.
  - Left only the two cited runtime-diagnosis artifacts at the root:
    - `ui_runtime_diagnosis.txt`
    - `ui_runtime_diagnosis_run.log`
  - Reclassified `P3-B` as `complete-but-needs-regression-check` because the frozen-snapshot-safe `ui_runs` strategy now exists and the root transient clutter has been reduced to the cited edge cases.
  - Reclassified `P3-C` as `complete-but-needs-regression-check` because the report pack now reflects the machine-acceptance policy, archive alias policy, and latest archive counts.
- Files touched:
  - `reports/archive/transient_logs/20260420_batch5/`
  - this master file and supporting report/archive docs
- Verification run:
  - text-reference scan across `docs/`, `reports/`, `scripts/`, `stitch/`, `configs/`, `llm/`, and `demo_outputs/`
  - post-move recount of root-level `reports/`
  - `QT_QPA_PLATFORM=offscreen python scripts/stitch_smoke_test.py`
- Result:
  - root-level `reports/` file count dropped to `788`
  - root-level transient logs dropped to `2`
  - smoke still passed `73/73`
- New risks:
  - the two remaining root transient diagnosis artifacts are intentionally preserved because they still have citations
  - broader `core9_*` and `strategy_reset_*` historical series remain indexed rather than physically archived, which is acceptable under the current low-risk cleanup policy

### Round 40: video-page layout and result-surface refinement

- Did:
  - Increased the desktop window default width and minimum width so the video workflow opens in a roomier layout by default.
  - Increased the overall uncertainty-panel height budget.
  - Removed the video-page candidate-results block from the visible UI surface.
  - Added an LLM recomposition possibilities section directly under the main result, showing the current token sequence plus alternative single-token recompositions as natural-language possibilities.
- Files touched:
  - `stitch/app/ui/main_window.py`
  - `stitch/app/ui/pages/video_page.py`
  - `stitch/app/ui/widgets/result_card.py`
  - `stitch/app/ui/widgets/uncertainty_panel.py`
  - `scripts/stitch_smoke_test.py`
- Verification run:
  - `python -m py_compile stitch/app/ui/main_window.py stitch/app/ui/pages/video_page.py stitch/app/ui/widgets/result_card.py stitch/app/ui/widgets/uncertainty_panel.py scripts/stitch_smoke_test.py`
  - `QT_QPA_PLATFORM=offscreen python scripts/stitch_smoke_test.py`
- Result:
  - smoke passed `72/72`
  - the video page now opens wider by default
  - the uncertainty area has a larger height budget
  - candidate results are no longer shown on the video page
  - the main result card now shows LLM recomposition possibilities beneath the primary recognition text
- New risks:
  - the new LLM possibility text is deterministic and based on the fallback natural-language renderer, so some out-of-template token combinations still read as rough English rather than polished prose

### Round 32: report-pack open-work snapshot

- Did:
  - Added an explicit open-work snapshot to `docs/report_draft_v1.md` so the v1 draft now names unresolved tasks and their closure conditions.
  - Updated `docs/report_outline.md` so the report structure itself now reserves space for unresolved-work framing.
  - Updated `docs/report_inventory.md` to reflect this latest polish.
- Files touched:
  - `docs/report_draft_v1.md`
  - `docs/report_outline.md`
  - `docs/report_inventory.md`
  - `docs/project_execution_master.md`
- Verification run:
  - readback review of the patched markdown files
- Result:
  - The report pack is now more honest and handoff-ready because it distinguishes verified strengths from still-open closure work.
- New risks:
  - This is documentation-only progress; it does not replace the still-missing interactive GUI acceptance or physical archive execution.

### Round 33: first physical reports archive batch

- Did:
  - Rechecked whether `ui_runs/20260408_*` could be moved safely and found too many historical references still pointed at those paths, so that batch was intentionally deferred.
  - Executed a safer first physical archive move under `reports/archive/transient_logs/20260420_batch1/`.
  - Moved six low-risk root-level transient smoke/integration logs out of `reports/`.
  - Updated `reports/README.md`, `reports/root_level_index.md`, `docs/reports_archive_plan.md`, and `docs/report_inventory.md` to match the new physical layout.
- Files touched:
  - `reports/README.md`
  - `reports/root_level_index.md`
  - `docs/reports_archive_plan.md`
  - `docs/report_inventory.md`
  - `docs/project_execution_master.md`
- Verification run:
  - verified `20260408_*` reference density before deciding not to move that batch
  - verified new archive destination contents under `reports/archive/transient_logs/20260420_batch1/`
  - recomputed root-level `reports/` counts after the move
- Result:
  - first physical archive move completed without touching current direct-citation reports
  - root-level `reports/` file count dropped to `817`
  - remaining transient root-level logs dropped to `31`
- New risks:
  - archive work is now real, so later batches must keep the same citation-check discipline
  - `ui_runs` physical archive is still deferred because current historical inventory files still reference many `20260408_*` paths

### Round 34: interactive correction/route validation plus stale-artifact fix

- Did:
  - Added a dedicated near-interactive GUI validation script at `scripts/capture_ui_interactive_validation.py`.
  - Changed correction progress UX so manual-correction reruns no longer wipe the current corrected text with a generic loading placeholder.
  - Marked failed correction reruns explicitly in `corrected_result.json` as `llm_rerun_failed`.
  - Fixed stale correction artifact pollution so rapid re-clicks now restore the latest token sequence instead of leaving an older worker's artifact behind.
  - Moved the active `UncertaintyPanel` implementation into `stitch/app/ui/widgets/uncertainty_panel.py` and left `ui/uncertainty_panel.py` as a compatibility shim.
- Files touched:
  - `stitch/app/ui/pages/video_page.py`
  - `stitch/app/ui/main_window.py`
  - `stitch/app/services/inference_service.py`
  - `stitch/app/controllers/video_controller.py`
  - `stitch/app/ui/widgets/uncertainty_panel.py`
  - `ui/uncertainty_panel.py`
  - `scripts/stitch_smoke_test.py`
  - `scripts/capture_ui_interactive_validation.py`
- Verification run:
  - `python -m py_compile` on modified runtime/UI scripts
  - `QT_QPA_PLATFORM=offscreen python scripts/stitch_smoke_test.py`
  - `QT_QPA_PLATFORM=offscreen python scripts/capture_ui_interactive_validation.py`
- Result:
  - smoke now passes `73/73`
  - route-default GUI validation now proves `MOTHER DRINK WATER` quick-demo selection requests `rgb` and finishes with `model_used=rgb`
  - slow correction validation now captures before/in-progress/completed GUI states and writes `status=llm_rerun_complete`
  - timeout validation now captures before/in-progress/error GUI states and writes `status=llm_rerun_failed`
  - rapid re-click validation now preserves the final latest token choice in `corrected_result.json`
- New risks:
  - the near-interactive evidence is still offscreen rather than a true human-observed local display run
  - LLM natural text may still normalize to the original sentence template even when corrected tokens differ, so token-level and natural-language outputs should continue to be read as separate fields

### Round 35: second reports archive batch and ui_runs blocker documentation

- Did:
  - Archived a second bounded batch of root-level transient compile logs under `reports/archive/transient_logs/20260420_batch2/`.
  - Updated `reports/README.md`, `reports/root_level_index.md`, `docs/reports_archive_plan.md`, and `docs/report_inventory.md` to match the new physical layout.
  - Added `docs/ui_runs_reference_migration_strategy.md` to document the actual blocker for moving `20260408_*`.
  - Updated `docs/ui_runs_archive_plan.md` with current counts and new pinned references created by the interactive validation runs.
- Files touched:
  - `reports/README.md`
  - `reports/root_level_index.md`
  - `docs/reports_archive_plan.md`
  - `docs/report_inventory.md`
  - `docs/ui_runs_archive_plan.md`
  - `docs/ui_runs_reference_migration_strategy.md`
  - `docs/report_draft_v1.md`
  - `docs/project_execution_master.md`
- Verification run:
  - citation scan for the selected transient compile-log files
  - archive destination content check for `reports/archive/transient_logs/20260420_batch2/`
  - root-level `reports/` recount after the move
- Result:
  - root-level `reports/` file count is now `812`
  - remaining transient root-level logs dropped to `26`
  - the `ui_runs` move blocker is now narrowed to retained historical references inside `reports/project_report_inventory/*`
- New risks:
  - `ui_runs` physical archive is still deferred pending an explicit policy decision on whether `reports/project_report_inventory/` is frozen or refreshable

### Round 36: repo-root ui shim clarification and third reports archive batch

- Did:
  - Added `ui/README.md` and clarified that repo-root `ui/` is compatibility-only, not the active desktop UI surface.
  - Added shim comments to `ui/__init__.py` and `ui/inference_bridge.py`.
  - Executed a third bounded root-level transient-log archive batch under `reports/archive/transient_logs/20260420_batch3/`.
  - Updated inventory/archive/report docs to match the new shim guidance and archive counts.
- Files touched:
  - `ui/README.md`
  - `ui/__init__.py`
  - `ui/inference_bridge.py`
  - `docs/project_inventory.md`
  - `reports/README.md`
  - `reports/root_level_index.md`
  - `docs/reports_archive_plan.md`
  - `docs/report_inventory.md`
  - `docs/report_draft_v1.md`
  - `docs/project_execution_master.md`
- Verification run:
  - root-level transient-log citation scan for the selected batch-3 files
  - archive destination content check for `reports/archive/transient_logs/20260420_batch3/`
  - root-level `reports/` recount after the move
- Result:
  - root-level `reports/` file count is now `809`
  - remaining transient root-level logs dropped to `23`
  - repo-root `ui/` is now explicitly documented as shim-only, reducing ambiguity about active entrypoints
- New risks:
  - further root-level archive work is still possible, but the remaining gains are increasingly incremental
  - the major unresolved archive blocker remains `ui_runs/20260408_*` versus `reports/project_report_inventory/*`

### Round 41: video page decode mode locked to constrained_demo

- Did:
  - Removed the video-page decode-mode selector from the user-facing controls and replaced it with a fixed status label.
  - Forced the video-page start request to always emit `decode_mode=constrained_demo` instead of reading any UI override.
  - Updated quick-demo route application and runtime status rendering so the page no longer depends on a removable `decode_combo`.
  - Updated smoke and near-interactive validation scripts so they validate the fixed-mode behavior instead of expecting a mode dropdown.
- Files touched:
  - `stitch/app/ui/pages/video_page.py`
  - `scripts/stitch_smoke_test.py`
  - `scripts/capture_ui_interactive_validation.py`
  - `scripts/capture_ui_runtime_walkthrough.py`
  - `docs/project_verification_matrix.md`
  - `docs/project_execution_master.md`
- Verification run:
  - `python -m py_compile stitch/app/ui/pages/video_page.py scripts/stitch_smoke_test.py scripts/capture_ui_interactive_validation.py scripts/capture_ui_runtime_walkthrough.py`
  - `QT_QPA_PLATFORM=offscreen python scripts/stitch_smoke_test.py`
  - `QT_QPA_PLATFORM=offscreen python scripts/capture_ui_interactive_validation.py`
- Result:
  - smoke passed `72/72`
  - fresh interactive validation summary now records `decode_mode=constrained_demo` without relying on a UI dropdown
  - the video page can no longer be switched to `unconstrained` from the desktop UI surface
- New risks:
  - `unconstrained` still exists at script/service level, so future docs and tests must stay clear that the lock applies to the desktop video page, not every lower-level tool in the repo

### Round 42: first script isolation batch and active-surface docs

- Did:
  - Physically moved zero-reference historical scripts out of the root `scripts/` surface into new `scripts/legacy/{phase2,core9,stage3,self_recorded,workspace,literature}/` buckets.
  - Added `docs/project_runtime_surface.md` to define the active runtime/data/eval boundary.
  - Added `docs/project_isolated_surface.md` to record exactly which scripts were isolated and why.
  - Refreshed `scripts/README.md`, `scripts/legacy/README.md`, `docs/project_inventory.md`, and `docs/project_cleanup_candidates.md` so the repo now distinguishes active and isolated script surfaces explicitly.
- Files touched:
  - `docs/project_runtime_surface.md`
  - `docs/project_isolated_surface.md`
  - `scripts/README.md`
  - `scripts/legacy/README.md`
  - `docs/project_inventory.md`
  - `docs/project_cleanup_candidates.md`
  - `docs/project_execution_master.md`
- Verification run:
  - root/control-surface reference scan against `docs/`, `stitch/app/`, `configs/`, and `scripts/README.md` before the move
  - post-move runtime regression checks are required immediately after this doc update
- Result:
  - the root `scripts/` folder is materially narrower and now maps more closely to the actual final29 runtime/eval mainline
  - historical phase2/core9/stage3 utilities are preserved under `scripts/legacy/` instead of remaining mixed into the active surface
- New risks:
  - old reports outside the current control surface may still cite some pre-move root script paths, so later historical report audits should treat those as archival references rather than active entrypoints

### Round 43: post-isolation runtime regression verification

- Did:
  - Recounted the root `scripts/` surface after the isolation batch to confirm only the active final29 runtime/eval/data scripts remained at the top level.
  - Re-ran `python -m py_compile` across the active desktop runtime, inference bridge, showcase runner, smoke test, and UI verification helpers.
  - Re-ran the full headless UI smoke suite.
  - Re-ran the formal route-aware showcase acceptance using tag `cleanup_surface_recheck_20260420`.
- Files touched:
  - `docs/project_execution_master.md`
- Verification run:
  - `Get-ChildItem scripts -File`
  - `python -m py_compile stitch/app/main.py stitch/app/ui/main_window.py stitch/app/ui/pages/video_page.py stitch/app/services/inference_bridge.py stitch/app/services/inference_service.py scripts/infer_sentence_demo.py scripts/run_demo_showcase.py scripts/stitch_smoke_test.py scripts/capture_ui_interactive_validation.py scripts/capture_ui_runtime_walkthrough.py scripts/diagnose_runtime_env.py`
  - `QT_QPA_PLATFORM=offscreen python scripts/stitch_smoke_test.py`
  - `python scripts/run_demo_showcase.py --tag cleanup_surface_recheck_20260420`
- Result:
  - root `scripts/` now contains only the narrowed active surface plus `README.md` and `__init__.py`
  - smoke passed `72/72`
  - showcase acceptance still passed all three locked sentences:
    - `STUDENT GO SCHOOL` [fusion] -> `STUDENT GO SCHOOL`
    - `STUDENT STUDY BOOK` [fusion] -> `STUDENT STUDY BOOK`
    - `MOTHER DRINK WATER` [rgb] -> `MOTHER DRINK WATER`
  - the active runtime surface survived the isolation batch without breaking the formal demo route
- New risks:
  - historical reports may still contain old root-script paths for the moved legacy files, so future report cleanup should preserve those as frozen historical references rather than treating them as current entrypoints

### Round 44: portable bundle verification anchor and handoff-doc sync

- Did:
  - Audited the portable bundle root, mandatory docs, bundle manifest, active folders, and current validation evidence as the new primary carry-away workspace.
  - Patched `scripts/verify_portable_bundle.py` so every run now writes both tagged evidence and stable `portable_bundle_validation_latest.{json,md}` pointers.
  - Corrected bundle-facing docs so they describe the actual files and evidence that exist in this portable workspace instead of stale source-workspace references.
  - Reclassified `P1-A` to `complete-but-needs-regression-check` because the bundle now has a trustworthy inventory surface plus a stable latest-validation anchor.
- Files touched:
  - `scripts/verify_portable_bundle.py`
  - `README.md`
  - `docs/portable_bundle_inventory.md`
  - `docs/github_upload_strategy.md`
  - `docs/project_inventory.md`
  - `docs/report_inventory.md`
  - `docs/project_execution_master.md`
  - `docs/project_verification_matrix.md`
- Verification run:
  - `python -m py_compile scripts/verify_portable_bundle.py`
  - `python scripts/verify_portable_bundle.py --tag portable_rebaseline_20260423`
- Result:
  - portable validation reran successfully inside the carry-away workspace
  - stable evidence pointers now exist at:
    - `reports/portable_bundle_validation/portable_bundle_validation_latest.json`
    - `reports/portable_bundle_validation/portable_bundle_validation_latest.md`
  - bundle-facing inventory and report docs now match the actual portable contents and no longer point readers at omitted historical planning files as if they were present here
- New risks:
  - future code, config, or packaging changes must rerun portable validation so the stable `latest` evidence remains truthful
