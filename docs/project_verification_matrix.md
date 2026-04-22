# Project Verification Matrix

- Last updated: 2026-04-23

## Verification Status Legend

- `verified-complete`
- `complete-with-human-acceptance-pending`
- `complete-but-needs-regression-check`
- `claimed-complete-but-unverified`
- `not-actually-complete`

## A. Data and Model Mainline

| item | status | evidence | note |
| --- | --- | --- | --- |
| 資料整理與版本定案 | `complete-but-needs-regression-check` | `docs/dataset_status.md`, `dataset/manifests/final29_manifest.csv`, `dataset/manifests/phase2/final29_manifest_phase2_latest.csv` | current manifests confirm a 29-class final29 set without FOOD |
| manifest / audit / preprocessing 流程 | `complete-but-needs-regression-check` | `dataset/manifests/final29_manifest.csv`, `reports/build_manifest.log`, phase3 reports | artifacts exist; current rerun not yet performed |
| final30 -> final29 收斂 | `complete-but-needs-regression-check` | `configs/final30_data_config.json`, `reports/final29_transition_report.md`, current final29 manifests | transition report and current manifests align on the final29 output line |
| FOOD 移除 | `verified-complete` | `configs/final30_data_config.json`, `docs/dataset_status.md`, current final29 manifests | both audited final29 manifests contain 29 labels and exclude FOOD |
| final29 summary / audit / transition report | `complete-but-needs-regression-check` | `reports/final29_*`, `reports/final29_transition_report.md` | reports exist |
| RGB clip preprocessing | `verified-complete` | `dataset/processed/final29/rgb_clips/*`, `reports/phase3/preprocess_summary.csv` | processed outputs exist |
| skeleton extraction | `verified-complete` | `dataset/processed/final29/skeleton/*`, `reports/phase3/skeleton_extraction_summary.csv` | processed outputs exist |
| preprocess 成功 776 clips | `verified-complete` | `dataset/processed/final29/metadata/preprocess_metadata.csv` row count = 776 | verified 2026-04-20 |
| skeleton 成功 776 clips | `verified-complete` | `dataset/processed/final29/metadata/skeleton_metadata.csv` row count = 776 | verified 2026-04-20 |
| failure = 0 | `verified-complete` | `reports/phase3/preprocess_failures.csv`, `reports/phase3/skeleton_failures.csv` | header only, no failure rows |
| skeleton baseline | `complete-but-needs-regression-check` | `reports/phase4/*`, `checkpoints/final29/skeleton/best.pt` | artifacts exist |
| rgb baseline | `complete-but-needs-regression-check` | `reports/phase5/*`, `checkpoints/final29/rgb/best.pt` | artifacts exist |
| fusion baseline | `complete-but-needs-regression-check` | `reports/phase6/*`, `checkpoints/final29/fusion/best.pt` | artifacts exist |
| checkpoints | `verified-complete` | `checkpoints/final29/*`, `checkpoints/demo8/*` | verified 2026-04-20 |
| metrics / confusion / reports | `complete-but-needs-regression-check` | `reports/phase4-6/*`, confusion reports | reports exist |
| fusion 主模型 | `complete-but-needs-regression-check` | config defaults + checkpoints + reports | current formal route still not fully wired |
| rgb 備援模型 | `complete-but-needs-regression-check` | `configs/final29_demo_config.json`, `demo_outputs/final29_showcase/ui_runs/20260420_144136_629996/run_summary.json`, `demo_outputs/final29_showcase/ui_runs/20260420_145554_831714/run_summary.json` | runtime now records both attempted-but-not-selected and adopted fallback decisions; GUI click-through evidence is still desirable |
| final29 vs demo8 A/B | `complete-but-needs-regression-check` | refreshed `reports/ab_demo_mode_report.md` on 2026-04-20 | current decoder baseline rechecked |
| final29_fusion 成為正式展示主模型 | `complete-but-needs-regression-check` | refreshed A/B report + tuned showcase acceptance | still the recommended default path |

## B. Sentence Demo and Formal Showcase

| item | status | evidence | note |
| --- | --- | --- | --- |
| 三句固定 demo | `verified-complete` | `dataset/processed/final29/demo_inputs_v2/*.mp4`, configs | verified files exist |
| constrained_demo 流程 | `complete-but-needs-regression-check` | `scripts/infer_sentence_demo.py`, promoted `configs/final29_demo_config.json`, tuning report | code exists, tuned baseline promoted, broader regression still pending |
| v2_pause demo assets | `verified-complete` | `dataset/processed/final29/demo_inputs_v2/*.mp4` | verified files exist |
| 一鍵展示入口 | `complete-but-needs-regression-check` | `scripts/run_demo_showcase.py`, `run_demo_showcase.bat`, tuned route-aware showcase outputs, route-aware service fallback artifacts, `reports/ui_interactive_validation/interactive_validation_summary.json` | fresh route-aware acceptance passed on locked showcase assets; near-interactive GUI validation now also proves quick-demo defaults align on the checked route |
| 正式展示輸出 | `complete-but-needs-regression-check` | `demo_outputs/final29_showcase/*`, tag `route_recheck_20260420` | fresh acceptance artifacts exist |
| showcase outputs | `complete-but-needs-regression-check` | `demo_outputs/final29_showcase/json/showcase_result.json` | refreshed by route-aware acceptance run |
| 正式展示影片最終選定 | `complete-but-needs-regression-check` | `reports/self_recorded_eval/final_demo_video_selection.md` | documented |
| backup 影片指定 | `complete-but-needs-regression-check` | selection report + 2026-04-20 backup acceptance probe | documented and freshly rechecked |
| route config 建立 | `verified-complete` | `configs/final29_demo_route_config.json` | file exists and runner now resolves it |
| 自錄 9 支 inventory | `complete-but-needs-regression-check` | `reports/self_recorded_eval/self_recorded_inventory.*` | artifacts exist |
| failed-only 驗證 | `complete-but-needs-regression-check` | `reports/self_recorded_eval/new_failed_only_*` | artifacts exist |
| 補錄 5 支後再次驗證 | `complete-but-needs-regression-check` | `reports/self_recorded_eval/new_recordings_inventory.*` | artifacts exist |
| 自錄 3 組句子可成功辨識 | `verified-complete` | `reports/self_recorded_eval/self_recorded_route_recheck_20260420.md` | route-aware selected+backup recheck passed on 2026-04-20 |
| 不需再重錄影片 | `complete-but-needs-regression-check` | `reports/self_recorded_eval/self_recorded_route_recheck_20260420.md`, `final_demo_video_selection.md` | current locked selection and backups passed; only reopen if route policy changes |

## C. UI / LLM / Interaction

| item | status | evidence | note |
| --- | --- | --- | --- |
| UI 主流程整合 | `complete-but-needs-regression-check` | `stitch/app/ui/main_window.py`, smoke pass | headless verified |
| 模型接入 UI | `complete-but-needs-regression-check` | `InferenceService`, bridge, smoke pass, `reports/ui_interactive_validation/interactive_validation_summary.json` | near-interactive GUI validation reran the live sentence-demo path |
| fusion / rgb 切換 | `complete-but-needs-regression-check` | video page combo + service/bridge + route-aware `run_summary.json` artifacts | present in code and current runtime path now records both attempted and adopted route-driven fallback comparison |
| constrained / unconstrained 切換 | `not-actually-complete` | `stitch/app/ui/pages/video_page.py`, `scripts/stitch_smoke_test.py`, `reports/ui_interactive_validation/interactive_validation_summary.json` | video page is now intentionally locked to `constrained_demo`; unconstrained remains only as a lower-level script/service capability, not a user-facing UI toggle |
| Ollama 後處理整合 | `complete-but-needs-regression-check` | `llm/`, `InferenceService` | live Ollama not exercised today |
| token / sentence 重組 | `complete-but-needs-regression-check` | service + docs | live rerun pending |
| uncertain segments 回傳 UI | `complete-but-needs-regression-check` | bridge + uncertainty panel | code path present |
| non-blocking 後處理 | `complete-but-needs-regression-check` | controller worker path | live concurrency test pending |
| Ollama 不在線時不 crash | `complete-but-needs-regression-check` | README/docs + service-level offline regression | offline path remains verified; this round focused on slow/timeout correction UX rather than another offline GUI run |
| candidate interaction | `complete-but-needs-regression-check` | controller wiring + smoke + `reports/ui_interactive_validation/interactive_validation_summary.json` | near-interactive correction validation now covers slow rerun, timeout failure, and rapid re-click stale-state handling |
| corrected_result.json 保存 | `complete-but-needs-regression-check` | service + video page code + interactive correction artifacts | success now writes `llm_rerun_complete`, timeout writes `llm_rerun_failed`, and stale workers no longer leave older final tokens behind |
| correction artifacts | `complete-but-needs-regression-check` | `demo_outputs/.../llm/*` + interactive validation summary | artifact overwrite, timeout failure marking, and stale-state restoration are now validated with near-interactive evidence |
| confidence 拆分 | `verified-complete` | UI result card + calibration report + code | current UI fields verified in code |
| UI 顯示 final decision confidence | `verified-complete` | `stitch/app/ui/widgets/result_card.py` | code verified |

## D. UI Visual / Layout

| item | status | evidence | note |
| --- | --- | --- | --- |
| 白底主題 | `complete-but-needs-regression-check` | `stitch/app/resources/qss/theme.qss`, `reports/ui_snapshots/*.png` | offscreen screenshots now reflect the current light theme path |
| 黑底問題修正 | `complete-but-needs-regression-check` | `stitch/app/resources/qss/theme.qss`, `reports/ui_snapshots/*.png` | current theme path is light and screenshots show no dark-background regression; offscreen font rendering still limits full visual sign-off |
| 元件過大問題修正 | `complete-but-needs-regression-check` | current UI layout + `scripts/stitch_smoke_test.py` 55/55 pass | headless viewport geometry checks now cover candidate/uncertainty panes |
| 全螢幕超框問題修正 | `complete-but-needs-regression-check` | `reports/ui_snapshots/fullscreen_1920x1080.png`, viewport smoke checks | offscreen fullscreen-sized capture now exists, but a true interactive fullscreen run is still desirable |
| 一般 / 最大化 / 全螢幕可用性改善 | `complete-but-needs-regression-check` | `scripts/stitch_smoke_test.py` viewport geometry checks + `reports/ui_snapshots/{normal,maximized,fullscreen}_*.png` | strong headless and screenshot evidence now exists; manual fullscreen capture is still desirable |

## E. Portable Bundle / Handoff

| item | status | evidence | note |
| --- | --- | --- | --- |
| portable bundle 結構盤點 | `verified-complete` | `README.md`, `bundle_manifest.json`, `docs/portable_bundle_inventory.md`, `docs/project_inventory.md` | active portable surface re-audited on 2026-04-23 |
| portable bundle 全套機器驗證 | `verified-complete` | `reports/portable_bundle_validation/portable_bundle_validation_latest.json`, `reports/portable_bundle_validation/portable_bundle_validation_latest.md` | latest rerun completed successfully on 2026-04-23 |
| stable latest 驗證指標 | `verified-complete` | `scripts/verify_portable_bundle.py`, `reports/portable_bundle_validation/portable_bundle_validation_latest.*` | bundle validation now writes both tagged and stable latest reports |
| GitHub upload 準備文件 | `verified-complete` | `README.md`, `docs/github_upload_strategy.md`, `docs/report_inventory.md` | bundle-facing upload and evidence guidance now matches current contents |

## High-Priority Findings from Current Audit

1. `P1-A` is now materially stronger in this portable workspace: the bundle has a rerunnable machine-validation suite plus stable `portable_bundle_validation_latest.*` evidence pointers, so reviewers no longer need to infer which tagged report is current.
2. `P1-D` remains machine-validated strongly enough for `complete-with-human-acceptance-pending`: near-interactive GUI validation covers slow rerun, timeout failure, and rapid re-click stale-state protection, while human-observed local-display acceptance is explicitly deferred rather than implied.
3. `P1-E` remains machine-validated strongly enough for `complete-with-human-acceptance-pending`: showcase runner consumes route config, a fixed-route acceptance pass succeeded, and quick-demo GUI validation confirms route-default alignment on the checked route.
4. `P2-C` remains evidence-backed rather than assumed: a fresh targeted hard-negative audit on 2026-04-20 shows that `STUDY/SCHOOL` and `BOOK/STUDY` still have real pairwise confusion, while `DRINK/WATER` and `STUDENT/FAMILY` mostly fail into other labels, so a pair-only rescue would be misleading without broader model/data work.
