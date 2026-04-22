# ASL 影片辨識專案執行指南

## Repo 目標
本 repo 是一個以 ASL 影片辨識為核心的專案，包含資料整理、特徵抽取、模型訓練、句子級 demo、UI 整合、Ollama LLM 後處理、uncertain candidate interaction 與正式展示路線。

## 工作原則
- 先盤點、再修改、再驗證。
- 不可只產出建議，必須落地修改與驗證。
- 複雜任務先建立計畫與任務文件，再開始實作。
- 每次修改後都要更新文件與驗證結果。
- 若發現「聲稱已完成」但其實未完成，必須直接改狀態。

## 最高優先主線
1. UI 候選句子 / 模板顯示
2. 單字調整區排版與寬度優化
3. 選字後 LLM 重構流程穩定性
4. demo route 正式入口驗收
5. decoder / constrained_demo 微調
6. demo8 專用微調
7. hard negative 強化
8. calibration 正式套用確認
9. 程式整理
10. 檔案整理
11. 報告素材整理

## 必讀路徑
- `configs/`
- `scripts/`
- `llm/`
- `stitch/app/`
- `reports/`
- `demo_outputs/`
- `checkpoints/`
- `dataset/`
- `docs/`

## 必建 / 必維護文件
- `docs/project_execution_master.md`
- `docs/project_verification_matrix.md`
- `docs/project_inventory.md`
- `docs/report_inventory.md`

## 完成定義
某任務只有在以下條件都成立時才能標記完成：
- 已修改必要程式或文件
- 已完成對應驗證
- 已確認正式展示主線未壞
- 已更新 `docs/project_execution_master.md`
- 已留下可追蹤證據（log / report / artifact / diff）

## 驗證要求
- 影響 UI：必做 UI smoke test
- 影響 LLM：必測 timeout / unavailable / repeated correction / stale state
- 影響 demo route：必做正式驗收 run
- 影響 decoder / calibration：必做 before/after 比較
- 影響檔案整理：必檢查 import、config、入口是否正常

## 禁止事項
- 不可未驗證就大規模刪檔
- 不可只看舊產物就當成功
- 不可破壞正式展示主線
- 不可只改局部不檢查 wiring
- 不可把任務寫成完成但沒有證據

## 回報格式
每輪回報需包含：
- 做了什麼
- 改了哪些檔案
- 跑了哪些驗證
- 結果如何
- 下一步做什麼

## Execution policy for this repository

- Do not stop after completing only one subtask.
- Do not ask for a checkpoint after every small change.
- Continue working through the task list until one of these is true:
  1. all requested tasks are fully completed and verified;
  2. you hit a real blocker that cannot be resolved from the repository, local tools, or available artifacts;
  3. a destructive or irreversible action requires user approval.

## Required working loop

For every task:
1. read the current state from `docs/project_execution_master.md` and `docs/project_verification_matrix.md`
2. pick the highest-priority unfinished item
3. implement the smallest meaningful batch of changes
4. run targeted verification
5. inspect artifacts and regressions
6. update the docs with status, evidence, and next step
7. continue immediately to the next unfinished item

## Done means

A task is not complete unless:
- code or docs are updated if needed
- relevant tests / checks have been run
- regression impact has been checked
- evidence artifacts are written
- `docs/project_execution_master.md` is updated
- `docs/project_verification_matrix.md` is updated

## Response policy

- Do not stop merely to summarize progress.
- Only return control when:
  - the full requested batch is complete, or
  - a true blocker remains after reasonable self-recovery attempts.
- When reporting progress, include what was changed, how it was verified, and what item you are continuing with next.

## Default blocker policy

- Historical inventory files under `reports/project_report_inventory/` are frozen snapshots unless explicitly reauthorized for rebuild.
- If archive migration is blocked by historical literal-path references, prefer alias/manifests/staged migration over destructive moves.
- UI tasks that cannot honestly claim human-observed acceptance may still be closed as `complete-with-human-acceptance-pending` if strong machine-generated interactive evidence exists.

## Continuation policy

- Do not stop after each small improvement.
- Continue until all active priority items are either:
  - completed and verified, or
  - moved to a justified terminal status with evidence.
- Only stop for a blocker not already covered by the default blocker policy.