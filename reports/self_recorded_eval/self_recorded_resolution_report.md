# Self Recorded Resolution Report

1. Original failed 4 clips: MOTHER DRINK WATER_1.mp4, MOTHER DRINK WATER_2.mp4, MOTHER DRINK WATER_3.mp4, STUDENT STUDY BOOK_3.mp4
2. Main failure causes: sentence-level confusion (`MOTHER DRINK WATER` -> `STUDENT GO SCHOOL`) and one clip-level transition drift (`STUDENT STUDY BOOK_3`).
3. Minimal fixes tested: decoder parameter tuning, fusion+rgb confidence-gated rescue, failed-only demo8 fusion comparison, LLM kept non-blocking.
4. Repair result on failed subset: baseline 0/4 -> best 0/4 (`exp1_final29_fusion_baseline_control`).
5. Projected full 9-video success if adopting best repair policy: 5/9 -> 5/9.
6. Requirement check (`3 self-recorded continuous sentences can be recognized`): not met
7. If still not fully stable: prioritize re-recording `MOTHER DRINK WATER` clips with clearer pauses, then re-run failed-only decoder tuning.
