# Failed Cases Root Cause

- target_mode: `fusion_constrained_demo`
- failed_count: 4 / 9

## MOTHER DRINK WATER_1.mp4

- expected: `MOTHER DRINK WATER`
- predicted(raw/final): `STUDENT GO SCHOOL` / `STUDENT GO SCHOOL`
- confidence(raw/final): `0.275443` / `0.764716`
- uncertain windows: `42 / 42`
- dominant raw labels: `[('TEACHER', 27), ('SCHOOL', 10), ('WANT', 5)]`
- cause labels: `vision_model_confusion;constrained_decoder_segment_rule_issue;confidence_or_margin_instability;llm_timeout_non_blocking;recording_style_domain_gap`
- evidence: decoder selected wrong template because vision logits were dominated by non-target tokens.
- evidence: expected tokens appear in top-3 but rarely become top-1 smooth labels.
- evidence: uncertain windows 42 / 42 indicate low-margin unstable decision regions.
- evidence: llm timed out, but final tokens already failed before llm rewrite; timeout is not primary classification cause.
- evidence: all 3 videos of the same sentence fail with same wrong template, indicating sentence-specific domain mismatch.

## MOTHER DRINK WATER_2.mp4

- expected: `MOTHER DRINK WATER`
- predicted(raw/final): `STUDENT GO SCHOOL` / `STUDENT GO SCHOOL`
- confidence(raw/final): `0.297667` / `0.801427`
- uncertain windows: `42 / 42`
- dominant raw labels: `[('TEACHER', 29), ('SCHOOL', 7), ('WANT', 5), ('WATER', 1)]`
- cause labels: `vision_model_confusion;constrained_decoder_segment_rule_issue;confidence_or_margin_instability;llm_timeout_non_blocking;recording_style_domain_gap`
- evidence: decoder selected wrong template because vision logits were dominated by non-target tokens.
- evidence: expected tokens appear in top-3 but rarely become top-1 smooth labels.
- evidence: uncertain windows 42 / 42 indicate low-margin unstable decision regions.
- evidence: llm timed out, but final tokens already failed before llm rewrite; timeout is not primary classification cause.
- evidence: all 3 videos of the same sentence fail with same wrong template, indicating sentence-specific domain mismatch.

## MOTHER DRINK WATER_3.mp4

- expected: `MOTHER DRINK WATER`
- predicted(raw/final): `STUDENT GO SCHOOL` / `STUDENT GO SCHOOL`
- confidence(raw/final): `0.319675` / `0.803199`
- uncertain windows: `44 / 44`
- dominant raw labels: `[('TEACHER', 31), ('SCHOOL', 12), ('WANT', 1)]`
- cause labels: `vision_model_confusion;constrained_decoder_segment_rule_issue;confidence_or_margin_instability;llm_timeout_non_blocking;recording_style_domain_gap`
- evidence: decoder selected wrong template because vision logits were dominated by non-target tokens.
- evidence: expected tokens appear in top-3 but rarely become top-1 smooth labels.
- evidence: uncertain windows 44 / 44 indicate low-margin unstable decision regions.
- evidence: llm timed out, but final tokens already failed before llm rewrite; timeout is not primary classification cause.
- evidence: all 3 videos of the same sentence fail with same wrong template, indicating sentence-specific domain mismatch.

## STUDENT STUDY BOOK_3.mp4

- expected: `STUDENT STUDY BOOK`
- predicted(raw/final): `STUDENT GO SCHOOL` / `STUDENT GO SCHOOL`
- confidence(raw/final): `0.321691` / `0.723106`
- uncertain windows: `43 / 43`
- dominant raw labels: `[('WANT', 21), ('SCHOOL', 12), ('GO', 8), ('STUDENT', 1), ('BOOK', 1)]`
- cause labels: `constrained_decoder_segment_rule_issue;confidence_or_margin_instability;llm_timeout_non_blocking;recording_pacing_or_transition_issue`
- evidence: expected tokens appear in top-3 but rarely become top-1 smooth labels.
- evidence: uncertain windows 43 / 43 indicate low-margin unstable decision regions.
- evidence: llm timed out, but final tokens already failed before llm rewrite; timeout is not primary classification cause.
- evidence: same sentence has 2/3 success, suggesting this clip has transition/pacing variation rather than global sentence failure.
