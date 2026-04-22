# Self Recorded Repair Plan

- failed_subset_size: 4
- baseline_failed_subset_success: 0 / 4
- best_experiment: `exp1_final29_fusion_baseline_control`
- best_failed_subset_success: 0 / 4

## Per Failed Clip Decision

- MOTHER DRINK WATER_1.mp4 (MOTHER DRINK WATER): best_pred=`STUDENT GO SCHOOL`, demo8_pred=`STUDENT GO SCHOOL`, action=`re_record_recommended`
- MOTHER DRINK WATER_2.mp4 (MOTHER DRINK WATER): best_pred=`STUDENT GO SCHOOL`, demo8_pred=`STUDENT GO SCHOOL`, action=`re_record_recommended`
- MOTHER DRINK WATER_3.mp4 (MOTHER DRINK WATER): best_pred=`STUDENT GO SCHOOL`, demo8_pred=`STUDENT GO SCHOOL`, action=`re_record_recommended`
- STUDENT STUDY BOOK_3.mp4 (STUDENT STUDY BOOK): best_pred=`STUDENT GO SCHOOL`, demo8_pred=`STUDENT GO SCHOOL`, action=`re_record_recommended`

## Demo Clip Recommendation

- Keep all baseline-success clips as primary demo set.
- Add only those failed clips that are rescued by best decoder experiment.
- For clips still unstable after minimal fixes, prefer re-record over forcing low-confidence decoding.
