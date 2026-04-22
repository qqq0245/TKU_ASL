# Hard Negative Pair Evaluation

- Date: 2026-04-20
- Manifest: `dataset/manifests/phase2/final29_manifest_phase2_latest.csv`
- Models: `fusion, rgb`
- Splits: `test, val`

## Pair Summary

| model | split | pair | n | left_exact | right_exact | left->right | right->left |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fusion | test | STUDY vs SCHOOL | 15 | 0.500 | 0.273 | 1 | 1 |
| fusion | test | BOOK vs STUDY | 7 | 0.000 | 0.500 | 1 | 1 |
| fusion | test | DRINK vs WATER | 8 | 0.000 | 0.250 | 0 | 0 |
| fusion | test | STUDENT vs FAMILY | 13 | 0.200 | 0.667 | 0 | 0 |
| fusion | val | STUDY vs SCHOOL | 15 | 0.000 | 0.455 | 2 | 0 |
| fusion | val | BOOK vs STUDY | 7 | 0.333 | 0.000 | 0 | 0 |
| fusion | val | DRINK vs WATER | 8 | 0.500 | 0.000 | 0 | 0 |
| fusion | val | STUDENT vs FAMILY | 13 | 0.100 | 0.667 | 0 | 0 |
| rgb | test | STUDY vs SCHOOL | 15 | 0.500 | 0.000 | 0 | 1 |
| rgb | test | BOOK vs STUDY | 7 | 0.000 | 0.500 | 1 | 1 |
| rgb | test | DRINK vs WATER | 8 | 0.000 | 0.250 | 0 | 0 |
| rgb | test | STUDENT vs FAMILY | 13 | 0.000 | 0.333 | 0 | 0 |
| rgb | val | STUDY vs SCHOOL | 15 | 0.250 | 0.000 | 0 | 0 |
| rgb | val | BOOK vs STUDY | 7 | 0.333 | 0.250 | 0 | 0 |
| rgb | val | DRINK vs WATER | 8 | 0.250 | 0.000 | 0 | 0 |
| rgb | val | STUDENT vs FAMILY | 13 | 0.000 | 0.333 | 0 | 0 |

## Notable Misclassifications

- `fusion` / `test` / `WLASL_BOOK_07069`: `BOOK` -> `HELP` (true=0.1654, pred=0.3803)
- `fusion` / `test` / `WLASL_BOOK_70266`: `BOOK` -> `STUDY` (true=0.0025, pred=0.4106)
- `fusion` / `test` / `WLASL_DRINK_17728`: `DRINK` -> `FATHER` (true=0.2053, pred=0.6425)
- `fusion` / `test` / `WLASL_DRINK_65540`: `DRINK` -> `MOTHER` (true=0.1848, pred=0.3868)
- `fusion` / `test` / `WLASL_SCHOOL_49595`: `SCHOOL` -> `STUDY` (true=0.0459, pred=0.7611)
- `fusion` / `test` / `WLASL_STUDENT_55345`: `STUDENT` -> `LEARN` (true=0.0928, pred=0.7497)
- `fusion` / `test` / `WLASL_STUDENT_55346`: `STUDENT` -> `LEARN` (true=0.0908, pred=0.8661)
- `fusion` / `test` / `WLASL_WATER_62479`: `WATER` -> `EAT` (true=0.1345, pred=0.5930)
- `fusion` / `test` / `WLASL_WATER_62508`: `WATER` -> `EAT` (true=0.0750, pred=0.4710)
- `fusion` / `test` / `ASLLVD_BU_BOOK_Liz_4025`: `BOOK` -> `WORK` (true=0.1415, pred=0.3871)
- `fusion` / `test` / `ASLLVD_BU_DRINK_Lana_736`: `DRINK` -> `FAMILY` (true=0.0376, pred=0.3683)
- `fusion` / `test` / `ASLLVD_BU_DRINK_Liz_15151`: `DRINK` -> `GO` (true=0.0432, pred=0.3375)
- `fusion` / `test` / `ASLLVD_BU_FAMILY_Naomi_873`: `FAMILY` -> `DRINK` (true=0.0498, pred=0.3446)
- `fusion` / `test` / `ASLLVD_BU_SCHOOL_Brady_2194`: `SCHOOL` -> `BOOK` (true=0.0097, pred=0.3557)
- `fusion` / `test` / `ASLLVD_BU_STUDY_Brady_16364`: `STUDY` -> `BOOK` (true=0.0441, pred=0.5656)
- `fusion` / `test` / `ASLLVD_BU_WATER_Dana_2819`: `WATER` -> `GIVE` (true=0.0365, pred=0.3946)
- `fusion` / `test` / `HF21_STUDENT_5435970536494448-STUDENT`: `STUDENT` -> `LEARN` (true=0.1392, pred=0.7368)
- `fusion` / `test` / `HF21_STUDY_5456272054556495-STUDY`: `STUDY` -> `SCHOOL` (true=0.1805, pred=0.2641)
- `fusion` / `test` / `Core6_SCHOOL_4173145279866881-SCHOOL`: `SCHOOL` -> `WANT` (true=0.1049, pred=0.2803)
- `fusion` / `test` / `Core6_SCHOOL_45776844159035135-SCHOOL`: `SCHOOL` -> `WANT` (true=0.0743, pred=0.3005)
- `fusion` / `test` / `Core6_SCHOOL_5739505297385641-SCHOOL`: `SCHOOL` -> `WANT` (true=0.2738, pred=0.3607)
- `fusion` / `test` / `Core6_SCHOOL_7977130285572864-SCHOOL`: `SCHOOL` -> `FAMILY` (true=0.2107, pred=0.4452)
- `fusion` / `test` / `Core6_SCHOOL_school_video_2`: `SCHOOL` -> `PLEASE` (true=0.0983, pred=0.1274)
- `fusion` / `test` / `Core6_SCHOOL_school_video_9`: `SCHOOL` -> `TEACHER` (true=0.0187, pred=0.5145)
