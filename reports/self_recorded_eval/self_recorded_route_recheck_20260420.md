# Self-recorded Route Recheck

- Date: 2026-04-20
- Scope: revalidate the locked self-recorded formal-demo selection and backups using the current route policy through the active UI/service inference path

## Route Policy Used

- `STUDENT GO SCHOOL` -> `fusion` + `constrained_demo`
- `STUDENT STUDY BOOK` -> `fusion` + `constrained_demo`
- `MOTHER DRINK WATER` -> `rgb` + `constrained_demo`

## Evaluated Clips

### Selected clips

- `STUDENT GO SCHOOL_1.mp4` -> `STUDENT GO SCHOOL`
  - final_conf=`82.1`
  - raw_conf=`34.0`
  - fallback_used=`False`
  - uncertain_segments=`3`
  - run_summary=`demo_outputs/final29_showcase/ui_runs/20260420_142333_519304/run_summary.json`
- `STUDENT STUDY BOOK_1.mp4` -> `STUDENT STUDY BOOK`
  - final_conf=`82.1`
  - raw_conf=`31.9`
  - fallback_used=`False`
  - uncertain_segments=`3`
  - run_summary=`demo_outputs/final29_showcase/ui_runs/20260420_142524_814721/run_summary.json`
- `MOTHER_DRINK_WATER_4.mp4` -> `MOTHER DRINK WATER`
  - final_conf=`71.4`
  - raw_conf=`23.7`
  - fallback_used=`False`
  - uncertain_segments=`3`
  - run_summary=`demo_outputs/final29_showcase/ui_runs/20260420_142709_918746/run_summary.json`

### Backup clips

- `STUDENT GO SCHOOL_2.mp4` -> `STUDENT GO SCHOOL`
  - final_conf=`78.0`
  - raw_conf=`31.4`
  - fallback_used=`False`
  - uncertain_segments=`3`
  - run_summary=`demo_outputs/final29_showcase/ui_runs/20260420_142425_404891/run_summary.json`
- `STUDENT STUDY BOOK_2.mp4` -> `STUDENT STUDY BOOK`
  - final_conf=`76.4`
  - raw_conf=`30.7`
  - fallback_used=`False`
  - uncertain_segments=`5`
  - run_summary=`demo_outputs/final29_showcase/ui_runs/20260420_142616_418951/run_summary.json`
- `MOTHER_DRINK_WATER_5.mp4` -> `MOTHER DRINK WATER`
  - final_conf=`70.2`
  - raw_conf=`22.1`
  - fallback_used=`False`
  - uncertain_segments=`2`
  - run_summary=`demo_outputs/final29_showcase/ui_runs/20260420_142722_711184/run_summary.json`

## Verdict

- selected clips success: `3 / 3`
- backup clips success: `3 / 3`
- sentence groups ready for the formal self-recorded route: `3 / 3`
- current evidence supports the existing locked selection and backup set.
- no additional re-recording is required for the currently selected formal self-recorded route, assuming the route policy remains unchanged.
