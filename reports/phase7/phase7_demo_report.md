# Phase 7 Demo Report

## Fusion Outputs (3 Sentences)
- STUDENT GO SCHOOL -> FAMILY STUDY
- STUDENT STUDY BOOK -> STUDY
- MOTHER DRINK WATER -> EAT

## RGB Comparison Outputs
- STUDENT GO SCHOOL -> STUDY
- STUDENT STUDY BOOK -> <EMPTY>
- MOTHER DRINK WATER -> WATER EAT

## Stability and Differences
- Most stable sentence (current heuristic run): STUDENT STUDY BOOK
- Fusion/RGB different outputs on same video: 3/3
- Model output differences:
- sentence1_STUDENT_GO_SCHOOL.mp4: fusion="FAMILY STUDY" vs rgb="STUDY"
- sentence2_STUDENT_STUDY_BOOK.mp4: fusion="STUDY" vs rgb=""
- sentence3_MOTHER_DRINK_WATER.mp4: fusion="EAT" vs rgb="WATER EAT"

## Confusion Pattern
- Most frequently predicted confusing tokens (window-level): STUDY, EAT, FAMILY, WATER

## Demo Readiness
- Directly showable now: no
- Priority tuning knobs: window size, stride, smoothing window, confidence threshold
- Recommended order: 1) increase window_size to 40-48, 2) increase smoothing_window to 5, 3) lower confidence threshold to 0.24-0.28, 4) reduce stride to 6 for finer boundaries
