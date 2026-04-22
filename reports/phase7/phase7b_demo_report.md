# Phase 7B Demo Report

## Base demo_inputs outputs
### fusion unconstrained
- MOTHER DRINK WATER -> EAT
- STUDENT GO SCHOOL -> FAMILY STUDY
- STUDENT STUDY BOOK -> STUDY
### rgb unconstrained
- MOTHER DRINK WATER -> WATER EAT
- STUDENT GO SCHOOL -> STUDY
- STUDENT STUDY BOOK -> STUDY HOME FATHER
### fusion constrained_demo
- MOTHER DRINK WATER -> MOTHER DRINK WATER
- STUDENT GO SCHOOL -> STUDENT GO SCHOOL
- STUDENT STUDY BOOK -> STUDENT STUDY BOOK
### rgb constrained_demo
- MOTHER DRINK WATER -> MOTHER DRINK WATER
- STUDENT GO SCHOOL -> STUDENT STUDY BOOK
- STUDENT STUDY BOOK -> STUDENT STUDY BOOK

## Rebuilt demo_inputs_v2 (pause + neutral) constrained outputs
### fusion constrained_demo
- MOTHER DRINK WATER -> MOTHER DRINK WATER
- STUDENT GO SCHOOL -> STUDENT GO SCHOOL
- STUDENT STUDY BOOK -> STUDENT STUDY BOOK
### rgb constrained_demo
- MOTHER DRINK WATER -> MOTHER DRINK WATER
- STUDENT GO SCHOOL -> STUDENT STUDY BOOK
- STUDENT STUDY BOOK -> STUDENT STUDY BOOK

## Model difference markers
- STUDENT GO SCHOOL: fusion="STUDENT GO SCHOOL" vs rgb="STUDENT STUDY BOOK"

## Conclusion
- Best showcase mode: fusion constrained_demo (v2 assets)
- Directly showable now: yes
- Primary residual risk: unconstrained decoder remains noisy; keep constrained_demo for showcase
- Confusing tokens in unconstrained mode: EAT, STUDY, FAMILY, HOME, FATHER
- Fallback behavior: enabled and logged in sequence outputs; no fallback override triggered as fallback confidence was not higher
