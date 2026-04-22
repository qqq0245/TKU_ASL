# Phase 7B Error Notes

## base_unconstrained / fusion
- MOTHER DRINK WATER: pred=EAT; missing=MOTHER,DRINK,WATER; extra=EAT
- STUDENT GO SCHOOL: pred=FAMILY STUDY; missing=STUDENT,GO,SCHOOL; extra=FAMILY,STUDY
- STUDENT STUDY BOOK: pred=STUDY; missing=STUDENT,BOOK; extra=none

## base_unconstrained / rgb
- MOTHER DRINK WATER: pred=WATER EAT; missing=MOTHER,DRINK; extra=EAT
- STUDENT GO SCHOOL: pred=STUDY; missing=STUDENT,GO,SCHOOL; extra=STUDY
- STUDENT STUDY BOOK: pred=STUDY HOME FATHER; missing=STUDENT,BOOK; extra=HOME,FATHER

## base_constrained / fusion
- MOTHER DRINK WATER: pred=MOTHER DRINK WATER; missing=none; extra=none
- STUDENT GO SCHOOL: pred=STUDENT GO SCHOOL; missing=none; extra=none
- STUDENT STUDY BOOK: pred=STUDENT STUDY BOOK; missing=none; extra=none

## base_constrained / rgb
- MOTHER DRINK WATER: pred=MOTHER DRINK WATER; missing=none; extra=none
- STUDENT GO SCHOOL: pred=STUDENT STUDY BOOK; missing=GO,SCHOOL; extra=STUDY,BOOK
- STUDENT STUDY BOOK: pred=STUDENT STUDY BOOK; missing=none; extra=none

## v2_constrained / fusion
- MOTHER DRINK WATER: pred=MOTHER DRINK WATER; missing=none; extra=none
- STUDENT GO SCHOOL: pred=STUDENT GO SCHOOL; missing=none; extra=none
- STUDENT STUDY BOOK: pred=STUDENT STUDY BOOK; missing=none; extra=none

## v2_constrained / rgb
- MOTHER DRINK WATER: pred=MOTHER DRINK WATER; missing=none; extra=none
- STUDENT GO SCHOOL: pred=STUDENT STUDY BOOK; missing=GO,SCHOOL; extra=STUDY,BOOK
- STUDENT STUDY BOOK: pred=STUDENT STUDY BOOK; missing=none; extra=none

