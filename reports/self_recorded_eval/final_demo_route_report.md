# Final Demo Route Report

## Primary Path
- Formal showcase uses constrained_demo decoding with final29 checkpoints.
- Global primary path: fusion primary + rgb fallback.
- Sentence-level override: MOTHER DRINK WATER uses rgb primary due to repeated fusion confusion into STUDENT GO SCHOOL.

## Fusion vs RGB Usage
- Use fusion first for STUDENT GO SCHOOL and STUDENT STUDY BOOK.
- Use rgb first for MOTHER DRINK WATER, fusion only as secondary check.
- Keep fallback gate confidence-based and uncertainty-based, not manual trial-and-error.

## LLM Policy
- Recommended for formal showcase: disable blocking LLM rewrite.
- Treat LLM as optional post-processing only; it must not block or override primary vision decision.
