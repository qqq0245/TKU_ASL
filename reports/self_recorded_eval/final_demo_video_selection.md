# Final Demo Video Selection

## Locked Selection

### STUDENT GO SCHOOL
- selected_video: `STUDENT GO SCHOOL_1.mp4`
- backup_video: `STUDENT GO SCHOOL_2.mp4`
- selected_model_path: `checkpoints/final29/fusion/best.pt` (fusion)
- decode_mode: `constrained_demo`
- reason: fusion on original self-recorded set is stable for STUDENT GO SCHOOL (3/3 success)
- confidence_summary: selected final_conf=0.821586; backup final_conf=0.781122
- fallback_needed: conditional

### STUDENT STUDY BOOK
- selected_video: `STUDENT STUDY BOOK_1.mp4`
- backup_video: `STUDENT STUDY BOOK_2.mp4`
- selected_model_path: `checkpoints/final29/fusion/best.pt` (fusion)
- decode_mode: `constrained_demo`
- reason: fusion keeps high confidence on STUDENT STUDY BOOK_1 and _2; _3 is known confusion case
- confidence_summary: selected final_conf=0.822154; backup final_conf=0.763552
- fallback_needed: conditional

### MOTHER DRINK WATER
- selected_video: `MOTHER_DRINK_WATER_4.mp4`
- backup_video: `MOTHER_DRINK_WATER_5.mp4`
- selected_model_path: `checkpoints/final29/rgb/best.pt` (rgb)
- decode_mode: `constrained_demo`
- reason: failed-only reruns show rgb 6/6 success while fusion is 2/6; MDW should use rgb as sentence-level primary
- confidence_summary: selected rgb final_conf=0.712527; backup rgb final_conf=0.683731; same-clip fusion final_conf=0.748025
- fallback_needed: yes

