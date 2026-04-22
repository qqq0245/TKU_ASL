"""Generate pair-specific augmentation manifests for s3_016-s3_020 experiments.

Base = s3_011 expanded manifest (86 rows, all 9 classes)
Extras added per pair, following the same column format.
"""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
SEQ_BASE = ROOT / "outputs" / "sequences" / "core9_stage3_wlasl" / "aug_train"

BASE_MANIFEST = REPORTS / "core9_stage3_wlasl_aug_training_manifest_expanded.csv"

# Extra samples to add (matching existing pair-expanded format)
EXTRAS = [
    {
        "sample_id": "learn__c09__wlasl__32598__fullvideo",
        "gloss": "LEARN", "class_index_19": "9", "class_index_9": "5",
        "experiment_split": "aug_train",
        "sequence_output_path": str(SEQ_BASE / "LEARN" / "learn__c09__wlasl__32598__fullvideo.npz"),
        "sequence_length": "96", "frame_count_original": "57", "frame_count_used": "57",
        "qa_pass": "yes", "review_flag": "yes",
        "review_reason": "stage3_pair_specific_augmentation",
        "split_caveat_gloss": "yes", "short_sequence_flag": "yes",
        "training_prep_status": "stage3_pair_aug_ready",
        "training_prep_note": "pair_specific_aug;source=wlasl;not_for_formal_benchmark",
        "manual_review_status": "stage3_auto_selected",
        "manual_keep_decision": "keep", "exclude_from_train": "no",
        "manual_review_note": "video_id=32598;source=wlasl;pair_specific=yes",
    },
    {
        "sample_id": "learn__c09__wlasl__70205__fullvideo",
        "gloss": "LEARN", "class_index_19": "9", "class_index_9": "5",
        "experiment_split": "aug_train",
        "sequence_output_path": str(SEQ_BASE / "LEARN" / "learn__c09__wlasl__70205__fullvideo.npz"),
        "sequence_length": "96", "frame_count_original": "117", "frame_count_used": "96",
        "qa_pass": "yes", "review_flag": "yes",
        "review_reason": "stage3_pair_specific_augmentation",
        "split_caveat_gloss": "yes", "short_sequence_flag": "no",
        "training_prep_status": "stage3_pair_aug_ready",
        "training_prep_note": "pair_specific_aug;source=wlasl;not_for_formal_benchmark",
        "manual_review_status": "stage3_auto_selected",
        "manual_keep_decision": "keep", "exclude_from_train": "no",
        "manual_review_note": "video_id=70205;source=wlasl;pair_specific=yes",
    },
    {
        "sample_id": "work__c11__wlasl__63769__fullvideo",
        "gloss": "WORK", "class_index_19": "11", "class_index_9": "7",
        "experiment_split": "aug_train",
        "sequence_output_path": str(SEQ_BASE / "WORK" / "work__c11__wlasl__63769__fullvideo.npz"),
        "sequence_length": "96", "frame_count_original": "50", "frame_count_used": "50",
        "qa_pass": "yes", "review_flag": "yes",
        "review_reason": "stage3_pair_specific_augmentation",
        "split_caveat_gloss": "yes", "short_sequence_flag": "yes",
        "training_prep_status": "stage3_pair_aug_ready",
        "training_prep_note": "pair_specific_aug;source=wlasl;not_for_formal_benchmark",
        "manual_review_status": "stage3_auto_selected",
        "manual_keep_decision": "keep", "exclude_from_train": "no",
        "manual_review_note": "video_id=63769;source=wlasl;pair_specific=yes",
    },
    {
        "sample_id": "want__c06__wlasl__62241__fullvideo",
        "gloss": "WANT", "class_index_19": "6", "class_index_9": "3",
        "experiment_split": "aug_train",
        "sequence_output_path": str(SEQ_BASE / "WANT" / "want__c06__wlasl__62241__fullvideo.npz"),
        "sequence_length": "96", "frame_count_original": "50", "frame_count_used": "50",
        "qa_pass": "yes", "review_flag": "yes",
        "review_reason": "stage3_pair_specific_augmentation",
        "split_caveat_gloss": "yes", "short_sequence_flag": "yes",
        "training_prep_status": "stage3_pair_aug_ready",
        "training_prep_note": "pair_specific_aug;source=wlasl;not_for_formal_benchmark",
        "manual_review_status": "stage3_auto_selected",
        "manual_keep_decision": "keep", "exclude_from_train": "no",
        "manual_review_note": "video_id=62241;source=wlasl;pair_specific=yes",
    },
    {
        "sample_id": "go__c07__wlasl__24857__fullvideo",
        "gloss": "GO", "class_index_19": "7", "class_index_9": "4",
        "experiment_split": "aug_train",
        "sequence_output_path": str(SEQ_BASE / "GO" / "go__c07__wlasl__24857__fullvideo.npz"),
        "sequence_length": "96", "frame_count_original": "40", "frame_count_used": "40",
        "qa_pass": "yes", "review_flag": "yes",
        "review_reason": "stage3_pair_specific_augmentation",
        "split_caveat_gloss": "yes", "short_sequence_flag": "yes",
        "training_prep_status": "stage3_pair_aug_ready",
        "training_prep_note": "pair_specific_aug;source=wlasl;not_for_formal_benchmark",
        "manual_review_status": "stage3_auto_selected",
        "manual_keep_decision": "keep", "exclude_from_train": "no",
        "manual_review_note": "video_id=24857;source=wlasl;pair_specific=yes",
    },
    {
        "sample_id": "study__c10__wlasl__55356__fullvideo",
        "gloss": "STUDY", "class_index_19": "10", "class_index_9": "6",
        "experiment_split": "aug_train",
        "sequence_output_path": str(SEQ_BASE / "STUDY" / "study__c10__wlasl__55356__fullvideo.npz"),
        "sequence_length": "96", "frame_count_original": "47", "frame_count_used": "47",
        "qa_pass": "yes", "review_flag": "yes",
        "review_reason": "stage3_pair_specific_augmentation",
        "split_caveat_gloss": "yes", "short_sequence_flag": "yes",
        "training_prep_status": "stage3_pair_aug_ready",
        "training_prep_note": "pair_specific_aug;source=wlasl;not_for_formal_benchmark",
        "manual_review_status": "stage3_auto_selected",
        "manual_keep_decision": "keep", "exclude_from_train": "no",
        "manual_review_note": "video_id=55356;source=wlasl;pair_specific=yes",
    },
]

# Map extras by gloss for easy selection
EXTRAS_BY_GLOSS: dict[str, list[dict]] = {}
for e in EXTRAS:
    EXTRAS_BY_GLOSS.setdefault(e["gloss"], []).append(e)

# Manifest configs: (output_name, list of gloss to add extras for)
MANIFESTS = [
    ("stage3_pair_aug_manifest_learn_work.csv", ["LEARN", "WORK"]),
    ("stage3_pair_aug_manifest_want_go.csv", ["WANT", "GO"]),
    ("stage3_pair_aug_manifest_study_work.csv", ["STUDY", "WORK"]),
    ("stage3_pair_aug_manifest_combined.csv", ["LEARN", "WORK", "WANT", "GO", "STUDY"]),
]


def main():
    # Read base manifest
    with open(BASE_MANIFEST, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        base_rows = list(reader)
    print(f"Base manifest: {len(base_rows)} rows, {len(fieldnames)} columns")

    base_ids = {r["sample_id"] for r in base_rows}

    for out_name, gloss_list in MANIFESTS:
        extras_to_add = []
        for g in gloss_list:
            for e in EXTRAS_BY_GLOSS.get(g, []):
                if e["sample_id"] not in base_ids:
                    extras_to_add.append(e)

        # Deduplicate (WORK appears in both learn_work and study_work)
        seen = set()
        deduped = []
        for e in extras_to_add:
            if e["sample_id"] not in seen:
                seen.add(e["sample_id"])
                deduped.append(e)

        out_rows = base_rows + deduped
        out_path = REPORTS / out_name
        with open(out_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(out_rows)

        # Count effective (excl T/S)
        eff = sum(1 for r in out_rows if r["gloss"] not in ("TEACHER", "STUDENT"))
        print(f"{out_name}: {len(out_rows)} total ({eff} effective excl T/S), +{len(deduped)} extras")

        # Show per-class breakdown for target classes
        from collections import Counter
        cls_counts = Counter(r["gloss"] for r in out_rows)
        target_classes = set(gloss_list)
        for g in sorted(target_classes):
            print(f"  {g}: {cls_counts[g]}")

    print("\nDone. All manifests written to reports/")


if __name__ == "__main__":
    main()
