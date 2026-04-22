from __future__ import annotations

import torch


def _flag_to_tensor(values: list[str]) -> torch.Tensor:
    return torch.tensor([1 if value == "yes" else 0 for value in values], dtype=torch.uint8)


def core9_sequence_collate(batch: list[dict[str, object]]) -> dict[str, object]:
    if not batch:
        raise ValueError("empty batch is not allowed")

    return {
        "x": torch.stack([item["x"] for item in batch], dim=0),
        "temporal_mask": torch.stack([item["temporal_mask"] for item in batch], dim=0),
        "y": torch.stack([item["y"] for item in batch], dim=0),
        "y_core19": torch.stack([item["y_core19"] for item in batch], dim=0),
        "frame_indices": torch.stack([item["frame_indices"] for item in batch], dim=0),
        "sample_id": [item["sample_id"] for item in batch],
        "gloss": [item["gloss"] for item in batch],
        "review_flag": _flag_to_tensor([item["review_flag"] for item in batch]),
        "split_caveat_gloss": _flag_to_tensor([item["split_caveat_gloss"] for item in batch]),
        "manual_review_status": [item["manual_review_status"] for item in batch],
        "manual_keep_decision": [item["manual_keep_decision"] for item in batch],
        "training_prep_status": [item["training_prep_status"] for item in batch],
        "training_prep_note": [item["training_prep_note"] for item in batch],
        "sequence_output_path": [item["sequence_output_path"] for item in batch],
        "frame_count_original": torch.tensor([item["frame_count_original"] for item in batch], dtype=torch.long),
        "frame_count_used": torch.tensor([item["frame_count_used"] for item in batch], dtype=torch.long),
        "experiment_split": [item["experiment_split"] for item in batch],
    }
