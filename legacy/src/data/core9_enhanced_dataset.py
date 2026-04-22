"""
Enhanced Dataset (WP5)
======================
Wraps Core9SequenceDataset with on-the-fly feature transforms.
Applies FeatureTransformConfig to raw 96×75×4 sequences.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from data.core9_sequence_dataset import Core9SequenceDataset
from data.feature_transform import FeatureTransformConfig, apply_transforms


class Core9EnhancedDataset(Dataset):
    """
    Loads the standard Core9 dataset and applies feature transforms.
    Returns (T, feature_dim) tensors instead of (T, 75, 4).
    """

    def __init__(
        self,
        manifest_path: Path,
        split: str | None = None,
        include_excluded: bool = False,
        transform_config: FeatureTransformConfig | None = None,
    ):
        self._base = Core9SequenceDataset(
            manifest_path=manifest_path,
            split=split,
            include_excluded=include_excluded,
        )
        self._config = transform_config or FeatureTransformConfig()
        self.feature_dim = self._config.compute_feature_dim()

    def __len__(self) -> int:
        return len(self._base)

    def __getitem__(self, index: int) -> dict[str, object]:
        item = self._base[index]
        x = item["x"]  # Tensor (96, 75, 4)
        mask = item["temporal_mask"]  # Tensor (96,)

        # Apply transforms
        x_np = x.numpy()
        mask_np = mask.numpy()
        enhanced, feat_dim = apply_transforms(x_np, mask_np, self._config)

        # Replace x with enhanced features
        item["x"] = torch.from_numpy(enhanced)  # (96, feat_dim)
        return item


def enhanced_collate(batch: list[dict]) -> dict:
    """
    Collate function for enhanced dataset.
    Unlike core9_sequence_collate which expects (B, T, 75, 4),
    this expects (B, T, feature_dim).
    """
    keys = batch[0].keys()
    result: dict = {}
    for key in keys:
        values = [item[key] for item in batch]
        if isinstance(values[0], torch.Tensor):
            result[key] = torch.stack(values)
        elif isinstance(values[0], (int, float)):
            result[key] = torch.tensor(values)
        else:
            result[key] = values
    return result
