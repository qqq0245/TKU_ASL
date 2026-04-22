from __future__ import annotations

import torch
import torch.nn as nn


SEQUENCE_FEATURES = 75 * 4


class Core9PoolingBaseline(nn.Module):
    def __init__(self, hidden_dim: int = 128, num_classes: int = 9, dropout: float = 0.1):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(SEQUENCE_FEATURES, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor, temporal_mask: torch.Tensor) -> torch.Tensor:
        batch_size, time_steps, num_points, num_features = x.shape
        x = x.reshape(batch_size, time_steps, num_points * num_features)
        mask = temporal_mask.float().unsqueeze(-1)
        masked_sum = (x * mask).sum(dim=1)
        denom = mask.sum(dim=1).clamp_min(1.0)
        pooled = masked_sum / denom
        return self.classifier(pooled)
