"""
Enhanced Model for Confusion Repair (WP5)
==========================================
Same architecture family as Core9 strategy reset models, but accepts
variable input feature dimensions from feature_transform.py.

These models are used for training experiments with enhanced features
(velocity, wrist-relative, torso-relative, etc.).
"""
from __future__ import annotations

import torch
import torch.nn as nn


class Core9EnhancedBiGRU(nn.Module):
    """BiGRU with last-hidden-state pooling, variable input features."""

    def __init__(self, input_dim: int, hidden_dim: int = 128, num_classes: int = 9, dropout: float = 0.1):
        super().__init__()
        self.input_dim = input_dim
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        fused_dim = hidden_dim * 2
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(fused_dim, fused_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fused_dim, num_classes),
        )

    def forward(self, x: torch.Tensor, temporal_mask: torch.Tensor) -> torch.Tensor:
        # x: (batch, T, feature_dim) - already flattened from dataset
        lengths = temporal_mask.sum(dim=1).clamp_min(1).to(dtype=torch.int64, device="cpu")
        packed = nn.utils.rnn.pack_padded_sequence(
            x, lengths=lengths, batch_first=True, enforce_sorted=False,
        )
        _, hidden = self.gru(packed)
        forward_h = hidden[-2]
        backward_h = hidden[-1]
        final = torch.cat([forward_h, backward_h], dim=1)
        return self.classifier(final)


class Core9EnhancedBiGRUMeanPool(nn.Module):
    """BiGRU with mean pooling, variable input features."""

    def __init__(self, input_dim: int, hidden_dim: int = 128, num_classes: int = 9, dropout: float = 0.1):
        super().__init__()
        self.input_dim = input_dim
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        fused_dim = hidden_dim * 2
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(fused_dim, fused_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fused_dim, num_classes),
        )

    def forward(self, x: torch.Tensor, temporal_mask: torch.Tensor) -> torch.Tensor:
        lengths = temporal_mask.sum(dim=1).clamp_min(1).to(dtype=torch.int64, device="cpu")
        packed = nn.utils.rnn.pack_padded_sequence(
            x, lengths=lengths, batch_first=True, enforce_sorted=False,
        )
        packed_output, _ = self.gru(packed)
        output, _ = nn.utils.rnn.pad_packed_sequence(
            packed_output, batch_first=True, total_length=x.shape[1],
        )
        mask = temporal_mask.unsqueeze(-1).to(dtype=output.dtype, device=output.device)
        pooled = (output * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
        return self.classifier(pooled)


class Core9EnhancedBiGRUAttnPool(nn.Module):
    """BiGRU with attention pooling, variable input features."""

    def __init__(self, input_dim: int, hidden_dim: int = 128, num_classes: int = 9, dropout: float = 0.1):
        super().__init__()
        self.input_dim = input_dim
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        fused_dim = hidden_dim * 2
        self.attention = nn.Sequential(
            nn.Linear(fused_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(fused_dim, fused_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fused_dim, num_classes),
        )

    def forward(self, x: torch.Tensor, temporal_mask: torch.Tensor) -> torch.Tensor:
        lengths = temporal_mask.sum(dim=1).clamp_min(1).to(dtype=torch.int64, device="cpu")
        packed = nn.utils.rnn.pack_padded_sequence(
            x, lengths=lengths, batch_first=True, enforce_sorted=False,
        )
        packed_output, _ = self.gru(packed)
        output, _ = nn.utils.rnn.pad_packed_sequence(
            packed_output, batch_first=True, total_length=x.shape[1],
        )
        scores = self.attention(output).squeeze(-1)
        scores = scores.masked_fill(temporal_mask == 0, torch.finfo(scores.dtype).min)
        attn = torch.softmax(scores, dim=1).unsqueeze(-1)
        pooled = (output * attn).sum(dim=1)
        return self.classifier(pooled)
