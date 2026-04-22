from __future__ import annotations

import torch
import torch.nn as nn


SEQUENCE_FEATURES = 75 * 4


class Core9GRUStrategyReset(nn.Module):
    def __init__(self, hidden_dim: int = 128, num_classes: int = 9, dropout: float = 0.1):
        super().__init__()
        self.gru = nn.GRU(
            input_size=SEQUENCE_FEATURES,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
        )
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor, temporal_mask: torch.Tensor) -> torch.Tensor:
        batch_size, time_steps, num_points, num_features = x.shape
        x = x.reshape(batch_size, time_steps, num_points * num_features)
        lengths = temporal_mask.sum(dim=1).clamp_min(1).to(dtype=torch.int64, device="cpu")
        packed = nn.utils.rnn.pack_padded_sequence(
            x,
            lengths=lengths,
            batch_first=True,
            enforce_sorted=False,
        )
        _, hidden = self.gru(packed)
        final_hidden = hidden[-1]
        return self.classifier(final_hidden)


class Core9BiGRUStrategyReset(nn.Module):
    def __init__(self, hidden_dim: int = 128, num_classes: int = 9, dropout: float = 0.1):
        super().__init__()
        self.gru = nn.GRU(
            input_size=SEQUENCE_FEATURES,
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
        batch_size, time_steps, num_points, num_features = x.shape
        x = x.reshape(batch_size, time_steps, num_points * num_features)
        lengths = temporal_mask.sum(dim=1).clamp_min(1).to(dtype=torch.int64, device="cpu")
        packed = nn.utils.rnn.pack_padded_sequence(
            x,
            lengths=lengths,
            batch_first=True,
            enforce_sorted=False,
        )
        _, hidden = self.gru(packed)
        forward_hidden = hidden[-2]
        backward_hidden = hidden[-1]
        final_hidden = torch.cat([forward_hidden, backward_hidden], dim=1)
        return self.classifier(final_hidden)


class Core9BiGRUMeanPoolStrategyReset(nn.Module):
    def __init__(self, hidden_dim: int = 128, num_classes: int = 9, dropout: float = 0.1):
        super().__init__()
        self.gru = nn.GRU(
            input_size=SEQUENCE_FEATURES,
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
        batch_size, time_steps, num_points, num_features = x.shape
        x = x.reshape(batch_size, time_steps, num_points * num_features)
        lengths = temporal_mask.sum(dim=1).clamp_min(1).to(dtype=torch.int64, device="cpu")
        packed = nn.utils.rnn.pack_padded_sequence(
            x,
            lengths=lengths,
            batch_first=True,
            enforce_sorted=False,
        )
        packed_output, _ = self.gru(packed)
        output, _ = nn.utils.rnn.pad_packed_sequence(
            packed_output,
            batch_first=True,
            total_length=time_steps,
        )
        mask = temporal_mask.unsqueeze(-1).to(dtype=output.dtype, device=output.device)
        pooled = (output * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
        return self.classifier(pooled)


class Core9BiGRUAttentionPoolStrategyReset(nn.Module):
    def __init__(self, hidden_dim: int = 128, num_classes: int = 9, dropout: float = 0.1):
        super().__init__()
        self.gru = nn.GRU(
            input_size=SEQUENCE_FEATURES,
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
        batch_size, time_steps, num_points, num_features = x.shape
        x = x.reshape(batch_size, time_steps, num_points * num_features)
        lengths = temporal_mask.sum(dim=1).clamp_min(1).to(dtype=torch.int64, device="cpu")
        packed = nn.utils.rnn.pack_padded_sequence(
            x,
            lengths=lengths,
            batch_first=True,
            enforce_sorted=False,
        )
        packed_output, _ = self.gru(packed)
        output, _ = nn.utils.rnn.pad_packed_sequence(
            packed_output,
            batch_first=True,
            total_length=time_steps,
        )
        scores = self.attention(output).squeeze(-1)
        scores = scores.masked_fill(temporal_mask == 0, torch.finfo(scores.dtype).min)
        attn = torch.softmax(scores, dim=1).unsqueeze(-1)
        pooled = (output * attn).sum(dim=1)
        return self.classifier(pooled)


class Core9BiGRUMeanMaxPoolStrategyReset(nn.Module):
    def __init__(self, hidden_dim: int = 128, num_classes: int = 9, dropout: float = 0.1):
        super().__init__()
        self.gru = nn.GRU(
            input_size=SEQUENCE_FEATURES,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        fused_dim = hidden_dim * 4
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(fused_dim, fused_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fused_dim, num_classes),
        )

    def forward(self, x: torch.Tensor, temporal_mask: torch.Tensor) -> torch.Tensor:
        batch_size, time_steps, num_points, num_features = x.shape
        x = x.reshape(batch_size, time_steps, num_points * num_features)
        lengths = temporal_mask.sum(dim=1).clamp_min(1).to(dtype=torch.int64, device="cpu")
        packed = nn.utils.rnn.pack_padded_sequence(
            x,
            lengths=lengths,
            batch_first=True,
            enforce_sorted=False,
        )
        packed_output, _ = self.gru(packed)
        output, _ = nn.utils.rnn.pad_packed_sequence(
            packed_output,
            batch_first=True,
            total_length=time_steps,
        )
        mask = temporal_mask.unsqueeze(-1).to(dtype=output.dtype, device=output.device)
        mean_pooled = (output * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
        masked_output = output.masked_fill(mask == 0, torch.finfo(output.dtype).min)
        max_pooled = masked_output.max(dim=1).values
        pooled = torch.cat([mean_pooled, max_pooled], dim=1)
        return self.classifier(pooled)
