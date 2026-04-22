"""Stage 2 model wrappers: backbone + embedding + optional margin head."""
from __future__ import annotations

import torch
import torch.nn as nn

from src.training.core9_strategy_reset_model import (
    Core9BiGRUAttentionPoolStrategyReset,
    Core9BiGRUMeanMaxPoolStrategyReset,
    Core9BiGRUMeanPoolStrategyReset,
    Core9BiGRUStrategyReset,
    Core9GRUStrategyReset,
    SEQUENCE_FEATURES,
)
from src.training.core9_stage2_heads import ArcFaceHead, CosFaceHead


def _build_backbone(model_family: str, hidden_dim: int, dropout: float) -> nn.Module:
    """Build a backbone model (without the classifier head)."""
    families = {
        "gru": Core9GRUStrategyReset,
        "bigru": Core9BiGRUStrategyReset,
        "bigru_meanpool": Core9BiGRUMeanPoolStrategyReset,
        "bigru_attnpool": Core9BiGRUAttentionPoolStrategyReset,
        "bigru_meanmaxpool": Core9BiGRUMeanMaxPoolStrategyReset,
    }
    cls = families.get(model_family)
    if cls is None:
        raise ValueError(f"Unknown model_family: {model_family}")
    return cls(hidden_dim=hidden_dim, num_classes=9, dropout=dropout)


class Stage2EmbeddingModel(nn.Module):
    """Wraps a GRU backbone to extract embeddings, then applies either a standard
    classifier or an ArcFace/CosFace margin head.
    
    The backbone is a full strategy_reset model. We intercept the embedding
    (output of the GRU + pooling) before the classification head.
    """

    def __init__(
        self,
        model_family: str = "bigru_attnpool",
        hidden_dim: int = 128,
        num_classes: int = 9,
        dropout: float = 0.1,
        head_type: str = "linear",  # "linear" | "arcface" | "cosface"
        margin: float = 0.3,
        scale: float = 30.0,
    ):
        super().__init__()
        self.model_family = model_family
        self.hidden_dim = hidden_dim
        self.head_type = head_type

        # Build backbone
        self._backbone = _build_backbone(model_family, hidden_dim, dropout)

        # Determine embedding dim from backbone
        if model_family == "bigru_meanmaxpool":
            self.embedding_dim = hidden_dim * 4  # 2 directions * 2 (mean+max)
        elif model_family in ("bigru", "bigru_meanpool", "bigru_attnpool"):
            self.embedding_dim = hidden_dim * 2  # bidirectional
        else:
            self.embedding_dim = hidden_dim

        # Replace the backbone's classifier with identity - we'll use our own head
        # We need to extract embedding from the backbone's forward pass
        # Instead, we'll re-implement the forward to get embedding

        # Build head
        if head_type == "arcface":
            self.head = ArcFaceHead(self.embedding_dim, num_classes, margin=margin, scale=scale)
        elif head_type == "cosface":
            self.head = CosFaceHead(self.embedding_dim, num_classes, margin=margin, scale=scale)
        else:
            # Standard linear - reuse backbone's classifier
            self.head = None  # use backbone's own classifier

    def _get_embedding(self, x: torch.Tensor, temporal_mask: torch.Tensor) -> torch.Tensor:
        """Extract embedding from backbone (before classifier)."""
        B, T, J, C = x.shape
        x_flat = x.reshape(B, T, J * C)

        # Pack sequences
        lengths = temporal_mask.sum(dim=1).long().cpu()
        lengths = lengths.clamp(min=1)

        packed = nn.utils.rnn.pack_padded_sequence(
            x_flat, lengths, batch_first=True, enforce_sorted=False
        )
        
        backbone = self._backbone
        packed_out, hidden = backbone.gru(packed)

        if self.model_family == "gru":
            # Last hidden state
            embedding = hidden[-1]
        elif self.model_family == "bigru":
            # Concat forward and backward final hidden
            embedding = torch.cat([hidden[-2], hidden[-1]], dim=1)
        elif self.model_family == "bigru_meanpool":
            output, _ = nn.utils.rnn.pad_packed_sequence(packed_out, batch_first=True)
            mask_expanded = temporal_mask[:, :output.shape[1]].unsqueeze(-1).float()
            masked_out = output * mask_expanded
            sum_out = masked_out.sum(dim=1)
            count = mask_expanded.sum(dim=1).clamp(min=1)
            embedding = sum_out / count
        elif self.model_family == "bigru_attnpool":
            output, _ = nn.utils.rnn.pad_packed_sequence(packed_out, batch_first=True)
            attn_weights = backbone.attention(output).squeeze(-1)
            attn_weights = attn_weights.masked_fill(
                ~temporal_mask[:, :output.shape[1]].bool(), float("-inf")
            )
            attn_weights = torch.softmax(attn_weights, dim=1).unsqueeze(-1)
            embedding = (output * attn_weights).sum(dim=1)
        elif self.model_family == "bigru_meanmaxpool":
            output, _ = nn.utils.rnn.pad_packed_sequence(packed_out, batch_first=True)
            mask_expanded = temporal_mask[:, :output.shape[1]].unsqueeze(-1).float()
            masked_out = output * mask_expanded
            sum_out = masked_out.sum(dim=1)
            count = mask_expanded.sum(dim=1).clamp(min=1)
            mean_pool = sum_out / count
            masked_out_neg_inf = output.masked_fill(
                ~temporal_mask[:, :output.shape[1]].unsqueeze(-1).bool(), float("-inf")
            )
            max_pool, _ = masked_out_neg_inf.max(dim=1)
            embedding = torch.cat([mean_pool, max_pool], dim=1)
        else:
            raise ValueError(f"Unknown model_family: {self.model_family}")

        return embedding

    def forward(
        self,
        x: torch.Tensor,
        temporal_mask: torch.Tensor,
        labels: torch.Tensor | None = None,
    ) -> torch.Tensor:
        embedding = self._get_embedding(x, temporal_mask)

        if self.head is not None:
            # ArcFace / CosFace head
            return self.head(embedding, labels)
        else:
            # Use backbone's classifier
            return self._backbone.classifier(embedding)

    def get_embedding(self, x: torch.Tensor, temporal_mask: torch.Tensor) -> torch.Tensor:
        """Public method. Returns L2-normalized embedding."""
        emb = self._get_embedding(x, temporal_mask)
        return nn.functional.normalize(emb, p=2, dim=1)

    def load_backbone_weights(self, checkpoint_path: str, device: torch.device) -> None:
        """Load weights from a strategy_reset checkpoint into the backbone."""
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
        state = ckpt.get("model_state_dict", ckpt)
        # The backbone model's state dict keys should match
        missing, unexpected = self._backbone.load_state_dict(state, strict=False)
        if missing:
            print(f"  [warn] Missing keys when loading backbone: {missing}")
        if unexpected:
            print(f"  [warn] Unexpected keys when loading backbone: {unexpected}")
