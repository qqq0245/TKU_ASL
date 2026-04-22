"""Stage 2 classification heads: ArcFace margin, TripletLoss, and embedding extractor."""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class ArcFaceHead(nn.Module):
    """Additive Angular Margin (ArcFace) classification head.
    
    Replaces the standard linear classifier to produce better-separated embeddings.
    Especially useful for reducing confusion between similar classes (TEACHER/STUDENT, LEARN/WORK).
    """

    def __init__(self, embedding_dim: int, num_classes: int, margin: float = 0.3, scale: float = 30.0):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.num_classes = num_classes
        self.margin = margin
        self.scale = scale
        self.weight = nn.Parameter(torch.empty(num_classes, embedding_dim))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor | None = None) -> torch.Tensor:
        # L2 normalize
        normed_emb = F.normalize(embeddings, p=2, dim=1)
        normed_w = F.normalize(self.weight, p=2, dim=1)
        cosine = F.linear(normed_emb, normed_w)  # (B, C)

        if labels is None or not self.training:
            return cosine * self.scale

        # Additive angular margin on target class
        theta = torch.acos(torch.clamp(cosine, -1.0 + 1e-7, 1.0 - 1e-7))
        one_hot = F.one_hot(labels, self.num_classes).float()
        target_theta = theta + self.margin * one_hot
        logits = torch.cos(target_theta) * self.scale
        return logits


class CosFaceHead(nn.Module):
    """Additive Cosine Margin (CosFace) classification head."""

    def __init__(self, embedding_dim: int, num_classes: int, margin: float = 0.25, scale: float = 30.0):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.num_classes = num_classes
        self.margin = margin
        self.scale = scale
        self.weight = nn.Parameter(torch.empty(num_classes, embedding_dim))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor | None = None) -> torch.Tensor:
        normed_emb = F.normalize(embeddings, p=2, dim=1)
        normed_w = F.normalize(self.weight, p=2, dim=1)
        cosine = F.linear(normed_emb, normed_w)

        if labels is None or not self.training:
            return cosine * self.scale

        one_hot = F.one_hot(labels, self.num_classes).float()
        logits = (cosine - self.margin * one_hot) * self.scale
        return logits


class OnlineTripletLoss(nn.Module):
    """Online triplet loss with semi-hard negative mining."""

    def __init__(self, margin: float = 0.3):
        super().__init__()
        self.margin = margin

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        normed = F.normalize(embeddings, p=2, dim=1)
        dist_mat = torch.cdist(normed, normed, p=2)  # (B, B)

        B = labels.shape[0]
        labels_eq = labels.unsqueeze(0) == labels.unsqueeze(1)  # (B, B)
        labels_neq = ~labels_eq

        # For each anchor-positive pair, find semi-hard negatives
        total_loss = torch.tensor(0.0, device=embeddings.device)
        count = 0

        for i in range(B):
            pos_mask = labels_eq[i].clone()
            pos_mask[i] = False
            neg_mask = labels_neq[i]

            if not pos_mask.any() or not neg_mask.any():
                continue

            pos_dists = dist_mat[i][pos_mask]
            neg_dists = dist_mat[i][neg_mask]

            for ap_dist in pos_dists:
                # Semi-hard: neg_dist > ap_dist but within margin
                semi_hard = neg_dists[(neg_dists > ap_dist) & (neg_dists < ap_dist + self.margin)]
                if len(semi_hard) > 0:
                    an_dist = semi_hard.min()
                else:
                    an_dist = neg_dists.min()
                loss = F.relu(ap_dist - an_dist + self.margin)
                total_loss = total_loss + loss
                count += 1

        if count == 0:
            return torch.tensor(0.0, device=embeddings.device, requires_grad=True)
        return total_loss / count


class ConfusionPairLoss(nn.Module):
    """Extra penalty for specific confusion pairs (e.g., TEACHER/STUDENT, LEARN/WORK).
    
    Adds a contrastive term that pushes apart embeddings of specified class pairs.
    """

    def __init__(self, confusion_pairs: list[tuple[int, int]], margin: float = 0.5, weight: float = 0.5):
        super().__init__()
        self.confusion_pairs = confusion_pairs
        self.margin = margin
        self.loss_weight = weight

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        normed = F.normalize(embeddings, p=2, dim=1)
        total_loss = torch.tensor(0.0, device=embeddings.device)
        count = 0

        for cls_a, cls_b in self.confusion_pairs:
            mask_a = (labels == cls_a)
            mask_b = (labels == cls_b)
            if not mask_a.any() or not mask_b.any():
                continue
            emb_a = normed[mask_a]
            emb_b = normed[mask_b]
            # Push apart: distance should be > margin
            dists = torch.cdist(emb_a, emb_b, p=2)
            violations = F.relu(self.margin - dists)
            total_loss = total_loss + violations.mean()
            count += 1

        if count == 0:
            return torch.tensor(0.0, device=embeddings.device, requires_grad=True)
        return self.loss_weight * total_loss / count
