from __future__ import annotations

import csv
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
from torch.utils.data import Dataset
from torchvision import models

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 1, 3, 1, 1)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def parse_usable(value: str) -> bool:
    return str(value).strip().lower() in {"yes", "true", "1", "y"}


def read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


@dataclass
class ClipSample:
    clip_id: str
    gloss: str
    split: str
    source: str


def load_manifest_samples(manifest_path: Path) -> list[ClipSample]:
    with manifest_path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    out: list[ClipSample] = []
    for r in rows:
        if not parse_usable(r.get("usable", "")):
            continue
        clip_id = str(r.get("clip_id", "")).strip()
        gloss = str(r.get("gloss", "")).strip().upper()
        split = str(r.get("split", "")).strip()
        source = str(r.get("source", "")).strip()
        if clip_id and gloss and split:
            out.append(ClipSample(clip_id=clip_id, gloss=gloss, split=split, source=source))
    return out


def load_success_ids(metadata_csv: Path) -> set[str]:
    if not metadata_csv.exists():
        return set()
    with metadata_csv.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return {str(r.get("clip_id", "")).strip() for r in rows if str(r.get("status", "")).strip() == "success"}


def build_label_maps(samples: list[ClipSample]) -> tuple[list[str], dict[str, int]]:
    labels = sorted({s.gloss for s in samples})
    return labels, {g: i for i, g in enumerate(labels)}


def split_samples(samples: list[ClipSample]) -> dict[str, list[ClipSample]]:
    grouped: dict[str, list[ClipSample]] = {}
    for s in samples:
        grouped.setdefault(s.split, []).append(s)
    return grouped


def limit_samples(samples: list[ClipSample], limit: int) -> list[ClipSample]:
    if limit <= 0:
        return samples
    return samples[:limit]


def class_weight_tensor(train_samples: list[ClipSample], label_to_idx: dict[str, int], device: torch.device) -> torch.Tensor:
    counts = np.zeros((len(label_to_idx),), dtype=np.float32)
    for s in train_samples:
        counts[label_to_idx[s.gloss]] += 1.0
    counts[counts <= 0] = 1.0
    weights = 1.0 / counts
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32, device=device)


class SkeletonDataset(Dataset):
    def __init__(self, samples: list[ClipSample], skeleton_dir: Path, label_to_idx: dict[str, int]) -> None:
        self.samples = samples
        self.skeleton_dir = skeleton_dir
        self.label_to_idx = label_to_idx

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        s = self.samples[idx]
        p = self.skeleton_dir / f"{s.clip_id}.npz"
        payload = np.load(p)
        x = payload["skeleton"].astype(np.float32)  # [T, 75, 4]
        x = x.reshape(x.shape[0], -1)  # [T, 300]
        y = self.label_to_idx[s.gloss]
        return torch.from_numpy(x), torch.tensor(y, dtype=torch.long), s.clip_id


class RGBDataset(Dataset):
    def __init__(self, samples: list[ClipSample], rgb_dir: Path, label_to_idx: dict[str, int]) -> None:
        self.samples = samples
        self.rgb_dir = rgb_dir
        self.label_to_idx = label_to_idx

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        s = self.samples[idx]
        p = self.rgb_dir / f"{s.clip_id}.npz"
        payload = np.load(p)
        frames = payload["frames"].astype(np.float32) / 255.0  # [T, H, W, C]
        x = torch.from_numpy(frames).permute(0, 3, 1, 2)  # [T, C, H, W]
        x = (x - IMAGENET_MEAN.squeeze(0)) / IMAGENET_STD.squeeze(0)
        y = self.label_to_idx[s.gloss]
        return x, torch.tensor(y, dtype=torch.long), s.clip_id


class FusionDataset(Dataset):
    def __init__(
        self,
        samples: list[ClipSample],
        skeleton_dir: Path,
        rgb_dir: Path,
        label_to_idx: dict[str, int],
    ) -> None:
        self.samples = samples
        self.skeleton_dir = skeleton_dir
        self.rgb_dir = rgb_dir
        self.label_to_idx = label_to_idx

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        s = self.samples[idx]
        sk = np.load(self.skeleton_dir / f"{s.clip_id}.npz")["skeleton"].astype(np.float32).reshape(16, -1)
        rgb = np.load(self.rgb_dir / f"{s.clip_id}.npz")["frames"].astype(np.float32) / 255.0
        rgb = torch.from_numpy(rgb).permute(0, 3, 1, 2)
        rgb = (rgb - IMAGENET_MEAN.squeeze(0)) / IMAGENET_STD.squeeze(0)
        y = self.label_to_idx[s.gloss]
        return torch.from_numpy(sk), rgb, torch.tensor(y, dtype=torch.long), s.clip_id


class AttentionPooling(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.score = nn.Linear(dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, D]
        a = self.score(x).squeeze(-1)  # [B, T]
        w = torch.softmax(a, dim=1).unsqueeze(-1)
        return torch.sum(x * w, dim=1)


class SkeletonBiGRUClassifier(nn.Module):
    def __init__(self, input_dim: int, proj_dim: int, hidden_dim: int, num_classes: int, dropout: float) -> None:
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(input_dim, proj_dim), nn.ReLU(), nn.Dropout(dropout))
        self.gru = nn.GRU(
            input_size=proj_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.pool = AttentionPooling(hidden_dim * 2)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden_dim * 2, num_classes))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(x)
        x, _ = self.gru(x)
        return self.pool(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encode(x)
        return self.head(z)


class RGBBiGRUClassifier(nn.Module):
    def __init__(
        self,
        num_classes: int,
        hidden_dim: int = 256,
        dropout: float = 0.35,
        use_pretrained: bool = True,
        freeze_blocks: int = 6,
    ) -> None:
        super().__init__()
        self.backbone_name = "efficientnet_b0"
        self.pretrained_loaded = False
        if use_pretrained:
            try:
                weights = models.EfficientNet_B0_Weights.DEFAULT
                backbone = models.efficientnet_b0(weights=weights)
                self.pretrained_loaded = True
            except Exception:
                backbone = models.efficientnet_b0(weights=None)
        else:
            backbone = models.efficientnet_b0(weights=None)
        self.features = backbone.features
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.feature_dim = 1280

        for i, block in enumerate(self.features):
            if i < freeze_blocks:
                for p in block.parameters():
                    p.requires_grad = False

        self.gru = nn.GRU(
            input_size=self.feature_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.pool = AttentionPooling(hidden_dim * 2)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden_dim * 2, num_classes))

    def frame_features(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, C, H, W]
        b, t, c, h, w = x.shape
        flat = x.reshape(b * t, c, h, w)
        f = self.features(flat)
        f = self.avgpool(f).flatten(1)  # [B*T, 1280]
        return f.reshape(b, t, self.feature_dim)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        f = self.frame_features(x)
        y, _ = self.gru(f)
        return self.pool(y)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encode(x)
        return self.head(z)


class FusionClassifier(nn.Module):
    def __init__(
        self,
        skeleton_encoder: SkeletonBiGRUClassifier,
        rgb_encoder: RGBBiGRUClassifier,
        num_classes: int,
        fusion_hidden: int = 256,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.skeleton_encoder = skeleton_encoder
        self.rgb_encoder = rgb_encoder
        for p in self.skeleton_encoder.parameters():
            p.requires_grad = False
        for p in self.rgb_encoder.parameters():
            p.requires_grad = False

        sk_dim = self.skeleton_encoder.head[-1].in_features
        rgb_dim = self.rgb_encoder.head[-1].in_features
        self.fusion = nn.Sequential(
            nn.Linear(sk_dim + rgb_dim, fusion_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_hidden, num_classes),
        )

    def forward(self, sk: torch.Tensor, rgb: torch.Tensor) -> torch.Tensor:
        z_sk = self.skeleton_encoder.encode(sk)
        z_rgb = self.rgb_encoder.encode(rgb)
        z = torch.cat([z_sk, z_rgb], dim=1)
        return self.fusion(z)


class FocalLoss(nn.Module):
    def __init__(self, gamma: float = 2.0, weight: torch.Tensor | None = None) -> None:
        super().__init__()
        self.gamma = gamma
        self.weight = weight

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = nn.functional.cross_entropy(logits, targets, reduction="none", weight=self.weight)
        pt = torch.exp(-ce)
        loss = ((1 - pt) ** self.gamma) * ce
        return loss.mean()


def batch_to_device(batch, device: torch.device):
    if len(batch) == 3:
        x, y, clip_ids = batch
        return x.to(device), y.to(device), clip_ids
    if len(batch) == 4:
        sk, rgb, y, clip_ids = batch
        return sk.to(device), rgb.to(device), y.to(device), clip_ids
    raise ValueError("Unexpected batch format")


def evaluate_classifier(
    model: nn.Module,
    loader,
    device: torch.device,
    idx_to_label: list[str],
    criterion: nn.Module | None = None,
    mode: str = "single",
) -> dict[str, Any]:
    model.eval()
    all_targets: list[int] = []
    all_preds: list[int] = []
    all_losses: list[float] = []
    with torch.no_grad():
        for batch in loader:
            if mode == "single":
                x, y, _ = batch_to_device(batch, device)
                logits = model(x)
            else:
                sk, rgb, y, _ = batch_to_device(batch, device)
                logits = model(sk, rgb)
            if criterion is not None:
                all_losses.append(float(criterion(logits, y).item()))
            preds = torch.argmax(logits, dim=1)
            all_targets.extend(y.cpu().tolist())
            all_preds.extend(preds.cpu().tolist())

    if len(all_targets) == 0:
        return {
            "top1_accuracy": 0.0,
            "macro_f1": 0.0,
            "loss": 0.0,
            "per_class_recall": {},
            "confusion": [],
            "num_samples": 0,
        }

    acc = float(accuracy_score(all_targets, all_preds))
    macro_f1 = float(f1_score(all_targets, all_preds, average="macro", zero_division=0))
    recalls = recall_score(
        all_targets,
        all_preds,
        labels=list(range(len(idx_to_label))),
        average=None,
        zero_division=0,
    )
    recall_dict = {idx_to_label[i]: float(recalls[i]) for i in range(len(idx_to_label))}
    conf = confusion_matrix(all_targets, all_preds, labels=list(range(len(idx_to_label))))
    conf_rows: list[dict[str, Any]] = []
    for i, tg in enumerate(idx_to_label):
        for j, pg in enumerate(idx_to_label):
            v = int(conf[i, j])
            if v > 0:
                conf_rows.append({"true_gloss": tg, "pred_gloss": pg, "count": v})

    return {
        "top1_accuracy": acc,
        "macro_f1": macro_f1,
        "loss": float(np.mean(all_losses)) if all_losses else 0.0,
        "per_class_recall": recall_dict,
        "confusion": conf_rows,
        "num_samples": len(all_targets),
    }


def write_metrics_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["split", "top1_accuracy", "macro_f1", "loss", "num_samples", "per_class_recall_json"],
        )
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


def write_confusion_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["split", "true_gloss", "pred_gloss", "count"])
        writer.writeheader()
        for r in rows:
            writer.writerow(r)

