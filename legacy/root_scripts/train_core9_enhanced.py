"""
Enhanced Training Script (WP5/WP6)
===================================
Trains Core9 models with enhanced feature representations.
Supports all feature transforms defined in feature_transform.py.

Usage:
    python train_core9_enhanced.py \
        --run-id 001 \
        --parent-run strategy_reset_run_013 \
        --primary-change "velocity+hand_to_head features" \
        --features velocity,hand_to_head \
        --model-family bigru_meanpool \
        --epochs 80 \
        --lr 0.001

Feature flags (comma-separated):
    velocity, acceleration, wrist_relative, torso_relative,
    hand_to_head, bone_lengths, visibility_weight
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from data.core9_enhanced_dataset import Core9EnhancedDataset, enhanced_collate
from data.feature_transform import FeatureTransformConfig
from training.core9_enhanced_model import (
    Core9EnhancedBiGRU,
    Core9EnhancedBiGRUAttnPool,
    Core9EnhancedBiGRUMeanPool,
)
from training.core9_metrics import (
    compute_classification_metrics,
    compute_confusion_matrix,
    confusion_matrix_to_rows,
    format_warning_tags,
)

MANIFEST_PATH = ROOT / "reports" / "core9_v1_training_manifest_final.csv"
REPORTS_DIR = ROOT / "reports"
ARTIFACTS_DIR = ROOT / "artifacts" / "core9_enhanced"

NUM_CLASSES = 9
CLASS_NAMES = [
    "TEACHER", "STUDENT", "FAMILY", "WANT", "GO",
    "LEARN", "STUDY", "WORK", "SCHOOL",
]


class FocalLoss(nn.Module):
    def __init__(self, gamma: float = 2.0, weight: torch.Tensor | None = None):
        super().__init__()
        self.gamma = gamma
        self.weight = weight

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = nn.functional.cross_entropy(logits, targets, weight=self.weight, reduction="none")
        pt = torch.exp(-ce)
        loss = ((1.0 - pt) ** self.gamma) * ce
        return loss.mean()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Core9 enhanced feature trainer")
    p.add_argument("--run-id", default="001")
    p.add_argument("--model-family", choices=["bigru", "bigru_meanpool", "bigru_attnpool"], default="bigru_meanpool")
    p.add_argument("--parent-run", required=True)
    p.add_argument("--primary-change", required=True)
    p.add_argument("--features", required=True, help="Comma-separated feature flags: velocity,hand_to_head,etc.")
    p.add_argument("--hidden-dim", type=int, default=128)
    p.add_argument("--dropout", type=float, default=0.15)
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--patience", type=int, default=15)
    p.add_argument("--label-smoothing", type=float, default=0.05)
    p.add_argument("--loss", choices=["ce", "focal"], default="focal")
    p.add_argument("--focal-gamma", type=float, default=2.0)
    p.add_argument("--class-weights", default="balanced")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def build_feature_config(feature_str: str) -> FeatureTransformConfig:
    """Parse comma-separated feature flags into a config."""
    flags = {f.strip().lower() for f in feature_str.split(",")}
    return FeatureTransformConfig(
        keep_original=True,
        velocity="velocity" in flags,
        acceleration="acceleration" in flags,
        wrist_relative_hands="wrist_relative" in flags,
        torso_relative="torso_relative" in flags,
        hand_to_head="hand_to_head" in flags,
        bone_lengths="bone_lengths" in flags,
        visibility_weight="visibility_weight" in flags,
    )


def compute_class_weights(dataset: Core9EnhancedDataset, num_classes: int) -> torch.Tensor:
    counts = defaultdict(int)
    for i in range(len(dataset)):
        item = dataset[i]
        counts[int(item["y"])] += 1
    total = sum(counts.values())
    weights = torch.ones(num_classes)
    for cls_idx in range(num_classes):
        c = counts.get(cls_idx, 1)
        weights[cls_idx] = total / (num_classes * max(c, 1))
    return weights


def train_one_epoch(model, loader, optimizer, criterion, device, epoch):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    for batch in loader:
        x = batch["x"].to(device=device, dtype=torch.float32)
        mask = batch["temporal_mask"].to(device=device)
        y = batch["y"].to(device=device)
        optimizer.zero_grad()
        logits = model(x, mask)
        loss = criterion(logits, y)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item() * y.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == y).sum().item()
        total += y.size(0)
    return total_loss / max(total, 1), correct / max(total, 1)


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_labels = []
    all_glosses = []
    all_sample_ids = []
    for batch in loader:
        x = batch["x"].to(device=device, dtype=torch.float32)
        mask = batch["temporal_mask"].to(device=device)
        y = batch["y"].to(device=device)
        logits = model(x, mask)
        loss = criterion(logits, y)
        total_loss += loss.item() * y.size(0)
        preds = logits.argmax(dim=1)
        all_preds.extend(preds.cpu().tolist())
        all_labels.extend(y.cpu().tolist())
        all_glosses.extend(batch["gloss"])
        all_sample_ids.extend(batch["sample_id"])
    n = max(len(all_labels), 1)
    cm = compute_confusion_matrix(all_labels, all_preds, NUM_CLASSES)
    metrics = compute_classification_metrics(cm, total_loss, n)
    return total_loss / n, metrics, all_preds, all_labels, all_glosses, all_sample_ids


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    run_label = f"enhanced_run_{args.run_id}"
    run_dir = ARTIFACTS_DIR / run_label
    run_dir.mkdir(parents=True, exist_ok=True)

    feature_config = build_feature_config(args.features)
    feature_dim = feature_config.compute_feature_dim()
    print(f"Feature config: {args.features}")
    print(f"Feature dimension: {feature_dim}")

    # Datasets
    train_ds = Core9EnhancedDataset(MANIFEST_PATH, split="train_dev", transform_config=feature_config)
    val_ds = Core9EnhancedDataset(MANIFEST_PATH, split="val", transform_config=feature_config)
    test_ds = Core9EnhancedDataset(MANIFEST_PATH, split="test", transform_config=feature_config)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=enhanced_collate, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=enhanced_collate, drop_last=False)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, collate_fn=enhanced_collate, drop_last=False)

    print(f"Train: {len(train_ds)}, Val: {len(val_ds)}, Test: {len(test_ds)}")

    # Model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.model_family == "bigru_attnpool":
        model = Core9EnhancedBiGRUAttnPool(input_dim=feature_dim, hidden_dim=args.hidden_dim, num_classes=NUM_CLASSES, dropout=args.dropout).to(device)
    elif args.model_family == "bigru_meanpool":
        model = Core9EnhancedBiGRUMeanPool(input_dim=feature_dim, hidden_dim=args.hidden_dim, num_classes=NUM_CLASSES, dropout=args.dropout).to(device)
    else:
        model = Core9EnhancedBiGRU(input_dim=feature_dim, hidden_dim=args.hidden_dim, num_classes=NUM_CLASSES, dropout=args.dropout).to(device)

    # Loss
    class_weights = compute_class_weights(train_ds, NUM_CLASSES).to(device)
    if args.loss == "focal":
        criterion = FocalLoss(gamma=args.focal_gamma, weight=class_weights)
    else:
        criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=args.label_smoothing)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.01)

    # Save config
    config = {
        "run_label": run_label,
        "parent_run": args.parent_run,
        "primary_change": args.primary_change,
        "features": args.features,
        "feature_dim": feature_dim,
        "model_family": args.model_family,
        "hidden_dim": args.hidden_dim,
        "dropout": args.dropout,
        "lr": args.lr,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "weight_decay": args.weight_decay,
        "patience": args.patience,
        "label_smoothing": args.label_smoothing,
        "loss": args.loss,
        "focal_gamma": args.focal_gamma,
        "class_weights": args.class_weights,
        "seed": args.seed,
        "device": str(device),
    }
    (run_dir / "run_config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")

    # Training loop
    best_val_f1 = 0.0
    best_epoch = 0
    patience_counter = 0
    metrics_rows = []

    print(f"\n{'='*60}")
    print(f"Training {run_label} ({args.model_family}, features={args.features})")
    print(f"{'='*60}")

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion, device, epoch)
        val_loss, val_metrics, _, _, _, _ = evaluate(model, val_loader, criterion, device)
        scheduler.step()
        elapsed = time.time() - t0

        val_f1 = val_metrics["macro_f1"]
        val_acc = val_metrics["accuracy"]

        metrics_rows.append({
            "epoch": epoch,
            "train_loss": f"{train_loss:.6f}",
            "train_acc": f"{train_acc:.4f}",
            "val_loss": f"{val_loss:.6f}",
            "val_macro_f1": f"{val_f1:.4f}",
            "val_accuracy": f"{val_acc:.4f}",
            "lr": f"{scheduler.get_last_lr()[0]:.6f}",
            "time_sec": f"{elapsed:.1f}",
        })

        improved = ""
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_epoch = epoch
            patience_counter = 0
            improved = " *BEST*"
            # Save checkpoint
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_macro_f1": val_f1,
                "val_accuracy": val_acc,
                "config": config,
            }, str(run_dir / "best.pt"))
        else:
            patience_counter += 1

        if epoch % 5 == 0 or epoch == 1 or improved:
            print(f"  Ep {epoch:3d} | train_loss={train_loss:.4f} val_f1={val_f1:.4f} val_acc={val_acc:.4f} | best={best_val_f1:.4f}@{best_epoch}{improved}")

        if patience_counter >= args.patience:
            print(f"  Early stopping at epoch {epoch} (patience={args.patience})")
            break

    # Save metrics
    _write_csv(run_dir / "metrics.csv", metrics_rows)

    # Final evaluation on val and test
    ckpt = torch.load(str(run_dir / "best.pt"), map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])

    _, val_final, val_preds, val_labels, val_glosses, val_ids = evaluate(model, val_loader, criterion, device)
    _, test_final, test_preds, test_labels, test_glosses, test_ids = evaluate(model, test_loader, criterion, device)

    # Write summary
    summary = {
        "run_label": run_label,
        "parent_run": args.parent_run,
        "primary_change": args.primary_change,
        "features": args.features,
        "feature_dim": feature_dim,
        "model_family": args.model_family,
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_val_f1,
        "best_val_accuracy": val_final["accuracy"],
        "test_macro_f1": test_final["macro_f1"],
        "test_accuracy": test_final["accuracy"],
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(f"\n{'='*60}")
    print(f"Training complete: {run_label}")
    print(f"  Best val F1: {best_val_f1:.4f} @ epoch {best_epoch}")
    print(f"  Val accuracy: {val_final['accuracy']:.4f}")
    print(f"  Test F1: {test_final['macro_f1']:.4f}, Test accuracy: {test_final['accuracy']:.4f}")
    print(f"{'='*60}")


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
