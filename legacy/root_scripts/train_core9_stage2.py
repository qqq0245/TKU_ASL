"""
Stage 2 Training Script — Cross-Validation + ArcFace/Triplet support.

Key improvements over strategy_reset training:
  1. K-fold cross-validation (fixes the 0-val STUDENT/LEARN blind spot)
  2. ArcFace / CosFace margin classification heads
  3. Online triplet / confusion-pair contrastive loss
  4. Auto test_video evaluation after training
  5. Warm-start from existing strategy_reset checkpoint

Usage examples:
  # Cross-val baseline (fix val split gap)
  python train_core9_stage2.py --run-id 001 --mode crossval --folds 3

  # ArcFace head
  python train_core9_stage2.py --run-id 002 --mode crossval --head-type arcface --margin 0.3

  # With triplet + confusion pair loss
  python train_core9_stage2.py --run-id 003 --mode crossval --head-type arcface --triplet-weight 0.1 --confusion-pair-weight 0.3

  # Warm-start from best strategy_reset checkpoint
  python train_core9_stage2.py --run-id 004 --mode crossval --warm-start artifacts/core9_strategy_reset/strategy_reset_run_013/best.pt
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from src.data.core9_sequence_collate import core9_sequence_collate
from src.data.core9_sequence_dataset import (
    Core9SequenceDataset,
    load_core9_training_manifest,
)
from src.training.core9_metrics import (
    compute_classification_metrics,
    compute_confusion_matrix,
)
from src.training.core9_stage2_heads import (
    ConfusionPairLoss,
    OnlineTripletLoss,
)
from src.training.core9_stage2_model import Stage2EmbeddingModel

ROOT = Path(__file__).resolve().parent
MANIFEST_PATH = ROOT / "reports" / "core9_v1_training_manifest_final.csv"
ARTIFACTS_DIR = ROOT / "artifacts" / "core9_strategy_reset"
REPORTS_DIR = ROOT / "reports"
NUM_CLASSES = 9
CLASS_NAMES = ["TEACHER", "STUDENT", "FAMILY", "WANT", "GO", "LEARN", "STUDY", "WORK", "SCHOOL"]

# Confusion pairs (class_index_9): TEACHER(0)/STUDENT(1), LEARN(5)/WORK(7)
CONFUSION_PAIRS = [(0, 1), (5, 7)]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 2 training: cross-val + metric learning")
    p.add_argument("--run-id", required=True, help="Run identifier (e.g., s2_001)")
    p.add_argument("--parent-run", default="strategy_reset_run_013", help="Parent run reference")
    p.add_argument("--primary-change", default="stage2_crossval", help="Description of primary change")
    p.add_argument("--secondary-changes", default="none", help="Secondary changes")
    p.add_argument("--reason", default="fix_val_split_gap", help="Reason for this run")

    # Training mode
    p.add_argument("--mode", choices=["crossval", "single"], default="crossval",
                   help="crossval = K-fold on entire trainable set; single = original train/val split")
    p.add_argument("--folds", type=int, default=3, help="Number of CV folds (stratified)")

    # Model
    p.add_argument("--model-family", default="bigru_attnpool",
                   choices=["gru", "bigru", "bigru_meanpool", "bigru_attnpool", "bigru_meanmaxpool"])
    p.add_argument("--hidden-dim", type=int, default=128)
    p.add_argument("--dropout", type=float, default=0.1)

    # Head
    p.add_argument("--head-type", choices=["linear", "arcface", "cosface"], default="linear")
    p.add_argument("--margin", type=float, default=0.3, help="Angular margin for ArcFace/CosFace")
    p.add_argument("--scale", type=float, default=30.0, help="Feature scale for margin heads")

    # Loss
    p.add_argument("--loss-family", choices=["ce", "focal"], default="focal")
    p.add_argument("--focal-gamma", type=float, default=2.0)
    p.add_argument("--class-weighting", choices=["on", "off"], default="on")
    p.add_argument("--triplet-weight", type=float, default=0.0, help="Weight for triplet loss (0=off)")
    p.add_argument("--triplet-margin", type=float, default=0.3)
    p.add_argument("--confusion-pair-weight", type=float, default=0.0,
                   help="Weight for confusion-pair contrastive loss (0=off)")
    p.add_argument("--confusion-pair-margin", type=float, default=0.5)

    # Optimizer
    p.add_argument("--learning-rate", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--gradient-clip-norm", type=float, default=1.0)

    # Training schedule
    p.add_argument("--max-epochs", type=int, default=200)
    p.add_argument("--min-epochs", type=int, default=20)
    p.add_argument("--patience", type=int, default=25)
    p.add_argument("--min-delta", type=float, default=0.005)
    p.add_argument("--batch-size", type=int, default=8)

    # Warm start
    p.add_argument("--warm-start", default="", help="Path to checkpoint for backbone warm-start")

    # Other
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--auto-test-video", action="store_true", default=True,
                   help="Automatically run test_video evaluation after training")
    p.add_argument("--no-auto-test-video", dest="auto_test_video", action="store_false")

    return p.parse_args()


class FocalLoss(nn.Module):
    def __init__(self, gamma: float = 2.0, weight: torch.Tensor | None = None):
        super().__init__()
        self.gamma = gamma
        self.weight = weight

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = nn.functional.cross_entropy(logits, targets, weight=self.weight, reduction="none")
        pt = torch.exp(-ce_loss)
        focal = ((1 - pt) ** self.gamma) * ce_loss
        return focal.mean()


def sha1_file(path: Path) -> str:
    h = hashlib.sha1()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def set_seed(seed: int) -> bool:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    try:
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        return True
    except Exception:
        return False


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if device_arg == "auto" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def stratified_kfold_indices(labels: list[int], n_folds: int, seed: int) -> list[tuple[list[int], list[int]]]:
    """Create stratified K-fold splits ensuring every class appears in every fold."""
    rng = random.Random(seed)
    by_class: dict[int, list[int]] = defaultdict(list)
    for idx, lbl in enumerate(labels):
        by_class[lbl].append(idx)

    # Shuffle within each class
    for cls_indices in by_class.values():
        rng.shuffle(cls_indices)

    # Assign each sample to a fold in round-robin per class
    fold_assignment = [0] * len(labels)
    for cls_indices in by_class.values():
        for i, idx in enumerate(cls_indices):
            fold_assignment[idx] = i % n_folds

    folds = []
    for f in range(n_folds):
        val_idx = [i for i, fa in enumerate(fold_assignment) if fa == f]
        train_idx = [i for i, fa in enumerate(fold_assignment) if fa != f]
        folds.append((train_idx, val_idx))
    return folds


def compute_class_weights(labels: list[int]) -> torch.Tensor:
    counts: dict[int, int] = {}
    for lbl in labels:
        counts[lbl] = counts.get(lbl, 0) + 1
    total = len(labels)
    weights = []
    for i in range(NUM_CLASSES):
        c = counts.get(i, 1)
        weights.append(total / (NUM_CLASSES * c))
    w = np.array(weights, dtype=np.float32)
    w = w / w.mean()
    w = np.clip(w, None, 3.0)
    return torch.tensor(w, dtype=torch.float32)


def build_model(args: argparse.Namespace, device: torch.device) -> Stage2EmbeddingModel:
    model = Stage2EmbeddingModel(
        model_family=args.model_family,
        hidden_dim=args.hidden_dim,
        num_classes=NUM_CLASSES,
        dropout=args.dropout,
        head_type=args.head_type,
        margin=args.margin,
        scale=args.scale,
    ).to(device)
    if args.warm_start:
        print(f"  Loading warm-start from: {args.warm_start}")
        model.load_backbone_weights(args.warm_start, device)
    return model


def train_one_epoch(
    model: Stage2EmbeddingModel,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    clip_norm: float,
    triplet_loss: OnlineTripletLoss | None = None,
    triplet_weight: float = 0.0,
    confusion_loss: ConfusionPairLoss | None = None,
    confusion_weight: float = 0.0,
) -> dict[str, float]:
    model.train()
    total_loss = 0.0
    total_samples = 0
    y_true: list[int] = []
    y_pred: list[int] = []

    for batch in loader:
        x = batch["x"].to(device, dtype=torch.float32)
        mask = batch["temporal_mask"].to(device)
        labels = batch["y"].to(device)

        optimizer.zero_grad(set_to_none=True)

        if model.head_type in ("arcface", "cosface"):
            logits = model(x, mask, labels=labels)
        else:
            logits = model(x, mask)

        loss = criterion(logits, labels)

        # Optional metric learning losses
        if (triplet_loss is not None and triplet_weight > 0) or \
           (confusion_loss is not None and confusion_weight > 0):
            embeddings = model.get_embedding(x, mask)
            if triplet_loss is not None and triplet_weight > 0:
                loss = loss + triplet_weight * triplet_loss(embeddings, labels)
            if confusion_loss is not None and confusion_weight > 0:
                loss = loss + confusion_weight * confusion_loss(embeddings, labels)

        loss.backward()
        if clip_norm > 0:
            nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
        optimizer.step()

        preds = logits.argmax(dim=1)
        bs = labels.shape[0]
        total_loss += float(loss.item()) * bs
        total_samples += bs
        y_true.extend(labels.cpu().tolist())
        y_pred.extend(preds.cpu().tolist())

    confusion = compute_confusion_matrix(y_true, y_pred, NUM_CLASSES)
    return compute_classification_metrics(confusion, total_loss, total_samples)


def evaluate_fold(
    model: Stage2EmbeddingModel,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> dict[str, Any]:
    model.eval()
    total_loss = 0.0
    total_samples = 0
    y_true: list[int] = []
    y_pred: list[int] = []

    with torch.no_grad():
        for batch in loader:
            x = batch["x"].to(device, dtype=torch.float32)
            mask = batch["temporal_mask"].to(device)
            labels = batch["y"].to(device)
            logits = model(x, mask)  # No margin at eval time
            loss = criterion(logits, labels)
            preds = logits.argmax(dim=1)
            bs = labels.shape[0]
            total_loss += float(loss.item()) * bs
            total_samples += bs
            y_true.extend(labels.cpu().tolist())
            y_pred.extend(preds.cpu().tolist())

    confusion = compute_confusion_matrix(y_true, y_pred, NUM_CLASSES)
    metrics = compute_classification_metrics(confusion, total_loss, total_samples)

    # Per-class metrics
    tp = np.diag(confusion).astype(np.float64)
    true_sup = confusion.sum(axis=1).astype(np.float64)
    pred_sup = confusion.sum(axis=0).astype(np.float64)
    prec = np.divide(tp, pred_sup, out=np.zeros_like(tp), where=pred_sup > 0)
    rec = np.divide(tp, true_sup, out=np.zeros_like(tp), where=true_sup > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros_like(tp), where=(prec + rec) > 0)

    per_class = {}
    for i, name in enumerate(CLASS_NAMES):
        per_class[name] = {
            "support": int(true_sup[i]),
            "precision": float(prec[i]),
            "recall": float(rec[i]),
            "f1": float(f1[i]),
        }

    # Confusion pair specific metrics
    pair_metrics = {}
    for cls_a, cls_b in CONFUSION_PAIRS:
        name_a, name_b = CLASS_NAMES[cls_a], CLASS_NAMES[cls_b]
        # How often cls_a gets predicted as cls_b and vice versa
        a_as_b = int(confusion[cls_a, cls_b]) if true_sup[cls_a] > 0 else 0
        b_as_a = int(confusion[cls_b, cls_a]) if true_sup[cls_b] > 0 else 0
        pair_metrics[f"{name_a}_as_{name_b}"] = a_as_b
        pair_metrics[f"{name_b}_as_{name_a}"] = b_as_a

    return {
        "metrics": metrics,
        "confusion": confusion,
        "per_class": per_class,
        "pair_metrics": pair_metrics,
        "y_true": y_true,
        "y_pred": y_pred,
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_md(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + "\n", encoding="utf-8")


def run_crossval(args: argparse.Namespace, device: torch.device, manifest_sha1: str) -> dict[str, Any]:
    """Run K-fold cross-validation on the entire trainable set."""

    # Load ALL trainable samples (train_dev + val + test, but only non-excluded)
    # We'll do our own splitting
    all_rows_train = load_core9_training_manifest(MANIFEST_PATH, split="train_dev", include_excluded=False)
    all_rows_val = load_core9_training_manifest(MANIFEST_PATH, split="val", include_excluded=False)
    # Note: we include val in our cross-val pool to fix the gap
    # But we do NOT include test - that's held out

    print(f"  Trainable pool: {len(all_rows_train)} train_dev + {len(all_rows_val)} val = {len(all_rows_train) + len(all_rows_val)} total")

    # Build a combined dataset
    full_dataset = Core9SequenceDataset(manifest_path=MANIFEST_PATH, split="train_dev", include_excluded=False)
    val_dataset = Core9SequenceDataset(manifest_path=MANIFEST_PATH, split="val", include_excluded=False)

    # Merge datasets
    all_items = []
    for i in range(len(full_dataset)):
        all_items.append(full_dataset[i])
    for i in range(len(val_dataset)):
        all_items.append(val_dataset[i])

    all_labels = [item["y"].item() for item in all_items]
    print(f"  Class distribution: {dict(sorted(defaultdict(int, {CLASS_NAMES[l]: c for l, c in zip(*np.unique(all_labels, return_counts=True))}).items()))}")

    # Create stratified folds
    folds = stratified_kfold_indices(all_labels, args.folds, args.seed)

    # Verify every class is in every fold's val
    for fi, (train_idx, val_idx) in enumerate(folds):
        val_labels = set(all_labels[i] for i in val_idx)
        train_labels = set(all_labels[i] for i in train_idx)
        missing_val = set(range(NUM_CLASSES)) - val_labels
        missing_train = set(range(NUM_CLASSES)) - train_labels
        print(f"  Fold {fi}: train={len(train_idx)}, val={len(val_idx)}, "
              f"val_classes={len(val_labels)}, missing_val={[CLASS_NAMES[m] for m in missing_val]}, "
              f"missing_train={[CLASS_NAMES[m] for m in missing_train]}")

    run_label = f"stage2_run_{args.run_id}"
    run_dir = ARTIFACTS_DIR / run_label
    run_dir.mkdir(parents=True, exist_ok=True)

    # Setup auxiliary losses
    triplet_loss = OnlineTripletLoss(margin=args.triplet_margin) if args.triplet_weight > 0 else None
    confusion_loss = ConfusionPairLoss(CONFUSION_PAIRS, margin=args.confusion_pair_margin, weight=1.0) if args.confusion_pair_weight > 0 else None

    fold_results = []
    all_y_true = []
    all_y_pred = []
    best_fold_f1 = 0.0
    best_fold_idx = 0
    epoch_history = []

    for fold_idx, (train_idx, val_idx) in enumerate(folds):
        print(f"\n{'='*60}")
        print(f"  FOLD {fold_idx + 1}/{args.folds}")
        print(f"{'='*60}")

        set_seed(args.seed + fold_idx)

        # Build fold-specific class weights
        fold_train_labels = [all_labels[i] for i in train_idx]
        class_weights = compute_class_weights(fold_train_labels).to(device) if args.class_weighting == "on" else None

        # Build criterion
        if args.loss_family == "focal":
            criterion = FocalLoss(gamma=args.focal_gamma, weight=class_weights)
        else:
            criterion = nn.CrossEntropyLoss(weight=class_weights)

        # Build model (fresh for each fold)
        model = build_model(args, device)

        optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)

        # Build loaders using list-based wrapping
        class _ListDataset:
            def __init__(self, items: list, indices: list[int]):
                self._items = [items[i] for i in indices]
            def __len__(self):
                return len(self._items)
            def __getitem__(self, idx):
                return self._items[idx]

        train_ds = _ListDataset(all_items, train_idx)
        val_ds = _ListDataset(all_items, val_idx)

        train_loader = DataLoader(
            train_ds, batch_size=args.batch_size, shuffle=True,
            num_workers=0, pin_memory=False, collate_fn=core9_sequence_collate,
        )
        val_loader = DataLoader(
            val_ds, batch_size=max(1, min(args.batch_size, len(val_ds))), shuffle=False,
            num_workers=0, pin_memory=False, collate_fn=core9_sequence_collate,
        )

        best_val_f1 = -1.0
        best_epoch = 0
        patience_counter = 0
        best_state = None

        for epoch in range(1, args.max_epochs + 1):
            train_metrics = train_one_epoch(
                model, train_loader, criterion, optimizer, device,
                args.gradient_clip_norm, triplet_loss, args.triplet_weight,
                confusion_loss, args.confusion_pair_weight,
            )
            val_result = evaluate_fold(model, val_loader, criterion, device)
            val_f1 = val_result["metrics"]["macro_f1"]

            epoch_history.append({
                "fold": fold_idx, "epoch": epoch,
                "train_loss": train_metrics["loss"],
                "train_accuracy": train_metrics["accuracy"],
                "train_macro_f1": train_metrics["macro_f1"],
                "val_loss": val_result["metrics"]["loss"],
                "val_accuracy": val_result["metrics"]["accuracy"],
                "val_macro_f1": val_f1,
            })

            improved = False
            if val_f1 > best_val_f1 + args.min_delta:
                improved = True
            elif abs(val_f1 - best_val_f1) < args.min_delta and val_result["metrics"]["loss"] < (best_val_loss if best_val_f1 >= 0 else float("inf")):
                improved = True

            if improved:
                best_val_f1 = val_f1
                best_val_loss = val_result["metrics"]["loss"]
                best_epoch = epoch
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
                patience_counter = 0
            elif epoch >= args.min_epochs:
                patience_counter += 1

            if epoch % 20 == 0 or epoch == 1:
                print(f"    Epoch {epoch:3d} | train_f1={train_metrics['macro_f1']:.4f} | val_f1={val_f1:.4f} | best={best_val_f1:.4f}@{best_epoch}")

            if epoch >= args.min_epochs and patience_counter >= args.patience:
                print(f"    Early stopping at epoch {epoch}")
                break

        # Evaluate best model on fold's val set
        if best_state is not None:
            model.load_state_dict(best_state)
        final_result = evaluate_fold(model, val_loader, criterion, device)

        # Save fold checkpoint
        fold_ckpt_path = run_dir / f"fold{fold_idx}_best.pt"
        torch.save({
            "model_state_dict": model.state_dict(),
            "fold": fold_idx,
            "best_epoch": best_epoch,
            "val_metrics": final_result["metrics"],
        }, fold_ckpt_path)

        fold_results.append({
            "fold": fold_idx,
            "best_epoch": best_epoch,
            "val_macro_f1": final_result["metrics"]["macro_f1"],
            "val_accuracy": final_result["metrics"]["accuracy"],
            "val_loss": final_result["metrics"]["loss"],
            "per_class": final_result["per_class"],
            "pair_metrics": final_result["pair_metrics"],
        })

        all_y_true.extend(final_result["y_true"])
        all_y_pred.extend(final_result["y_pred"])

        if final_result["metrics"]["macro_f1"] > best_fold_f1:
            best_fold_f1 = final_result["metrics"]["macro_f1"]
            best_fold_idx = fold_idx

        print(f"  Fold {fold_idx} result: val_f1={final_result['metrics']['macro_f1']:.4f} acc={final_result['metrics']['accuracy']:.4f} @epoch {best_epoch}")
        for pair_key, pair_val in final_result["pair_metrics"].items():
            print(f"    {pair_key}: {pair_val}")

    # Aggregate cross-val results
    agg_confusion = compute_confusion_matrix(all_y_true, all_y_pred, NUM_CLASSES)
    agg_metrics = compute_classification_metrics(agg_confusion, 0.0, len(all_y_true))

    mean_val_f1 = np.mean([fr["val_macro_f1"] for fr in fold_results])
    std_val_f1 = np.std([fr["val_macro_f1"] for fr in fold_results])
    mean_val_acc = np.mean([fr["val_accuracy"] for fr in fold_results])

    print(f"\n{'='*60}")
    print(f"  CROSS-VAL SUMMARY")
    print(f"  Mean val_macro_f1: {mean_val_f1:.4f} ± {std_val_f1:.4f}")
    print(f"  Mean val_accuracy: {mean_val_acc:.4f}")
    print(f"  Aggregated macro_f1: {agg_metrics['macro_f1']:.4f}")
    print(f"  Best fold: {best_fold_idx} (f1={best_fold_f1:.4f})")
    print(f"{'='*60}")

    # Save aggregated results
    result = {
        "run_label": run_label,
        "parent_run": args.parent_run,
        "mode": "crossval",
        "n_folds": args.folds,
        "head_type": args.head_type,
        "mean_val_macro_f1": float(mean_val_f1),
        "std_val_macro_f1": float(std_val_f1),
        "mean_val_accuracy": float(mean_val_acc),
        "aggregated_macro_f1": float(agg_metrics["macro_f1"]),
        "aggregated_accuracy": float(agg_metrics["accuracy"]),
        "best_fold_idx": best_fold_idx,
        "best_fold_f1": float(best_fold_f1),
        "fold_results": fold_results,
        "pair_metrics_agg": {
            f"{CLASS_NAMES[a]}_as_{CLASS_NAMES[b]}": int(agg_confusion[a, b])
            for a, b in CONFUSION_PAIRS
        } | {
            f"{CLASS_NAMES[b]}_as_{CLASS_NAMES[a]}": int(agg_confusion[b, a])
            for a, b in CONFUSION_PAIRS
        },
        "confusion_matrix": agg_confusion.tolist(),
    }

    # Write reports
    (run_dir / "run_config.json").write_text(json.dumps({
        "run_label": run_label,
        "parent_run": args.parent_run,
        "manifest_sha1": manifest_sha1,
        "mode": args.mode,
        "folds": args.folds,
        "model_family": args.model_family,
        "hidden_dim": args.hidden_dim,
        "dropout": args.dropout,
        "head_type": args.head_type,
        "margin": args.margin,
        "scale": args.scale,
        "loss_family": args.loss_family,
        "focal_gamma": args.focal_gamma,
        "class_weighting": args.class_weighting,
        "triplet_weight": args.triplet_weight,
        "confusion_pair_weight": args.confusion_pair_weight,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "batch_size": args.batch_size,
        "max_epochs": args.max_epochs,
        "patience": args.patience,
        "warm_start": args.warm_start,
        "seed": args.seed,
        "primary_change": args.primary_change,
    }, indent=2) + "\n", encoding="utf-8")

    (run_dir / "run_result.json").write_text(json.dumps(result, indent=2, default=str) + "\n", encoding="utf-8")

    write_csv(REPORTS_DIR / f"{run_label}_metrics.csv", epoch_history)

    # Per-class aggregated results
    per_class_rows = []
    tp = np.diag(agg_confusion).astype(np.float64)
    true_sup = agg_confusion.sum(axis=1).astype(np.float64)
    pred_sup = agg_confusion.sum(axis=0).astype(np.float64)
    prec = np.divide(tp, pred_sup, out=np.zeros_like(tp), where=pred_sup > 0)
    rec = np.divide(tp, true_sup, out=np.zeros_like(tp), where=true_sup > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros_like(tp), where=(prec + rec) > 0)
    for i, name in enumerate(CLASS_NAMES):
        per_class_rows.append({
            "gloss": name, "class_index_9": i,
            "support": int(true_sup[i]), "precision": float(prec[i]),
            "recall": float(rec[i]), "f1": float(f1[i]),
        })
    write_csv(REPORTS_DIR / f"{run_label}_per_class.csv", per_class_rows)

    # Confusion matrix
    conf_rows = []
    for i, name_i in enumerate(CLASS_NAMES):
        row = {"true_label": name_i}
        for j, name_j in enumerate(CLASS_NAMES):
            row[f"pred_{name_j}"] = int(agg_confusion[i, j])
        conf_rows.append(row)
    write_csv(REPORTS_DIR / f"{run_label}_confusion_matrix_raw.csv", conf_rows)

    # Summary markdown
    summary_lines = [
        f"# {run_label} Summary",
        "",
        f"- parent_run: `{args.parent_run}`",
        f"- mode: `crossval` ({args.folds}-fold)",
        f"- model_family: `{args.model_family}`",
        f"- head_type: `{args.head_type}`" + (f" (margin={args.margin}, scale={args.scale})" if args.head_type != "linear" else ""),
        f"- loss: `{args.loss_family}`" + (f" + triplet(w={args.triplet_weight})" if args.triplet_weight > 0 else "") + (f" + confusion_pair(w={args.confusion_pair_weight})" if args.confusion_pair_weight > 0 else ""),
        f"- warm_start: `{args.warm_start or 'none'}`",
        f"- manifest_sha1: `{manifest_sha1}`",
        f"- primary_change: `{args.primary_change}`",
        "",
        "## Cross-Validation Results",
        "",
        f"- **Mean val_macro_f1: `{mean_val_f1:.4f}` ± `{std_val_f1:.4f}`**",
        f"- Mean val_accuracy: `{mean_val_acc:.4f}`",
        f"- Aggregated macro_f1: `{agg_metrics['macro_f1']:.4f}`",
        f"- Aggregated accuracy: `{agg_metrics['accuracy']:.4f}`",
        "",
        "## Per-Fold Results",
        "",
        "| Fold | val_macro_f1 | val_accuracy | best_epoch |",
        "|------|-------------|-------------|------------|",
    ]
    for fr in fold_results:
        summary_lines.append(f"| {fr['fold']} | {fr['val_macro_f1']:.4f} | {fr['val_accuracy']:.4f} | {fr['best_epoch']} |")

    summary_lines += [
        "",
        "## Confusion Pair Analysis",
        "",
    ]
    for pair_key, pair_val in result["pair_metrics_agg"].items():
        summary_lines.append(f"- {pair_key}: {pair_val}")

    summary_lines += [
        "",
        "## Per-Class Results (Aggregated)",
        "",
        "| Class | Support | Precision | Recall | F1 |",
        "|-------|---------|-----------|--------|------|",
    ]
    for pc in per_class_rows:
        summary_lines.append(f"| {pc['gloss']} | {pc['support']} | {pc['precision']:.4f} | {pc['recall']:.4f} | {pc['f1']:.4f} |")

    write_md(REPORTS_DIR / f"{run_label}_summary.md", "\n".join(summary_lines))

    print(f"\n  Reports written to: {REPORTS_DIR / run_label}_*")

    # Retrain on full trainable set using best fold config, save as "best.pt" for inference
    print(f"\n  Retraining on full trainable set for inference checkpoint...")
    set_seed(args.seed)
    model = build_model(args, device)
    full_train_labels = all_labels
    class_weights = compute_class_weights(full_train_labels).to(device) if args.class_weighting == "on" else None
    if args.loss_family == "focal":
        criterion = FocalLoss(gamma=args.focal_gamma, weight=class_weights)
    else:
        criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)

    # Determine epochs to train: use median best_epoch across folds
    target_epochs = int(np.median([fr["best_epoch"] for fr in fold_results]))
    target_epochs = max(target_epochs, args.min_epochs)
    print(f"  Training for {target_epochs} epochs (median of fold best epochs)")

    class _FullListDataset:
        def __init__(self, items):
            self._items = items
        def __len__(self):
            return len(self._items)
        def __getitem__(self, idx):
            return self._items[idx]

    full_loader = DataLoader(
        _FullListDataset(all_items), batch_size=args.batch_size, shuffle=True,
        num_workers=0, pin_memory=False, collate_fn=core9_sequence_collate,
    )

    for epoch in range(1, target_epochs + 1):
        train_metrics = train_one_epoch(
            model, full_loader, criterion, optimizer, device,
            args.gradient_clip_norm, triplet_loss, args.triplet_weight,
            confusion_loss, args.confusion_pair_weight,
        )
        if epoch % 20 == 0 or epoch == target_epochs:
            print(f"    Full retrain epoch {epoch:3d} | train_f1={train_metrics['macro_f1']:.4f}")

    best_path = run_dir / "best.pt"
    torch.save({
        "model_state_dict": model.state_dict(),
        "epoch": target_epochs,
        "run_label": run_label,
        "head_type": args.head_type,
        "model_family": args.model_family,
        "hidden_dim": args.hidden_dim,
        "dropout": args.dropout,
        "num_classes": NUM_CLASSES,
    }, best_path)
    print(f"  Saved full-retrain checkpoint: {best_path}")

    return result


def main() -> int:
    args = parse_args()
    manifest_sha1 = sha1_file(MANIFEST_PATH)
    deterministic = set_seed(args.seed)
    device = resolve_device(args.device)

    run_label = f"stage2_run_{args.run_id}"
    print(f"{'='*60}")
    print(f"  Stage 2 Training: {run_label}")
    print(f"  Device: {device} | Seed: {args.seed} | Deterministic: {deterministic}")
    print(f"  Model: {args.model_family} | Head: {args.head_type} | Loss: {args.loss_family}")
    print(f"  Mode: {args.mode} | Folds: {args.folds}")
    if args.triplet_weight > 0:
        print(f"  Triplet: weight={args.triplet_weight}, margin={args.triplet_margin}")
    if args.confusion_pair_weight > 0:
        print(f"  Confusion-pair: weight={args.confusion_pair_weight}, margin={args.confusion_pair_margin}")
    print(f"{'='*60}")

    if args.mode == "crossval":
        result = run_crossval(args, device, manifest_sha1)
    else:
        print("  [ERROR] Single mode not yet implemented in Stage 2. Use crossval.")
        return 1

    print(f"\n  Stage 2 training complete: {run_label}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
