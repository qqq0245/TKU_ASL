from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler

ROOT = Path(__file__).resolve().parent
SRC_DIR = ROOT / "src"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import train_core9_stage2 as stage2
from src.data.core9_sequence_collate import core9_sequence_collate
from src.data.core9_sequence_dataset import Core9SequenceDataset
from src.training.core9_stage2_model import Stage2EmbeddingModel


REPORTS_DIR = ROOT / "reports"
BASE_MANIFEST = REPORTS_DIR / "core9_v1_training_manifest_final.csv"
AUG_MANIFEST_ORIGINAL = REPORTS_DIR / "core9_stage3_wlasl_aug_training_manifest.csv"
AUG_MANIFEST_EXPANDED = REPORTS_DIR / "core9_stage3_wlasl_aug_training_manifest_expanded.csv"
SPLIT_POLICY = REPORTS_DIR / "core9_stage3_split_policy.csv"
LOCAL_TEST_MANIFEST = REPORTS_DIR / "core9_stage3_local_test_video_manifest.csv"
FULL9_MANIFEST = REPORTS_DIR / "core9_stage3_full9_eval_manifest.csv"
BEST_KNOWN_STACK = REPORTS_DIR / "core9_stage3_best_known_stack.json"
FROZEN_SINGLE_STACK = ROOT / "artifacts" / "core9_stage3" / "stage3_best_single_stack.json"
FROZEN_ENSEMBLE_STACK = ROOT / "artifacts" / "core9_stage3" / "stage3_best_ensemble_stack.json"
ARTIFACTS_DIR = ROOT / "artifacts" / "core9_stage3"
CLASS_NAMES = stage2.CLASS_NAMES
NUM_CLASSES = len(CLASS_NAMES)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 3 single-model convergence from stage2_run_s2_004")
    parser.add_argument("--run-id", required=True, help="Run identifier, e.g. s3_001")
    parser.add_argument("--base-run", default="stage2_run_s2_004")
    parser.add_argument("--folds", type=int, default=3)
    parser.add_argument("--model-family", default="bigru_attnpool", choices=["gru", "bigru", "bigru_meanpool", "bigru_attnpool", "bigru_meanmaxpool"])
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--head-type", choices=["linear", "arcface", "cosface"], default="arcface")
    parser.add_argument("--margin", type=float, default=0.3)
    parser.add_argument("--scale", type=float, default=30.0)
    parser.add_argument("--loss-family", choices=["ce", "focal"], default="focal")
    parser.add_argument("--focal-gamma", type=float, default=2.0)
    parser.add_argument("--class-weighting", choices=["on", "off"], default="on")
    parser.add_argument("--triplet-weight", type=float, default=0.0)
    parser.add_argument("--triplet-margin", type=float, default=0.3)
    parser.add_argument("--confusion-pair-weight", type=float, default=0.0)
    parser.add_argument("--confusion-pair-margin", type=float, default=0.5)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--gradient-clip-norm", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-epochs", type=int, default=140)
    parser.add_argument("--min-epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--min-delta", type=float, default=0.005)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--primary-change", default="stage3_wlasl_learn_work_aug_from_s2_004")
    parser.add_argument("--secondary-changes", default="repaired_split_policy")
    parser.add_argument("--reason", default="single_model_convergence_after_stage2_ensemble")
    parser.add_argument("--aug-manifest", default=str(AUG_MANIFEST_ORIGINAL), help="Path to augmentation manifest CSV")
    parser.add_argument("--max-retrain-epochs", type=int, default=0, help="Cap retrain epochs (0=use median)")
    parser.add_argument("--aug-classes", default="", help="Comma-separated list of classes to include from aug manifest (empty=all)")
    parser.add_argument("--sampler-mode", choices=["uniform", "class_balanced"], default="uniform", help="Sampling strategy: uniform=default shuffle, class_balanced=oversample minority classes")
    parser.add_argument("--class-weight-mode", choices=["standard", "sqrt", "mild"], default="standard", help="Class weight computation: standard=inverse freq, sqrt=sqrt(inverse freq), mild=log(inverse freq)")
    return parser.parse_args()


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _write_md(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


class _ListDataset:
    def __init__(self, items: list[dict[str, Any]]):
        self._items = items

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self._items[idx]


def _load_dataset_items(manifest_path: Path, split: str) -> list[dict[str, Any]]:
    dataset = Core9SequenceDataset(manifest_path=manifest_path, split=split, include_excluded=False)
    return [dataset[i] for i in range(len(dataset))]


def _load_base_items() -> list[dict[str, Any]]:
    return _load_dataset_items(BASE_MANIFEST, "train_dev") + _load_dataset_items(BASE_MANIFEST, "val")


def _load_aug_items(aug_manifest: Path | None = None) -> list[dict[str, Any]]:
    path = aug_manifest or AUG_MANIFEST_ORIGINAL
    if not path.exists() or path.stat().st_size == 0:
        return []
    return _load_dataset_items(path, "aug_train")


def _load_fold_assignments(expected_folds: int) -> dict[str, int]:
    rows = _read_csv(SPLIT_POLICY)
    assignments = {
        row["sample_id"]: int(row["stage3_cv_fold"])
        for row in rows
        if row["stage3_cv_fold"].strip()
    }
    unique_folds = sorted(set(assignments.values()))
    if unique_folds != list(range(expected_folds)):
        raise ValueError(f"split policy folds mismatch: expected 0..{expected_folds - 1}, got {unique_folds}")
    return assignments


def _resolve_device(device_arg: str) -> torch.device:
    if device_arg == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if device_arg == "auto" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _build_model(args: argparse.Namespace, device: torch.device) -> Stage2EmbeddingModel:
    model = Stage2EmbeddingModel(
        model_family=args.model_family,
        hidden_dim=args.hidden_dim,
        num_classes=NUM_CLASSES,
        dropout=args.dropout,
        head_type=args.head_type,
        margin=args.margin,
        scale=args.scale,
    ).to(device)
    base_checkpoint = ROOT / "artifacts" / "core9_strategy_reset" / args.base_run / "best.pt"
    ckpt = torch.load(base_checkpoint, map_location=device, weights_only=True)
    missing, unexpected = model.load_state_dict(ckpt["model_state_dict"], strict=False)
    if missing:
        print(f"  [warn] missing keys from base run init: {missing}")
    if unexpected:
        print(f"  [warn] unexpected keys from base run init: {unexpected}")
    return model


def _compute_class_weights_mode(labels: list[int], mode: str) -> torch.Tensor:
    """Compute class weights with different dampening modes."""
    counts: dict[int, int] = {}
    for lbl in labels:
        counts[lbl] = counts.get(lbl, 0) + 1
    total = len(labels)
    weights = []
    for i in range(NUM_CLASSES):
        c = counts.get(i, 1)
        raw = total / (NUM_CLASSES * c)
        if mode == "sqrt":
            weights.append(raw ** 0.5)
        elif mode == "mild":
            weights.append(1.0 + np.log(max(raw, 1.0)))
        else:
            weights.append(raw)
    w = np.array(weights, dtype=np.float32)
    w = w / w.mean()
    w = np.clip(w, None, 3.0)
    return torch.tensor(w, dtype=torch.float32)


def _build_balanced_sampler(labels: list[int]) -> WeightedRandomSampler:
    """Build a class-balanced sampler that oversamples minority classes."""
    counts = Counter(labels)
    total = len(labels)
    class_weight = {cls: total / cnt for cls, cnt in counts.items()}
    sample_weights = [class_weight[lbl] for lbl in labels]
    return WeightedRandomSampler(sample_weights, num_samples=len(labels), replacement=True)


def _build_criterion(args: argparse.Namespace, class_weights: torch.Tensor | None) -> nn.Module:
    if args.loss_family == "focal":
        return stage2.FocalLoss(gamma=args.focal_gamma, weight=class_weights)
    return nn.CrossEntropyLoss(weight=class_weights)


def _run_eval_script(stack_config: Path, manifest_path: Path, results_path: Path, summary_path: Path) -> dict[str, Any]:
    command = [
        sys.executable,
        str(ROOT / "scripts" / "core9_stage3_eval_stack.py"),
        "--stack-config", str(stack_config),
        "--manifest-path", str(manifest_path),
        "--results-path", str(results_path),
        "--summary-path", str(summary_path),
    ]
    proc = subprocess.run(command, capture_output=True, text=True, check=True)
    last_line = proc.stdout.strip().splitlines()[-1]
    return json.loads(last_line)


def _ensure_eval_results(stack_config: Path, manifest_path: Path, results_path: Path, summary_path: Path) -> dict[str, Any]:
    if results_path.exists() and summary_path.exists():
        return _pass_counts(results_path)
    return _run_eval_script(stack_config, manifest_path, results_path, summary_path)


def _pass_counts(results_path: Path) -> dict[str, int]:
    rows = _read_csv(results_path)
    passed = sum(1 for row in rows if row["pass_fail"] == "pass")
    return {"passed": passed, "failed": len(rows) - passed, "total": len(rows)}


def _update_best_known_stack(run_label: str, local_counts: dict[str, int], full9_counts: dict[str, int], stack_config_path: Path) -> dict[str, Any]:
    current = json.loads(BEST_KNOWN_STACK.read_text(encoding="utf-8")) if BEST_KNOWN_STACK.exists() else {}
    current_best_single = current.get("best_single", {})
    current_best_single_full9 = int(current_best_single.get("full9_passed", 0))
    current_best_single_local = int(current_best_single.get("local_test_passed", 0))
    current_best_single_total = current_best_single_full9 + current_best_single_local
    new_single_total = full9_counts["passed"] + local_counts["passed"]

    if new_single_total > current_best_single_total or (
        new_single_total == current_best_single_total and full9_counts["passed"] > current_best_single_full9
    ):
        current["best_single"] = {
            "run_reference": run_label,
            "stack_config_path": str(stack_config_path),
            "local_test_passed": local_counts["passed"],
            "local_test_total": local_counts["total"],
            "full9_passed": full9_counts["passed"],
            "full9_total": full9_counts["total"],
            "status": "updated_by_stage3_single_run",
        }

    ensemble_local_path = REPORTS_DIR / f"stage3_best_ensemble_s2_004_s2_003_{LOCAL_TEST_MANIFEST.stem}_results.csv"
    ensemble_full9_path = REPORTS_DIR / f"stage3_best_ensemble_s2_004_s2_003_{FULL9_MANIFEST.stem}_results.csv"
    ensemble_local_rows = _read_csv(ensemble_local_path) if ensemble_local_path.exists() else []
    ensemble_full9_rows = _read_csv(ensemble_full9_path) if ensemble_full9_path.exists() else []
    ensemble_local_passed = sum(1 for row in ensemble_local_rows if row["pass_fail"] == "pass")
    ensemble_full9_passed = sum(1 for row in ensemble_full9_rows if row["pass_fail"] == "pass")
    if current.get("best_ensemble"):
        current["best_ensemble"]["local_test_passed"] = ensemble_local_passed
        current["best_ensemble"]["local_test_total"] = len(ensemble_local_rows)
        current["best_ensemble"]["full9_passed"] = ensemble_full9_passed
        current["best_ensemble"]["full9_total"] = len(ensemble_full9_rows)

    best_single = current.get("best_single", {})
    single_total_score = int(best_single.get("local_test_passed", 0)) + int(best_single.get("full9_passed", 0))
    ensemble_total_score = ensemble_local_passed + ensemble_full9_passed
    if single_total_score > ensemble_total_score or (
        single_total_score == ensemble_total_score and int(best_single.get("full9_passed", 0)) > ensemble_full9_passed
    ):
        current["best_known_stack_type"] = "single"
    else:
        current["best_known_stack_type"] = "ensemble"
    current["timestamp"] = __import__("time").strftime("%Y-%m-%d %H:%M:%S")
    BEST_KNOWN_STACK.write_text(json.dumps(current, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return current


def main() -> int:
    args = parse_args()
    run_label = f"stage3_run_{args.run_id}"
    run_dir = ARTIFACTS_DIR / run_label
    run_dir.mkdir(parents=True, exist_ok=True)

    manifest_sha1 = stage2.sha1_file(BASE_MANIFEST)
    deterministic = stage2.set_seed(args.seed)
    device = _resolve_device(args.device)
    print(f"{'=' * 60}")
    print(f"  Stage 3 Training: {run_label}")
    print(f"  Device: {device} | Seed: {args.seed} | Deterministic: {deterministic}")
    print(f"  Base run: {args.base_run}")

    aug_manifest_path = Path(args.aug_manifest)
    base_items = _load_base_items()
    aug_items = _load_aug_items(aug_manifest_path)
    if args.aug_classes:
        allowed = set(c.strip().upper() for c in args.aug_classes.split(","))
        aug_items = [item for item in aug_items if CLASS_NAMES[int(item["y"].item())] in allowed]
    fold_assignments = _load_fold_assignments(args.folds)
    base_sample_ids = [str(item["sample_id"]) for item in base_items]
    base_labels = [int(item["y"].item()) for item in base_items]
    aug_labels = [int(item["y"].item()) for item in aug_items]
    print(f"  Base pool: {len(base_items)} | Aug train-only pool: {len(aug_items)}")
    print(f"  Base class distribution: {dict(sorted(Counter(CLASS_NAMES[label] for label in base_labels).items()))}")
    if aug_items:
        print(f"  Aug class distribution: {dict(sorted(Counter(CLASS_NAMES[label] for label in aug_labels).items()))}")

    triplet_loss = stage2.OnlineTripletLoss(margin=args.triplet_margin) if args.triplet_weight > 0 else None
    confusion_loss = stage2.ConfusionPairLoss(stage2.CONFUSION_PAIRS, margin=args.confusion_pair_margin, weight=1.0) if args.confusion_pair_weight > 0 else None

    fold_results = []
    epoch_history = []
    all_y_true: list[int] = []
    all_y_pred: list[int] = []

    for fold_idx in range(args.folds):
        val_idx = [idx for idx, sample_id in enumerate(base_sample_ids) if fold_assignments[sample_id] == fold_idx]
        train_idx = [idx for idx, sample_id in enumerate(base_sample_ids) if fold_assignments[sample_id] != fold_idx]
        train_items = [base_items[idx] for idx in train_idx] + aug_items
        val_items = [base_items[idx] for idx in val_idx]
        val_labels = {int(item["y"].item()) for item in val_items}
        print(f"  Fold {fold_idx}: train={len(train_items)} val={len(val_items)} missing_val={[CLASS_NAMES[idx] for idx in sorted(set(range(NUM_CLASSES)) - val_labels)]}")

        stage2.set_seed(args.seed + fold_idx)
        train_labels_fold = [int(item["y"].item()) for item in train_items]
        if args.class_weighting == "on":
            class_weights = _compute_class_weights_mode(train_labels_fold, args.class_weight_mode).to(device)
        else:
            class_weights = None
        criterion = _build_criterion(args, class_weights)
        model = _build_model(args, device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)

        if args.sampler_mode == "class_balanced":
            sampler = _build_balanced_sampler(train_labels_fold)
            train_loader = DataLoader(_ListDataset(train_items), batch_size=args.batch_size, sampler=sampler, num_workers=0, pin_memory=False, collate_fn=core9_sequence_collate)
        else:
            train_loader = DataLoader(_ListDataset(train_items), batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=False, collate_fn=core9_sequence_collate)
        val_loader = DataLoader(_ListDataset(val_items), batch_size=max(1, min(args.batch_size, len(val_items))), shuffle=False, num_workers=0, pin_memory=False, collate_fn=core9_sequence_collate)

        best_val_f1 = -1.0
        best_val_loss = float("inf")
        best_epoch = 0
        patience_counter = 0
        best_state = None

        for epoch in range(1, args.max_epochs + 1):
            train_metrics = stage2.train_one_epoch(
                model, train_loader, criterion, optimizer, device,
                args.gradient_clip_norm, triplet_loss, args.triplet_weight,
                confusion_loss, args.confusion_pair_weight,
            )
            val_result = stage2.evaluate_fold(model, val_loader, criterion, device)
            val_f1 = float(val_result["metrics"]["macro_f1"])
            epoch_history.append(
                {
                    "fold": fold_idx,
                    "epoch": epoch,
                    "train_loss": train_metrics["loss"],
                    "train_accuracy": train_metrics["accuracy"],
                    "train_macro_f1": train_metrics["macro_f1"],
                    "val_loss": val_result["metrics"]["loss"],
                    "val_accuracy": val_result["metrics"]["accuracy"],
                    "val_macro_f1": val_f1,
                }
            )

            improved = False
            if val_f1 > best_val_f1 + args.min_delta:
                improved = True
            elif abs(val_f1 - best_val_f1) < args.min_delta and float(val_result["metrics"]["loss"]) < best_val_loss:
                improved = True

            if improved:
                best_val_f1 = val_f1
                best_val_loss = float(val_result["metrics"]["loss"])
                best_epoch = epoch
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
                patience_counter = 0
            elif epoch >= args.min_epochs:
                patience_counter += 1

            if epoch % 20 == 0 or epoch == 1:
                print(f"    Fold {fold_idx} epoch {epoch:3d} | train_f1={train_metrics['macro_f1']:.4f} | val_f1={val_f1:.4f} | best={best_val_f1:.4f}@{best_epoch}")
            if epoch >= args.min_epochs and patience_counter >= args.patience:
                print(f"    Fold {fold_idx} early stopping at epoch {epoch}")
                break

        if best_state is not None:
            model.load_state_dict(best_state)
        final_result = stage2.evaluate_fold(model, val_loader, criterion, device)
        torch.save({
            "model_state_dict": model.state_dict(),
            "fold": fold_idx,
            "best_epoch": best_epoch,
            "val_metrics": final_result["metrics"],
        }, run_dir / f"fold{fold_idx}_best.pt")
        fold_results.append(
            {
                "fold": fold_idx,
                "best_epoch": best_epoch,
                "val_macro_f1": float(final_result["metrics"]["macro_f1"]),
                "val_accuracy": float(final_result["metrics"]["accuracy"]),
                "val_loss": float(final_result["metrics"]["loss"]),
                "per_class": final_result["per_class"],
                "pair_metrics": final_result["pair_metrics"],
            }
        )
        all_y_true.extend(final_result["y_true"])
        all_y_pred.extend(final_result["y_pred"])

    agg_confusion = stage2.compute_confusion_matrix(all_y_true, all_y_pred, NUM_CLASSES)
    agg_metrics = stage2.compute_classification_metrics(agg_confusion, 0.0, len(all_y_true))
    mean_val_f1 = float(np.mean([row["val_macro_f1"] for row in fold_results]))
    std_val_f1 = float(np.std([row["val_macro_f1"] for row in fold_results]))
    mean_val_acc = float(np.mean([row["val_accuracy"] for row in fold_results]))
    target_epochs = max(int(round(np.median([row["best_epoch"] for row in fold_results]))), 1)
    if args.max_retrain_epochs > 0:
        target_epochs = min(target_epochs, args.max_retrain_epochs)

    run_config = {
        "run_label": run_label,
        "base_run": args.base_run,
        "manifest_sha1": manifest_sha1,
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
        "min_epochs": args.min_epochs,
        "patience": args.patience,
        "folds": args.folds,
        "seed": args.seed,
        "full_retrain_epoch_policy": "median_best_fold_epoch_without_min_floor",
        "primary_change": args.primary_change,
        "secondary_changes": args.secondary_changes,
        "reason": args.reason,
        "augmentation_manifest": str(aug_manifest_path),
        "augmentation_sample_count": len(aug_items),
        "augmentation_class_filter": args.aug_classes if args.aug_classes else "all",
        "max_retrain_epochs": args.max_retrain_epochs,
        "sampler_mode": args.sampler_mode,
        "class_weight_mode": args.class_weight_mode,
        "split_policy": str(SPLIT_POLICY),
    }
    (run_dir / "run_config.json").write_text(json.dumps(run_config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"  Full retrain target epochs: {target_epochs}")
    stage2.set_seed(args.seed)
    model = _build_model(args, device)
    all_retrain_labels = base_labels + aug_labels
    if args.class_weighting == "on":
        class_weights = _compute_class_weights_mode(all_retrain_labels, args.class_weight_mode).to(device)
    else:
        class_weights = None
    criterion = _build_criterion(args, class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    if args.sampler_mode == "class_balanced":
        full_sampler = _build_balanced_sampler(all_retrain_labels)
        full_loader = DataLoader(_ListDataset(base_items + aug_items), batch_size=args.batch_size, sampler=full_sampler, num_workers=0, pin_memory=False, collate_fn=core9_sequence_collate)
    else:
        full_loader = DataLoader(_ListDataset(base_items + aug_items), batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=False, collate_fn=core9_sequence_collate)

    for epoch in range(1, target_epochs + 1):
        train_metrics = stage2.train_one_epoch(
            model, full_loader, criterion, optimizer, device,
            args.gradient_clip_norm, triplet_loss, args.triplet_weight,
            confusion_loss, args.confusion_pair_weight,
        )
        if epoch % 20 == 0 or epoch == target_epochs:
            print(f"    Full retrain epoch {epoch:3d} | train_f1={train_metrics['macro_f1']:.4f}")

    torch.save({
        "model_state_dict": model.state_dict(),
        "epoch": target_epochs,
        "run_label": run_label,
        "head_type": args.head_type,
        "model_family": args.model_family,
        "hidden_dim": args.hidden_dim,
        "dropout": args.dropout,
        "num_classes": NUM_CLASSES,
        "base_run": args.base_run,
    }, run_dir / "best.pt")

    per_class_rows = []
    tp = np.diag(agg_confusion).astype(np.float64)
    true_sup = agg_confusion.sum(axis=1).astype(np.float64)
    pred_sup = agg_confusion.sum(axis=0).astype(np.float64)
    prec = np.divide(tp, pred_sup, out=np.zeros_like(tp), where=pred_sup > 0)
    rec = np.divide(tp, true_sup, out=np.zeros_like(tp), where=true_sup > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros_like(tp), where=(prec + rec) > 0)
    for idx, name in enumerate(CLASS_NAMES):
        per_class_rows.append({
            "gloss": name,
            "class_index_9": idx,
            "support": int(true_sup[idx]),
            "precision": float(prec[idx]),
            "recall": float(rec[idx]),
            "f1": float(f1[idx]),
        })
    _write_csv(REPORTS_DIR / f"{run_label}_metrics.csv", epoch_history)
    _write_csv(REPORTS_DIR / f"{run_label}_per_class.csv", per_class_rows)
    conf_rows = []
    for i, name_i in enumerate(CLASS_NAMES):
        conf_row = {"true_label": name_i}
        for j, name_j in enumerate(CLASS_NAMES):
            conf_row[f"pred_{name_j}"] = int(agg_confusion[i, j])
        conf_rows.append(conf_row)
    _write_csv(REPORTS_DIR / f"{run_label}_confusion_matrix_raw.csv", conf_rows)

    stack_config = run_dir / "stack_config.json"
    stack_config.write_text(json.dumps({
        "stack_id": run_label,
        "stack_type": "single",
        "run_reference": run_label,
        "threshold": 0.25,
        "stability_ratio_min": 0.35,
        "false_trigger_ratio_max": 0.60,
        "decision_mode": "accepted_majority",
        "default_manifest_path": str(FULL9_MANIFEST),
        "notes": "stage3 single-model convergence candidate",
    }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    local_single_results = REPORTS_DIR / f"{run_label}_{LOCAL_TEST_MANIFEST.stem}_results.csv"
    local_single_summary = REPORTS_DIR / f"{run_label}_{LOCAL_TEST_MANIFEST.stem}_summary.md"
    full9_single_results = REPORTS_DIR / f"{run_label}_{FULL9_MANIFEST.stem}_results.csv"
    full9_single_summary = REPORTS_DIR / f"{run_label}_{FULL9_MANIFEST.stem}_summary.md"
    _run_eval_script(stack_config, LOCAL_TEST_MANIFEST, local_single_results, local_single_summary)
    _run_eval_script(stack_config, FULL9_MANIFEST, full9_single_results, full9_single_summary)

    frozen_ensemble_local_results = REPORTS_DIR / f"stage3_best_ensemble_s2_004_s2_003_{LOCAL_TEST_MANIFEST.stem}_results.csv"
    frozen_ensemble_local_summary = REPORTS_DIR / f"stage3_best_ensemble_s2_004_s2_003_{LOCAL_TEST_MANIFEST.stem}_summary.md"
    frozen_ensemble_full9_results = REPORTS_DIR / f"stage3_best_ensemble_s2_004_s2_003_{FULL9_MANIFEST.stem}_results.csv"
    frozen_ensemble_full9_summary = REPORTS_DIR / f"stage3_best_ensemble_s2_004_s2_003_{FULL9_MANIFEST.stem}_summary.md"
    _ensure_eval_results(FROZEN_ENSEMBLE_STACK, LOCAL_TEST_MANIFEST, frozen_ensemble_local_results, frozen_ensemble_local_summary)
    _ensure_eval_results(FROZEN_ENSEMBLE_STACK, FULL9_MANIFEST, frozen_ensemble_full9_results, frozen_ensemble_full9_summary)

    local_counts = _pass_counts(local_single_results)
    full9_counts = _pass_counts(full9_single_results)
    best_known = _update_best_known_stack(run_label, local_counts, full9_counts, stack_config)

    run_result = {
        "run_label": run_label,
        "base_run": args.base_run,
        "mode": "stage3_crossval_with_train_only_augmentation",
        "folds": args.folds,
        "mean_val_macro_f1": mean_val_f1,
        "std_val_macro_f1": std_val_f1,
        "mean_val_accuracy": mean_val_acc,
        "aggregated_macro_f1": float(agg_metrics["macro_f1"]),
        "aggregated_accuracy": float(agg_metrics["accuracy"]),
        "target_epochs": target_epochs,
        "augmentation_sample_count": len(aug_items),
        "fold_results": fold_results,
        "local_test_eval": local_counts,
        "full9_eval": full9_counts,
        "best_known_stack_type_after_run": best_known.get("best_known_stack_type", "ensemble"),
    }
    (run_dir / "run_result.json").write_text(json.dumps(run_result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    summary_lines = [
        f"# {run_label} Summary",
        "",
        f"- base_run: `{args.base_run}`",
        f"- augmentation_manifest: `{aug_manifest_path}`",
        f"- augmentation_sample_count: `{len(aug_items)}`",
        f"- split_policy: `{SPLIT_POLICY}`",
        f"- mean_val_macro_f1: `{mean_val_f1:.4f}` ± `{std_val_f1:.4f}`",
        f"- aggregated_macro_f1: `{agg_metrics['macro_f1']:.4f}`",
        f"- aggregated_accuracy: `{agg_metrics['accuracy']:.4f}`",
        f"- local_test_eval: `{local_counts['passed']}/{local_counts['total']}`",
        f"- full9_eval: `{full9_counts['passed']}/{full9_counts['total']}`",
        f"- best_known_stack_type_after_run: `{best_known.get('best_known_stack_type', 'ensemble')}`",
        "",
        "## Fold Results",
        "",
        "| Fold | val_macro_f1 | val_accuracy | best_epoch |",
        "|------|-------------|-------------|------------|",
    ]
    for row in fold_results:
        summary_lines.append(f"| {row['fold']} | {row['val_macro_f1']:.4f} | {row['val_accuracy']:.4f} | {row['best_epoch']} |")
    _write_md(REPORTS_DIR / f"{run_label}_summary.md", summary_lines)

    issue_lines = [
        f"# {run_label} Issues",
        "",
    ]
    if full9_counts["passed"] < full9_counts["total"]:
        issue_lines.append(f"- full9 single-model eval remains below full pass at `{full9_counts['passed']}/{full9_counts['total']}`.")
    if local_counts["passed"] < local_counts["total"]:
        issue_lines.append(f"- local test_video single-model eval remains below full pass at `{local_counts['passed']}/{local_counts['total']}`.")
    if len(aug_items) == 0:
        issue_lines.append("- no external WLASL augmentation samples were available; Stage 3 is data-limited.")
    if len(issue_lines) == 2:
        issue_lines.append("- none")
    _write_md(REPORTS_DIR / f"{run_label}_issues.md", issue_lines)

    next_step_lines = [
        f"# {run_label} Next Step",
        "",
    ]
    if full9_counts["passed"] >= full9_counts["total"] and local_counts["passed"] >= local_counts["total"]:
        next_step_lines.append("- promote the single-model stack to best-known if deployment constraints prefer one checkpoint over the ensemble.")
    else:
        next_step_lines.append("- if single-model full9 remains below ensemble, try one follow-up run with the same augmentation plus a low confusion-pair loss within the s2_004 family.")
    _write_md(REPORTS_DIR / f"{run_label}_next_step.md", next_step_lines)

    print(REPORTS_DIR / f"{run_label}_summary.md")
    print(REPORTS_DIR / f"{run_label}_issues.md")
    print(REPORTS_DIR / f"{run_label}_next_step.md")
    print(run_dir / "run_result.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())