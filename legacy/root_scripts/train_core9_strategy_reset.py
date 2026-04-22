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

from data.core9_sequence_collate import core9_sequence_collate
from data.core9_sequence_dataset import Core9SequenceDataset, load_core9_training_manifest
from training.core9_metrics import (
    compute_classification_metrics,
    compute_confusion_matrix,
    confusion_matrix_to_rows,
    format_warning_tags,
)
from training.core9_strategy_reset_model import (
    Core9BiGRUAttentionPoolStrategyReset,
    Core9BiGRUMeanPoolStrategyReset,
    Core9BiGRUMeanMaxPoolStrategyReset,
    Core9BiGRUStrategyReset,
    Core9GRUStrategyReset,
)


MANIFEST_PATH = ROOT / "reports" / "core9_v1_training_manifest_final.csv"
REPORTS_DIR = ROOT / "reports"
ARTIFACTS_DIR = ROOT / "artifacts" / "core9_strategy_reset"
STRATEGY_CHANGE_LOG = REPORTS_DIR / "core9_strategy_reset_change_log.csv"
GLOBAL_CHANGE_LOG = REPORTS_DIR / "core9_autorun_change_log.csv"
SESSION_SUMMARY = REPORTS_DIR / "core9_autorun_session_summary.md"
NUM_CLASSES = 9
CLASS_NAMES = [
    "TEACHER",
    "STUDENT",
    "FAMILY",
    "WANT",
    "GO",
    "LEARN",
    "STUDY",
    "WORK",
    "SCHOOL",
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
    parser = argparse.ArgumentParser(description="Core9 strategy reset trainer")
    parser.add_argument("--run-id", default="001")
    parser.add_argument("--model-family", choices=["gru", "bigru", "bigru_meanpool", "bigru_attnpool", "bigru_meanmaxpool"], default="gru")
    parser.add_argument("--parent-run", required=True)
    parser.add_argument("--primary-change", required=True)
    parser.add_argument("--secondary-changes", default="none")
    parser.add_argument("--reason", required=True)
    parser.add_argument("--expected-success-signal", required=True)
    parser.add_argument("--rollback-condition", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--min-epochs", type=int, default=5)
    parser.add_argument("--max-epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--min-delta", type=float, default=0.01)
    parser.add_argument("--gradient-clip-norm", type=float, default=1.0)
    parser.add_argument("--class-weighting", choices=["off", "on"], default="off")
    parser.add_argument("--loss-family", choices=["ce", "focal"], default="ce")
    parser.add_argument("--focal-gamma", type=float, default=2.0)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    return parser.parse_args()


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
    deterministic = True
    try:
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except Exception:
        deterministic = False
    return deterministic


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if device_arg == "cpu":
        return torch.device("cpu")
    if device_arg == "auto" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def build_loader(split: str, batch_size: int, shuffle: bool) -> tuple[Core9SequenceDataset, DataLoader]:
    dataset = Core9SequenceDataset(manifest_path=MANIFEST_PATH, split=split, include_excluded=False)
    loader = DataLoader(
        dataset,
        batch_size=min(batch_size, max(1, len(dataset))) if len(dataset) else batch_size,
        shuffle=shuffle if len(dataset) > 0 else False,
        num_workers=0,
        pin_memory=False,
        persistent_workers=False,
        collate_fn=core9_sequence_collate,
    )
    return dataset, loader


def compute_class_weights() -> torch.Tensor:
    rows = load_core9_training_manifest(MANIFEST_PATH, split="train_dev", include_excluded=False)
    counts: dict[int, int] = {}
    for row in rows:
        counts[row.class_index_9] = counts.get(row.class_index_9, 0) + 1
    total = sum(counts.values())
    weights = []
    for class_idx in range(NUM_CLASSES):
        count = counts.get(class_idx, 1)
        weights.append(total / (NUM_CLASSES * count))
    weights_np = np.array(weights, dtype=np.float32)
    weights_np = weights_np / weights_np.mean()
    weights_np = np.clip(weights_np, None, 3.0)
    return torch.tensor(weights_np, dtype=torch.float32)


def evaluate(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device, split: str) -> dict[str, Any]:
    model.eval()
    total_loss = 0.0
    total_samples = 0
    y_true: list[int] = []
    y_pred: list[int] = []
    warning_tags: set[str] = set()
    group_records: dict[str, dict[str, Any]] = defaultdict(lambda: {"y_true": [], "y_pred": [], "loss_sum": 0.0, "sample_count": 0})

    with torch.no_grad():
        for batch in loader:
            x = batch["x"].to(device=device, dtype=torch.float32)
            mask = batch["temporal_mask"].to(device=device)
            labels = batch["y"].to(device=device)
            logits = model(x, mask)
            loss = criterion(logits, labels)
            preds = logits.argmax(dim=1)
            batch_size = labels.shape[0]
            total_loss += float(loss.item()) * batch_size
            total_samples += batch_size
            truths = labels.cpu().tolist()
            pred_list = preds.cpu().tolist()
            y_true.extend(truths)
            y_pred.extend(pred_list)
            for truth, pred, review_flag in zip(truths, pred_list, batch["review_flag"].tolist()):
                tag = "review" if review_flag == 1 else "stable"
                group_records[tag]["y_true"].append(truth)
                group_records[tag]["y_pred"].append(pred)
                group_records[tag]["sample_count"] += 1
                group_records[tag]["loss_sum"] += float(loss.item())

    confusion = compute_confusion_matrix(y_true, y_pred, NUM_CLASSES)
    metrics = compute_classification_metrics(confusion, total_loss, total_samples)

    per_class_rows: list[dict[str, Any]] = []
    tp = np.diag(confusion).astype(np.float64)
    pred_support = confusion.sum(axis=0).astype(np.float64)
    true_support = confusion.sum(axis=1).astype(np.float64)
    precision = np.divide(tp, pred_support, out=np.zeros_like(tp), where=pred_support > 0)
    recall = np.divide(tp, true_support, out=np.zeros_like(tp), where=true_support > 0)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros_like(tp), where=(precision + recall) > 0)
    for class_idx, gloss in enumerate(CLASS_NAMES):
        tags: set[str] = set()
        if split in {"val", "test"} and int(true_support[class_idx]) == 0:
            tags.add("warning_zero_support_in_split")
            warning_tags.add("warning_zero_support_in_split")
        per_class_rows.append(
            {
                "split": split,
                "gloss": gloss,
                "class_index_9": class_idx,
                "support": int(true_support[class_idx]),
                "precision": float(precision[class_idx]),
                "recall": float(recall[class_idx]),
                "f1": float(f1[class_idx]),
                "group_tag": "stable",
                "warning_tags": format_warning_tags(tags),
            }
        )

    review_rows: list[dict[str, Any]] = []
    stable_macro = 0.0
    for tag in ["stable", "review"]:
        record = group_records[tag]
        if record["sample_count"] == 0:
            warning_tags.add("warning_zero_samples_in_group")
            review_rows.append(
                {
                    "group_tag": tag,
                    "split": split,
                    "sample_count": 0,
                    "accuracy": 0.0,
                    "macro_f1": 0.0,
                    "loss": 0.0,
                    "warning_tags": "warning_zero_samples_in_group",
                }
            )
            continue
        group_conf = compute_confusion_matrix(record["y_true"], record["y_pred"], NUM_CLASSES)
        group_metrics = compute_classification_metrics(group_conf, record["loss_sum"], record["sample_count"])
        if tag == "stable":
            stable_macro = group_metrics["macro_f1"]
        review_rows.append(
            {
                "group_tag": tag,
                "split": split,
                "sample_count": record["sample_count"],
                "accuracy": group_metrics["accuracy"],
                "macro_f1": group_metrics["macro_f1"],
                "loss": group_metrics["loss"],
                "warning_tags": "none",
            }
        )

    return {
        "metrics": metrics,
        "confusion": confusion,
        "per_class_rows": per_class_rows,
        "review_split_rows": review_rows,
        "warning_tags": format_warning_tags(warning_tags),
        "stable_macro_f1": stable_macro,
    }


def train_one_epoch(model: nn.Module, loader: DataLoader, criterion: nn.Module, optimizer: torch.optim.Optimizer, device: torch.device, clip_norm: float) -> dict[str, float]:
    model.train()
    total_loss = 0.0
    total_samples = 0
    y_true: list[int] = []
    y_pred: list[int] = []
    for batch in loader:
        x = batch["x"].to(device=device, dtype=torch.float32)
        mask = batch["temporal_mask"].to(device=device)
        labels = batch["y"].to(device=device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(x, mask)
        loss = criterion(logits, labels)
        loss.backward()
        if clip_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
        optimizer.step()
        preds = logits.argmax(dim=1)
        bs = labels.shape[0]
        total_loss += float(loss.item()) * bs
        total_samples += bs
        y_true.extend(labels.cpu().tolist())
        y_pred.extend(preds.cpu().tolist())
    confusion = compute_confusion_matrix(y_true, y_pred, NUM_CLASSES)
    return compute_classification_metrics(confusion, total_loss, total_samples)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_md(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def append_csv_row(path: Path, row: dict[str, Any], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists() and path.stat().st_size > 0
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not exists:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in fieldnames})


def main() -> int:
    args = parse_args()
    run_label = f"strategy_reset_run_{args.run_id}"
    run_dir = ARTIFACTS_DIR / run_label
    run_dir.mkdir(parents=True, exist_ok=True)
    deterministic_backend = set_seed(args.seed)
    device = resolve_device(args.device)

    manifest_sha1 = sha1_file(MANIFEST_PATH)
    train_dataset, train_loader = build_loader("train_dev", args.batch_size, shuffle=True)
    val_dataset, val_loader = build_loader("val", args.batch_size, shuffle=False)

    if args.model_family == "bigru":
        model = Core9BiGRUStrategyReset(hidden_dim=args.hidden_dim, num_classes=NUM_CLASSES, dropout=args.dropout).to(device)
    elif args.model_family == "bigru_meanpool":
        model = Core9BiGRUMeanPoolStrategyReset(hidden_dim=args.hidden_dim, num_classes=NUM_CLASSES, dropout=args.dropout).to(device)
    elif args.model_family == "bigru_meanmaxpool":
        model = Core9BiGRUMeanMaxPoolStrategyReset(hidden_dim=args.hidden_dim, num_classes=NUM_CLASSES, dropout=args.dropout).to(device)
    elif args.model_family == "bigru_attnpool":
        model = Core9BiGRUAttentionPoolStrategyReset(hidden_dim=args.hidden_dim, num_classes=NUM_CLASSES, dropout=args.dropout).to(device)
    else:
        model = Core9GRUStrategyReset(hidden_dim=args.hidden_dim, num_classes=NUM_CLASSES, dropout=args.dropout).to(device)
    class_weights = compute_class_weights().to(device) if args.class_weighting == "on" else None
    if args.loss_family == "focal":
        criterion = FocalLoss(gamma=args.focal_gamma, weight=class_weights)
    else:
        criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)

    best_val: dict[str, float] | None = None
    best_epoch = 0
    best_train: dict[str, float] | None = None
    patience = 0
    epoch_rows: list[dict[str, Any]] = []
    issues: list[str] = []
    best_path = run_dir / "best.pt"
    last_path = run_dir / "last.pt"

    for epoch in range(1, args.max_epochs + 1):
        train_metrics = train_one_epoch(model, train_loader, criterion, optimizer, device, args.gradient_clip_norm)
        val_result = evaluate(model, val_loader, criterion, device, "val")
        val_metrics = val_result["metrics"]
        epoch_rows.append(
            {
                "epoch": epoch,
                "train_loss": train_metrics["loss"],
                "train_accuracy": train_metrics["accuracy"],
                "train_macro_f1": train_metrics["macro_f1"],
                "val_loss": val_metrics["loss"],
                "val_accuracy": val_metrics["accuracy"],
                "val_macro_f1": val_metrics["macro_f1"],
            }
        )
        improved = False
        if best_val is None:
            improved = True
        elif val_metrics["macro_f1"] >= best_val["macro_f1"] + args.min_delta:
            improved = True
        elif abs(val_metrics["macro_f1"] - best_val["macro_f1"]) < args.min_delta and val_metrics["loss"] < best_val["loss"]:
            improved = True
        if improved:
            best_val = dict(val_metrics)
            best_train = dict(train_metrics)
            best_epoch = epoch
            torch.save({"model_state_dict": model.state_dict(), "epoch": epoch, "val_metrics": val_metrics}, best_path)
            patience = 0
        elif epoch >= args.min_epochs:
            patience += 1
        if epoch >= args.min_epochs and patience >= args.patience:
            issues.append("early_stopping_triggered")
            break

    if best_val is None or best_train is None:
        raise RuntimeError("strategy reset run failed to produce any valid epoch")

    torch.save({"model_state_dict": model.state_dict(), "epoch": len(epoch_rows), "val_metrics": best_val}, last_path)
    checkpoint = torch.load(best_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    val_result = evaluate(model, val_loader, criterion, device, "val")

    metrics_path = REPORTS_DIR / f"{run_label}_metrics.csv"
    summary_path = REPORTS_DIR / f"{run_label}_summary.md"
    issues_path = REPORTS_DIR / f"{run_label}_issues.md"
    confusion_raw_path = REPORTS_DIR / f"{run_label}_confusion_matrix_raw.csv"
    confusion_norm_path = REPORTS_DIR / f"{run_label}_confusion_matrix_norm.csv"
    per_class_path = REPORTS_DIR / f"{run_label}_per_class.csv"
    review_split_path = REPORTS_DIR / f"{run_label}_review_split_summary.csv"

    write_csv(metrics_path, epoch_rows)
    write_csv(confusion_raw_path, confusion_matrix_to_rows(val_result["confusion"], CLASS_NAMES, normalize=False))
    write_csv(confusion_norm_path, confusion_matrix_to_rows(val_result["confusion"], CLASS_NAMES, normalize=True))
    write_csv(per_class_path, val_result["per_class_rows"])
    write_csv(review_split_path, val_result["review_split_rows"])

    run_config = {
        "run_label": run_label,
        "parent_run": args.parent_run,
        "manifest_path": str(MANIFEST_PATH),
        "manifest_sha1": manifest_sha1,
        "model_family": f"{args.model_family}_strategy_reset",
        "seed": args.seed,
        "device": str(device),
        "optimizer": "AdamW",
        "learning_rate": args.learning_rate,
        "batch_size": args.batch_size,
        "weight_decay": args.weight_decay,
        "dropout": args.dropout,
        "hidden_dim": args.hidden_dim,
        "class_weighting": args.class_weighting,
        "max_epochs": args.max_epochs,
        "min_epochs": args.min_epochs,
        "patience": args.patience,
        "min_delta": args.min_delta,
        "gradient_clip_norm": args.gradient_clip_norm,
        "loss_family": args.loss_family,
        "focal_gamma": args.focal_gamma,
        "deterministic_backend": deterministic_backend,
    }
    (run_dir / "run_config.json").write_text(json.dumps(run_config, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")

    run_result = {
        "run_label": run_label,
        "parent_run": args.parent_run,
        "effective_run": True,
        "best_epoch": best_epoch,
        "best_val_macro_f1_all": val_result["metrics"]["macro_f1"],
        "best_val_macro_f1_stable": val_result["stable_macro_f1"],
        "best_val_accuracy_all": val_result["metrics"]["accuracy"],
        "best_val_loss": val_result["metrics"]["loss"],
        "warning_tags": val_result["warning_tags"],
        "manual_intervention_required": False,
    }
    (run_dir / "run_result.json").write_text(json.dumps(run_result, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")

    summary_lines = [
        f"# {run_label} Summary",
        "",
        f"- parent_run: `{args.parent_run}`",
        f"- model_family: `{args.model_family}_strategy_reset`",
        f"- manifest_sha1: `{manifest_sha1}`",
        f"- primary_change_this_run: `{args.primary_change}`",
        f"- secondary_changes: `{args.secondary_changes}`",
        f"- best_epoch: `{best_epoch}`",
        f"- best_val_macro_f1_all: `{val_result['metrics']['macro_f1']:.4f}`",
        f"- best_val_accuracy_all: `{val_result['metrics']['accuracy']:.4f}`",
        f"- best_val_macro_f1_stable: `{val_result['stable_macro_f1']:.4f}`",
        f"- warning_tags: `{val_result['warning_tags']}`",
        "- effective_run: `yes`",
        "- updated_strategy_best: `pending_comparison`",
    ]
    write_md(summary_path, summary_lines)
    issue_lines = ["# Issues", "", "- issue_type: `none`", "- severity: `info`", "- affects_phase_gate: `no`", "- requires_manual_intervention: `no`", "- recommended_action: `compare_against_global_best_then_choose_obs_eval_or_next_reset_run`"]
    if issues:
        issue_lines = ["# Issues", ""]
        for issue in issues:
            issue_lines += [f"- issue_type: `{issue}`", "- severity: `info`", "- affects_phase_gate: `no`", "- requires_manual_intervention: `no`", "- recommended_action: `continue_strategy_reset_evaluation`", ""]
    write_md(issues_path, issue_lines)

    append_csv_row(
        STRATEGY_CHANGE_LOG,
        {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "strategy_reset_branch": run_label,
            "parent_run": args.parent_run,
            "change_scope": "model_family",
            "primary_change": args.primary_change,
            "secondary_changes": args.secondary_changes,
            "reason": args.reason,
            "expected_success_signal": args.expected_success_signal,
            "rollback_condition": args.rollback_condition,
            "result_summary": f"val_macro_f1_all={val_result['metrics']['macro_f1']:.4f};val_macro_f1_stable={val_result['stable_macro_f1']:.4f};val_accuracy_all={val_result['metrics']['accuracy']:.4f}",
            "updated_strategy_best": "yes",
            "obs_eval_pass_count": "",
            "manual_intervention_required": "no",
        },
        [
            "timestamp",
            "strategy_reset_branch",
            "parent_run",
            "change_scope",
            "primary_change",
            "secondary_changes",
            "reason",
            "expected_success_signal",
            "rollback_condition",
            "result_summary",
            "updated_strategy_best",
            "obs_eval_pass_count",
            "manual_intervention_required",
        ],
    )

    print(summary_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
