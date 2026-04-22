from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import sys
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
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
from training import (
    Core9PoolingBaseline,
    compute_classification_metrics,
    compute_confusion_matrix,
    confusion_matrix_to_rows,
    format_warning_tags,
)


MANIFEST_PATH = ROOT / "reports" / "core9_v1_training_manifest_final.csv"
REPORTS_DIR = ROOT / "reports"
ARTIFACTS_DIR = ROOT / "artifacts" / "core9"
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
PHASE_BUDGETS = {0: 3, 1: 6, 2: 4, 3: 3, 4: 2}
PHASE_TIME_LIMIT_MINUTES = {0: 20, 1: 45, 2: 60, 3: 60, 4: 45}
SESSION_SUMMARY_PATH = REPORTS_DIR / "core9_autorun_session_summary.md"
CHANGE_LOG_PATH = REPORTS_DIR / "core9_autorun_change_log.csv"


@dataclass
class RunConfig:
    phase: int
    run_id: str
    manifest_path: str
    manifest_sha1: str
    seed: int
    device: str
    optimizer: str
    learning_rate: float
    batch_size: int
    weight_decay: float
    dropout: float
    hidden_dim: int
    scheduler: str
    label_smoothing: float
    class_weighting: str
    gradient_clip_norm: float
    max_epochs: int
    min_epochs: int
    early_stopping_patience: int
    early_stopping_min_delta: float
    num_workers: int
    pin_memory: bool
    persistent_workers: bool
    deterministic_backend: bool
    determinism_partial_only: bool


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Core9 baseline trainer")
    parser.add_argument("--phase", type=int, choices=range(0, 5), default=0)
    parser.add_argument("--phase-end", action="store_true")
    parser.add_argument("--run-id", default="auto")
    parser.add_argument("--resume-auto", action="store_true")
    parser.add_argument("--parent-run", default="")
    parser.add_argument("--primary-change-label", default="")
    parser.add_argument("--secondary-changes-label", default="none")
    parser.add_argument("--reason-for-change", default="")
    parser.add_argument("--expected-success-signal", default="")
    parser.add_argument("--recommended-resume-action", default="")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--early-stopping-patience", type=int, default=8)
    parser.add_argument("--early-stopping-min-delta", type=float, default=0.01)
    parser.add_argument("--min-epochs", type=int, default=5)
    parser.add_argument("--max-epochs", type=int, default=30)
    parser.add_argument("--scheduler", choices=["none", "cosine", "step"], default="none")
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--class-weighting", choices=["off", "on"], default="off")
    parser.add_argument("--gradient-clip-norm", type=float, default=1.0)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--pin-memory", choices=["auto", "on", "off"], default="auto")
    parser.add_argument("--persistent-workers", choices=["auto", "on", "off"], default="auto")
    parser.add_argument("--wall-clock-minutes", type=int, default=None)
    parser.add_argument("--session-wall-clock-hours", type=float, default=6.0)
    return parser.parse_args()


def sha1_file(path: Path) -> str:
    digest = hashlib.sha1()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def path_modified_time(path: Path) -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(path.stat().st_mtime))


def set_seed(seed: int) -> bool:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    deterministic_backend = True
    try:
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except Exception:
        deterministic_backend = False
    return deterministic_backend


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if device_arg == "cpu":
        return torch.device("cpu")
    if device_arg == "auto" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def resolve_loader_flags(device: torch.device, num_workers: int, pin_memory_arg: str, persistent_workers_arg: str) -> tuple[bool, bool]:
    if pin_memory_arg == "auto":
        pin_memory = device.type == "cuda"
    else:
        pin_memory = pin_memory_arg == "on"
    if device.type == "cpu":
        pin_memory = False

    if persistent_workers_arg == "auto":
        persistent_workers = num_workers > 0
    else:
        persistent_workers = persistent_workers_arg == "on"
    if num_workers == 0:
        persistent_workers = False
    return pin_memory, persistent_workers


def load_manifest_rows(split: str | None = None) -> list[Any]:
    return load_core9_training_manifest(MANIFEST_PATH, split=split, include_excluded=False)


def build_loader(split: str, batch_size: int, num_workers: int, pin_memory: bool, persistent_workers: bool, shuffle: bool) -> tuple[Core9SequenceDataset, DataLoader]:
    dataset = Core9SequenceDataset(manifest_path=MANIFEST_PATH, split=split, include_excluded=False)
    loader = DataLoader(
        dataset,
        batch_size=min(batch_size, max(1, len(dataset))) if len(dataset) else batch_size,
        shuffle=shuffle if len(dataset) > 0 else False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
        collate_fn=core9_sequence_collate,
    )
    return dataset, loader


def compute_class_weights(rows: list[Any]) -> torch.Tensor:
    counts = Counter(row.class_index_9 for row in rows if row.experiment_split == "train_dev")
    total = sum(counts.values())
    weights = []
    for class_idx in range(NUM_CLASSES):
        count = counts.get(class_idx, 1)
        weights.append(total / (NUM_CLASSES * count))
    weights_np = np.array(weights, dtype=np.float32)
    weights_np = weights_np / weights_np.mean()
    weights_np = np.clip(weights_np, None, 3.0)
    return torch.tensor(weights_np, dtype=torch.float32)


def scan_existing_run_results() -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    if not ARTIFACTS_DIR.exists():
        return results
    for path in ARTIFACTS_DIR.glob("phase*_run_*/run_result.json"):
        try:
            results.append(json.loads(path.read_text(encoding="utf-8")))
        except Exception:
            continue
    return sorted(results, key=lambda item: (item["phase"], item["run_id"]))


def next_run_id(phase: int) -> str:
    existing = scan_existing_run_results()
    phase_ids = [int(item["run_id"]) for item in existing if item["phase"] == phase and str(item["run_id"]).isdigit()]
    return f"{(max(phase_ids) + 1) if phase_ids else 1:03d}"


def compare_runs(candidate: dict[str, Any], incumbent: dict[str, Any] | None) -> bool:
    if incumbent is None:
        return True
    cand_f1 = float(candidate["best_val_macro_f1_all"])
    inc_f1 = float(incumbent["best_val_macro_f1_all"])
    cand_stable = float(candidate["best_val_macro_f1_stable"])
    inc_stable = float(incumbent["best_val_macro_f1_stable"])
    cand_loss = float(candidate["best_val_loss"])
    inc_loss = float(incumbent["best_val_loss"])

    if cand_stable < inc_stable - 0.01:
        return False
    if cand_f1 >= inc_f1 + 0.01:
        return True
    if abs(cand_f1 - inc_f1) < 0.01 and cand_loss < inc_loss:
        return True
    return False


def find_global_best(run_results: list[dict[str, Any]]) -> dict[str, Any] | None:
    best: dict[str, Any] | None = None
    for result in run_results:
        if not result.get("effective_run"):
            continue
        if compare_runs(result, best):
            best = result
    return best


def find_phase_best(run_results: list[dict[str, Any]], phase: int) -> dict[str, Any] | None:
    best: dict[str, Any] | None = None
    for result in run_results:
        if result.get("phase") != phase or not result.get("effective_run"):
            continue
        if compare_runs(result, best):
            best = result
    return best


def count_consecutive_no_improvement(run_results: list[dict[str, Any]], phase: int) -> int:
    ordered = [r for r in run_results if r.get("phase") == phase and r.get("effective_run")]
    count = 0
    for result in reversed(ordered):
        if result.get("improved"):
            break
        count += 1
    return count


def count_consecutive_above_random(run_results: list[dict[str, Any]]) -> int:
    count = 0
    for result in reversed([r for r in run_results if r.get("effective_run")]):
        if result.get("above_random_gate"):
            count += 1
        else:
            break
    return count


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys()) if rows else []
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if fieldnames:
            writer.writeheader()
            writer.writerows(rows)
        else:
            f.write("")


def summarize_split_counts(rows: list[Any]) -> dict[str, int]:
    counts = Counter(row.experiment_split for row in rows)
    return {split: counts.get(split, 0) for split in ["train_dev", "val", "test"]}


def stable_tag_from_batch(batch: dict[str, Any]) -> list[str]:
    return ["review" if flag == 1 else "stable" for flag in batch["split_caveat_gloss"].tolist()]


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    split_name: str,
) -> dict[str, Any]:
    model.eval()
    total_loss = 0.0
    total_samples = 0
    y_true: list[int] = []
    y_pred: list[int] = []
    per_class_meta: dict[int, dict[str, str]] = {}
    group_records: dict[tuple[str, str], dict[str, Any]] = defaultdict(
        lambda: {"loss_sum": 0.0, "y_true": [], "y_pred": [], "sample_count": 0, "warnings": set()}
    )
    warning_tags: set[str] = set()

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
            y_true.extend(labels.cpu().tolist())
            y_pred.extend(preds.cpu().tolist())

            group_tags = stable_tag_from_batch(batch)
            for truth, pred, gloss, group_tag in zip(labels.cpu().tolist(), preds.cpu().tolist(), batch["gloss"], group_tags):
                key = (split_name, group_tag)
                group_records[key]["y_true"].append(truth)
                group_records[key]["y_pred"].append(pred)
                group_records[key]["sample_count"] += 1
                group_records[key]["loss_sum"] += float(loss.item())
                per_class_meta[truth] = {"gloss": gloss, "group_tag": group_tag}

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
        group_tag = "review" if per_class_meta.get(class_idx, {}).get("group_tag") == "review" else "stable"
        row_warning_tags: set[str] = set()
        if int(true_support[class_idx]) == 0 and split_name in {"val", "test"}:
            row_warning_tags.add("warning_zero_support_in_split")
            warning_tags.add("warning_zero_support_in_split")
        per_class_rows.append(
            {
                "split": split_name,
                "gloss": gloss,
                "class_index_9": class_idx,
                "support": int(true_support[class_idx]),
                "precision": float(precision[class_idx]),
                "recall": float(recall[class_idx]),
                "f1": float(f1[class_idx]),
                "group_tag": group_tag,
                "warning_tags": format_warning_tags(row_warning_tags),
            }
        )

    review_split_rows: list[dict[str, Any]] = []
    for group_tag in ["stable", "review"]:
        record = group_records[(split_name, group_tag)]
        if record["sample_count"] == 0:
            tags = {"warning_zero_samples_in_group"}
            warning_tags.update(tags)
            review_split_rows.append(
                {
                    "group_tag": group_tag,
                    "split": split_name,
                    "sample_count": 0,
                    "accuracy": 0.0,
                    "macro_f1": 0.0,
                    "loss": 0.0,
                    "warning_tags": format_warning_tags(tags),
                }
            )
            continue
        group_conf = compute_confusion_matrix(record["y_true"], record["y_pred"], NUM_CLASSES)
        group_metrics = compute_classification_metrics(group_conf, record["loss_sum"], record["sample_count"])
        review_split_rows.append(
            {
                "group_tag": group_tag,
                "split": split_name,
                "sample_count": record["sample_count"],
                "accuracy": group_metrics["accuracy"],
                "macro_f1": group_metrics["macro_f1"],
                "loss": group_metrics["loss"],
                "warning_tags": format_warning_tags(record["warnings"]),
            }
        )

    return {
        "metrics": metrics,
        "confusion": confusion,
        "per_class_rows": per_class_rows,
        "review_split_rows": review_split_rows,
        "warning_tags": format_warning_tags(warning_tags),
        "sample_count": total_samples,
    }


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    gradient_clip_norm: float,
) -> dict[str, float]:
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
        if gradient_clip_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_norm)
        optimizer.step()

        preds = logits.argmax(dim=1)
        batch_size = labels.shape[0]
        total_loss += float(loss.item()) * batch_size
        total_samples += batch_size
        y_true.extend(labels.detach().cpu().tolist())
        y_pred.extend(preds.detach().cpu().tolist())

    confusion = compute_confusion_matrix(y_true, y_pred, NUM_CLASSES)
    return compute_classification_metrics(confusion, total_loss, total_samples)


def write_markdown(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys()) if rows else []
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if fieldnames:
            writer.writeheader()
            writer.writerows(rows)
        else:
            f.write("")


def save_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")


def append_change_log_row(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "timestamp",
        "phase",
        "run_id",
        "parent_run",
        "primary_change_this_run",
        "secondary_changes",
        "reason_for_change",
        "expected_success_signal",
        "rollback_condition",
        "result_effective_run",
        "result_best_val_macro_f1_all",
        "result_best_val_macro_f1_stable",
        "result_best_val_accuracy_all",
        "updated_global_best",
        "ran_test",
        "test_trigger_reason",
        "manual_intervention_required",
    ]
    exists = path.exists() and path.stat().st_size > 0
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not exists:
            writer.writeheader()
        writer.writerow({key: row.get(key, "") for key in fieldnames})


def load_checkpoint_into_model(model: nn.Module, path: Path, device: torch.device) -> None:
    checkpoint = torch.load(path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])


def build_optimizer(config: RunConfig, model: nn.Module) -> torch.optim.Optimizer:
    if config.optimizer != "AdamW":
        raise ValueError(f"Unsupported optimizer: {config.optimizer}")
    return torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)


def build_scheduler(config: RunConfig, optimizer: torch.optim.Optimizer) -> torch.optim.lr_scheduler.LRScheduler | None:
    if config.scheduler == "none":
        return None
    if config.scheduler == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.max_epochs)
    if config.scheduler == "step":
        return torch.optim.lr_scheduler.StepLR(optimizer, step_size=max(1, config.max_epochs // 3), gamma=0.5)
    raise ValueError(f"Unsupported scheduler: {config.scheduler}")


def build_summary_lines(
    *,
    config: RunConfig,
    manifest_row_count: int,
    manifest_modified_time: str,
    split_counts: dict[str, int],
    device_info: str,
    best_epoch: int,
    train_metrics: dict[str, float],
    val_metrics: dict[str, float],
    phase_best_run: str,
    global_best_run: str,
    current_best_run: str,
    improved: bool,
    rollback: bool,
    test_trigger_reason: str,
    warning_tags: str,
    issues: list[str],
    primary_change: str,
    secondary_changes: str,
    next_action: str,
    test_metrics: dict[str, float] | None,
    recommend_phase_upgrade: bool,
    effective_run: bool,
    manual_intervention_required: bool,
    above_random_gate: bool,
    updated_global_best: bool,
) -> list[str]:
    lines = [
        f"# Core9 Phase {config.phase} Run {config.run_id} Summary",
        "",
        "## 本輪設定",
        "",
        f"- manifest_path: `{config.manifest_path}`",
        f"- manifest_row_count: `{manifest_row_count}`",
        f"- manifest_modified_time: `{manifest_modified_time}`",
        f"- manifest_sha1: `{config.manifest_sha1}`",
        f"- train_dev/val/test: `{split_counts['train_dev']}/{split_counts['val']}/{split_counts['test']}`",
        f"- device: `{device_info}`",
        "",
        "## 本輪唯一主變更",
        "",
        f"- primary_change_this_run: `{primary_change}`",
        f"- secondary_changes: `{secondary_changes}`",
        "",
        "## 訓練結果",
        "",
        f"- train_loss: `{train_metrics['loss']:.4f}`",
        f"- train_accuracy: `{train_metrics['accuracy']:.4f}`",
        f"- train_macro_f1: `{train_metrics['macro_f1']:.4f}`",
        "",
        "## val 結果",
        "",
        f"- best_epoch: `{best_epoch}`",
        f"- best_val_macro_f1_all: `{val_metrics['macro_f1']:.4f}`",
        f"- best_val_accuracy_all: `{val_metrics['accuracy']:.4f}`",
        f"- best_val_loss: `{val_metrics['loss']:.4f}`",
        f"- current_best_run: `{current_best_run}`",
        f"- phase_best_run: `{phase_best_run}`",
        f"- global_best_run: `{global_best_run}`",
        "",
        "## 是否跑 test",
        "",
        f"- test_trigger_reason: `{test_trigger_reason}`",
    ]
    if test_metrics is not None:
        lines.extend(
            [
                f"- test_loss: `{test_metrics['loss']:.4f}`",
                f"- test_accuracy: `{test_metrics['accuracy']:.4f}`",
                f"- test_macro_f1: `{test_metrics['macro_f1']:.4f}`",
                "- 這只是 `milestone spot-check`",
                "- 不得用於調參",
            ]
        )
    else:
        lines.append("- test_not_run_or_not_available: `true`")

    lines.extend(
        [
            "",
            "## review/stable 比較",
            "",
            f"- warning_tags: `{warning_tags}`",
            "",
            "## 問題",
            "",
        ]
    )
    if issues:
        lines.extend(f"- {issue}" for issue in issues)
    else:
        lines.append("- none")
    lines.extend(
        [
            "",
            "## 下一步",
            "",
            f"- {next_action}",
            "",
            "## Fixed Answers",
            "",
            f"- effective_run: `{'yes' if effective_run else 'no'}`",
            f"- phase_gate_passed: `{'yes' if recommend_phase_upgrade else 'no'}`",
            f"- manual_intervention_required: `{'yes' if manual_intervention_required else 'no'}`",
            f"- 本輪是否有效改善: `{'yes' if improved else 'no'}`",
            f"- 是否建議回退: `{'yes' if rollback else 'no'}`",
            f"- 是否建議升 phase: `{'yes' if recommend_phase_upgrade else 'no'}`",
            f"- 是否高於隨機 smoke gate: `{'yes' if above_random_gate else 'no'}`",
            f"- 是否更新全域最佳: `{'yes' if updated_global_best else 'no'}`",
        ]
    )
    return lines


def build_next_step_lines(
    current_phase: int,
    current_best_run: str,
    primary_change_next_run: str,
    why_this_change: str,
    what_not_to_change: str,
    expected_success_signal: str,
    rollback_condition: str,
) -> list[str]:
    return [
        f"# Core9 Phase {current_phase} Next Step",
        "",
        f"- current_phase: `{current_phase}`",
        f"- current_best_run: `{current_best_run}`",
        f"- primary_change_next_run: `{primary_change_next_run}`",
        f"- why_this_change: `{why_this_change}`",
        f"- what_not_to_change: `{what_not_to_change}`",
        f"- expected_success_signal: `{expected_success_signal}`",
        f"- rollback_condition: `{rollback_condition}`",
    ]


def build_phase_summary_lines(
    phase: int,
    phase_best_run: str,
    invalid_directions: str,
    recommend_upgrade: bool,
    retry_next: str,
    manual_intervention_required: bool,
) -> list[str]:
    return [
        f"# Core9 Phase {phase} Summary",
        "",
        f"- phase_best_run: `{phase_best_run}`",
        f"- invalidated_directions: `{invalid_directions}`",
        f"- recommend_upgrade: `{'yes' if recommend_upgrade else 'no'}`",
        f"- retry_next: `{retry_next}`",
        f"- manual_intervention_required: `{'yes' if manual_intervention_required else 'no'}`",
        "",
        "## Fixed Answers",
        "",
        f"- 本 phase 最佳設定是什麼: `{phase_best_run}`",
        f"- 本 phase 哪些方向已證明無效: `{invalid_directions}`",
        f"- 是否建議升 phase: `{'yes' if recommend_upgrade else 'no'}`",
        f"- 若不升，下一輪應重試什麼: `{retry_next}`",
        f"- 是否需要人工介入: `{'yes' if manual_intervention_required else 'no'}`",
    ]


def build_session_summary_lines(
    *,
    current_phase: int,
    last_completed_run: str,
    phase_best_run: str,
    global_best_run: str,
    manifest_sha1: str,
    manual_intervention_required: bool,
    next_resume_from: str,
    recommended_resume_action: str,
) -> list[str]:
    return [
        "# Core9 Autorun Session Summary",
        "",
        f"- current_phase: `{current_phase}`",
        f"- last_completed_run: `{last_completed_run}`",
        f"- phase_best_run: `{phase_best_run}`",
        f"- global_best_run: `{global_best_run}`",
        f"- manifest_sha1: `{manifest_sha1}`",
        f"- manual_intervention_required: `{'yes' if manual_intervention_required else 'no'}`",
        f"- next_resume_from: `{next_resume_from}`",
        f"- recommended_resume_action: `{recommended_resume_action}`",
    ]


def build_issues_lines(issues: list[str], manual_intervention_required: bool, phase_gate_passed: bool) -> list[str]:
    lines = ["# Issues", ""]
    if not issues:
        lines.extend(
            [
                "- issue_type: `none`",
                "- severity: `info`",
                "- affects_phase_gate: `no`",
                "- requires_manual_intervention: `no`",
                "- recommended_action: `continue`",
            ]
        )
        return lines

    severity_map = {
        "early_stopping_triggered": "info",
        "test_spotcheck_failed": "warning",
        "oom_reduce_batch_size": "error",
        "invalid_run": "error",
    }
    for issue in issues:
        severity = severity_map.get(issue.split(":")[0], "warning")
        affects_gate = "yes" if issue in {"test_spotcheck_failed", "invalid_run"} and phase_gate_passed else "no"
        needs_manual = "yes" if manual_intervention_required else "no"
        if issue == "early_stopping_triggered":
            action = "continue_with_next_planned_adjustment"
        elif issue == "test_spotcheck_failed":
            action = "fix_test_before_phase_upgrade"
        elif issue == "oom_reduce_batch_size":
            action = "reduce_batch_size_one_level"
        elif issue == "invalid_run":
            action = "stop_and_debug_pipeline"
        else:
            action = "inspect_issue_and_decide"
        lines.extend(
            [
                f"- issue_type: `{issue}`",
                f"- severity: `{severity}`",
                f"- affects_phase_gate: `{affects_gate}`",
                f"- requires_manual_intervention: `{needs_manual}`",
                f"- recommended_action: `{action}`",
                "",
            ]
        )
    return lines[:-1] if lines[-1] == "" else lines


def main() -> int:
    args = parse_args()
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    if args.resume_auto and SESSION_SUMMARY_PATH.exists():
        _ = SESSION_SUMMARY_PATH.read_text(encoding="utf-8")

    primary_change_label = args.primary_change_label or ("baseline_framework_implementation" if args.phase == 0 else "training_hyperparameter_update")
    secondary_changes_label = args.secondary_changes_label or "none"
    reason_for_change = args.reason_for_change or "default_phase_progression"

    device = resolve_device(args.device)
    pin_memory, persistent_workers = resolve_loader_flags(device, args.num_workers, args.pin_memory, args.persistent_workers)
    deterministic_backend = set_seed(args.seed)
    determinism_partial_only = not deterministic_backend

    run_id = next_run_id(args.phase) if args.run_id == "auto" else args.run_id
    run_label = f"phase{args.phase}_run_{run_id}"
    artifact_dir = ARTIFACTS_DIR / run_label
    artifact_dir.mkdir(parents=True, exist_ok=True)

    manifest_sha1 = sha1_file(MANIFEST_PATH)
    manifest_rows = load_manifest_rows()
    manifest_row_count = len(manifest_rows)
    manifest_mtime = path_modified_time(MANIFEST_PATH)
    split_counts = summarize_split_counts(manifest_rows)
    wall_clock_limit_minutes = args.wall_clock_minutes or PHASE_TIME_LIMIT_MINUTES[args.phase]

    config = RunConfig(
        phase=args.phase,
        run_id=run_id,
        manifest_path=str(MANIFEST_PATH),
        manifest_sha1=manifest_sha1,
        seed=args.seed,
        device=str(device),
        optimizer="AdamW",
        learning_rate=args.learning_rate,
        batch_size=args.batch_size,
        weight_decay=args.weight_decay,
        dropout=args.dropout,
        hidden_dim=args.hidden_dim,
        scheduler=args.scheduler,
        label_smoothing=args.label_smoothing,
        class_weighting=args.class_weighting,
        gradient_clip_norm=args.gradient_clip_norm,
        max_epochs=args.max_epochs,
        min_epochs=args.min_epochs,
        early_stopping_patience=args.early_stopping_patience,
        early_stopping_min_delta=args.early_stopping_min_delta,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
        deterministic_backend=deterministic_backend,
        determinism_partial_only=determinism_partial_only,
    )
    save_json(artifact_dir / "run_config.json", asdict(config))

    train_dataset, train_loader = build_loader("train_dev", config.batch_size, config.num_workers, config.pin_memory, config.persistent_workers, shuffle=True)
    val_dataset, val_loader = build_loader("val", config.batch_size, config.num_workers, config.pin_memory, config.persistent_workers, shuffle=False)
    test_dataset, test_loader = build_loader("test", config.batch_size, config.num_workers, config.pin_memory, config.persistent_workers, shuffle=False)

    model = Core9PoolingBaseline(hidden_dim=config.hidden_dim, num_classes=NUM_CLASSES, dropout=config.dropout).to(device)
    class_weights = compute_class_weights(manifest_rows).to(device) if config.class_weighting == "on" else None
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=config.label_smoothing)
    optimizer = build_optimizer(config, model)
    scheduler = build_scheduler(config, optimizer)

    epoch_rows: list[dict[str, Any]] = []
    best_val_metrics: dict[str, float] | None = None
    best_train_metrics: dict[str, float] | None = None
    best_epoch = 0
    best_checkpoint_path = artifact_dir / "best_val_macro_f1.pt"
    last_checkpoint_path = artifact_dir / "last.pt"
    patience_counter = 0
    invalid_run = False
    issues: list[str] = []
    warning_tags: set[str] = set()
    start_time = time.time()

    try:
        for epoch in range(1, config.max_epochs + 1):
            if (time.time() - start_time) / 60.0 > wall_clock_limit_minutes:
                issues.append("wall_clock_limit_reached")
                break

            train_metrics = train_one_epoch(model, train_loader, criterion, optimizer, device, config.gradient_clip_norm)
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

            improved_this_epoch = False
            if best_val_metrics is None:
                improved_this_epoch = True
            elif val_metrics["macro_f1"] >= best_val_metrics["macro_f1"] + config.early_stopping_min_delta:
                improved_this_epoch = True
            elif abs(val_metrics["macro_f1"] - best_val_metrics["macro_f1"]) < config.early_stopping_min_delta and val_metrics["loss"] < best_val_metrics["loss"]:
                improved_this_epoch = True

            if improved_this_epoch:
                best_val_metrics = dict(val_metrics)
                best_train_metrics = dict(train_metrics)
                best_epoch = epoch
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "epoch": epoch,
                        "val_metrics": val_metrics,
                        "train_metrics": train_metrics,
                    },
                    best_checkpoint_path,
                )
                patience_counter = 0
            elif epoch >= config.min_epochs:
                patience_counter += 1

            if scheduler is not None:
                scheduler.step()

            if epoch >= config.min_epochs and patience_counter >= config.early_stopping_patience:
                issues.append("early_stopping_triggered")
                break

        if best_val_metrics is None or best_train_metrics is None:
            invalid_run = True
            issues.append("no_effective_epoch_completed")
    except RuntimeError as exc:
        if "out of memory" in str(exc).lower():
            invalid_run = True
            issues.append("oom_reduce_batch_size")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        else:
            invalid_run = True
            issues.append(f"runtime_error:{exc}")
    except Exception as exc:
        invalid_run = True
        issues.append(f"unexpected_error:{exc}")

    effective_run = not invalid_run and best_val_metrics is not None and best_train_metrics is not None and len(epoch_rows) >= 1

    summary_path = REPORTS_DIR / f"core9_phase{args.phase}_run_{run_id}_summary.md"
    metrics_path = REPORTS_DIR / f"core9_phase{args.phase}_run_{run_id}_metrics.csv"
    issues_path = REPORTS_DIR / f"core9_phase{args.phase}_run_{run_id}_issues.md"
    next_step_path = REPORTS_DIR / f"core9_phase{args.phase}_run_{run_id}_next_step.md"
    confusion_raw_path = REPORTS_DIR / f"core9_phase{args.phase}_run_{run_id}_confusion_matrix_raw.csv"
    confusion_norm_path = REPORTS_DIR / f"core9_phase{args.phase}_run_{run_id}_confusion_matrix_norm.csv"
    per_class_path = REPORTS_DIR / f"core9_phase{args.phase}_run_{run_id}_per_class.csv"
    review_split_path = REPORTS_DIR / f"core9_phase{args.phase}_run_{run_id}_review_split_summary.csv"

    current_best_run = run_label
    phase_best_run = run_label
    global_best_run = run_label
    improved = False
    rollback = False
    test_trigger_reason = "not_run"
    test_metrics: dict[str, float] | None = None
    manual_intervention_required = False
    recommend_phase_upgrade = False

    if effective_run:
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "epoch": len(epoch_rows),
                "val_metrics": best_val_metrics,
                "train_metrics": best_train_metrics,
            },
            last_checkpoint_path,
        )

        load_checkpoint_into_model(model, best_checkpoint_path, device)
        val_eval = evaluate(model, val_loader, criterion, device, "val")
        warning_tags.update(tag for tag in val_eval["warning_tags"].split(";") if tag and tag != "none")

        existing_results = scan_existing_run_results()
        previous_global_best = find_global_best(existing_results)
        current_result = {
            "phase": args.phase,
            "run_id": run_id,
            "run_label": run_label,
            "effective_run": True,
            "invalid_run": False,
            "best_val_macro_f1_all": val_eval["metrics"]["macro_f1"],
            "best_val_macro_f1_stable": next((row["macro_f1"] for row in val_eval["review_split_rows"] if row["group_tag"] == "stable"), 0.0),
            "best_val_loss": val_eval["metrics"]["loss"],
            "best_epoch": best_epoch,
            "above_random_gate": val_eval["metrics"]["accuracy"] > (1 / NUM_CLASSES) and val_eval["metrics"]["macro_f1"] > (1 / NUM_CLASSES),
        }
        improved = compare_runs(current_result, previous_global_best)
        current_result["improved"] = improved
        current_result["new_global_best"] = improved

        if improved:
            global_best_run = run_label
        elif previous_global_best is not None:
            global_best_run = previous_global_best["run_label"]

        phase_results = existing_results + [current_result]
        phase_best = find_phase_best(phase_results, args.phase)
        if phase_best is not None:
            phase_best_run = phase_best["run_label"]
        current_best_run = phase_best_run

        if improved:
            test_trigger_reason = "new_global_best"
        if args.phase_end and test_trigger_reason == "new_global_best":
            test_trigger_reason = "both"
        elif args.phase_end:
            test_trigger_reason = "phase_end"

        test_failed = False
        if test_trigger_reason != "not_run" and len(test_dataset) > 0:
            try:
                checkpoint_for_test = best_checkpoint_path if improved or previous_global_best is None else Path(previous_global_best["best_checkpoint_path"])
                load_checkpoint_into_model(model, checkpoint_for_test, device)
                test_eval = evaluate(model, test_loader, criterion, device, "test")
                test_metrics = test_eval["metrics"]
                warning_tags.update(tag for tag in test_eval["warning_tags"].split(";") if tag and tag != "none")
            except Exception as exc:
                test_failed = True
                issues.append("test_spotcheck_failed")
                warning_tags.add("test_spotcheck_failed")
                issues.append(f"test_error:{exc}")
                if not best_checkpoint_path.exists():
                    invalid_run = True
                    effective_run = False
        elif test_trigger_reason != "not_run":
            issues.append("test_split_empty")

        consecutive_above_random = count_consecutive_above_random(existing_results + [current_result])
        consecutive_no_improve = count_consecutive_no_improvement(existing_results + [current_result], args.phase)

        if args.phase == 0:
            recommend_phase_upgrade = not test_failed
        elif args.phase == 1:
            recommend_phase_upgrade = consecutive_above_random >= 2 and not test_failed
        elif args.phase == 2:
            recommend_phase_upgrade = False
        elif args.phase == 3:
            recommend_phase_upgrade = args.phase_end and not test_failed

        if consecutive_no_improve >= 3 and args.phase in {1, 2}:
            issues.append("phase_no_improvement_budget_exhausted")

        write_csv(metrics_path, epoch_rows)
        write_csv(confusion_raw_path, confusion_matrix_to_rows(val_eval["confusion"], CLASS_NAMES, normalize=False))
        write_csv(confusion_norm_path, confusion_matrix_to_rows(val_eval["confusion"], CLASS_NAMES, normalize=True))
        write_csv(per_class_path, val_eval["per_class_rows"])
        write_csv(review_split_path, val_eval["review_split_rows"])

        run_result = {
            **current_result,
            "best_checkpoint_path": str(best_checkpoint_path),
            "last_checkpoint_path": str(last_checkpoint_path),
            "summary_path": str(summary_path),
            "issues_path": str(issues_path),
            "manifest_sha1": manifest_sha1,
            "manual_intervention_required": False,
        }
        save_json(artifact_dir / "run_result.json", run_result)
    else:
        if best_checkpoint_path.exists():
            best_checkpoint_path.unlink(missing_ok=True)
        if last_checkpoint_path.exists():
            last_checkpoint_path.unlink(missing_ok=True)
        issues.append("invalid_run")
        write_csv(metrics_path, epoch_rows)
        save_json(
            artifact_dir / "run_result.json",
            {
                "phase": args.phase,
                "run_id": run_id,
                "run_label": run_label,
                "effective_run": False,
                "invalid_run": True,
                "best_val_macro_f1_all": 0.0,
                "best_val_macro_f1_stable": 0.0,
                "best_val_loss": math.inf,
                "best_checkpoint_path": "",
                "last_checkpoint_path": "",
                "summary_path": str(summary_path),
                "issues_path": str(issues_path),
                "manifest_sha1": manifest_sha1,
                "manual_intervention_required": False,
            },
        )

    all_results = scan_existing_run_results()
    phase_best_result = find_phase_best(all_results, args.phase)
    global_best_result = find_global_best(all_results)
    if phase_best_result is not None:
        phase_best_run = phase_best_result["run_label"]
        current_best_run = phase_best_run
    if global_best_result is not None:
        global_best_run = global_best_result["run_label"]

    if recommend_phase_upgrade and args.phase < 4:
        primary_change_next_run = f"advance_to_phase_{args.phase + 1}"
        why_change = "phase_gate_satisfied"
        expected_signal = f"phase{args.phase + 1}_run_001_starts_with_baseline_defaults"
    elif count_consecutive_no_improvement(all_results, args.phase) >= 3:
        primary_change_next_run = "stop_current_phase"
        why_change = "phase_primary_hyperparameters_exhausted_without_effective_improvement"
        expected_signal = "phase_summary_written_and_upgrade_decision_finalized"
    else:
        primary_change_next_run = "adjust_learning_rate"
        why_change = "default_no_improvement_fallback_order"
        expected_signal = "val_macro_f1_all_improves_by_at_least_0.01"

    if args.expected_success_signal:
        expected_signal = args.expected_success_signal
    if args.recommended_resume_action:
        why_change = args.recommended_resume_action

    invalid_sequences = 0
    for result in reversed(all_results):
        if result.get("invalid_run"):
            invalid_sequences += 1
        else:
            break
    if invalid_sequences >= 2:
        manual_intervention_required = True
    if any(issue.startswith("oom_") for issue in issues):
        manual_intervention_required = True
    if any(issue == "test_spotcheck_failed" for issue in issues) and recommend_phase_upgrade:
        manual_intervention_required = True

    issues_text = build_issues_lines(issues, manual_intervention_required, recommend_phase_upgrade)
    write_markdown(issues_path, issues_text)

    rollback_condition = "rollback_if_val_macro_f1_stable_drops_by_more_than_0.01_or_nan_occurs"
    write_markdown(
        next_step_path,
        build_next_step_lines(
            current_phase=args.phase,
            current_best_run=current_best_run,
            primary_change_next_run=primary_change_next_run,
            why_this_change=why_change,
            what_not_to_change="manifest;sequence_spec;review_flag_rules",
            expected_success_signal=expected_signal,
            rollback_condition=rollback_condition,
        ),
    )

    warning_tag_string = format_warning_tags(warning_tags)
    device_info = f"{device.type}{' (single_gpu)' if device.type == 'cuda' else ''}"
    above_random_gate = False
    if effective_run and best_val_metrics is not None:
        above_random_gate = best_val_metrics["accuracy"] > (1 / NUM_CLASSES) and best_val_metrics["macro_f1"] > (1 / NUM_CLASSES)
    summary_lines = build_summary_lines(
        config=config,
        manifest_row_count=manifest_row_count,
        manifest_modified_time=manifest_mtime,
        split_counts=split_counts,
        device_info=device_info,
        best_epoch=best_epoch,
        train_metrics=best_train_metrics or {"loss": 0.0, "accuracy": 0.0, "macro_f1": 0.0},
        val_metrics=best_val_metrics or {"loss": 0.0, "accuracy": 0.0, "macro_f1": 0.0},
        phase_best_run=phase_best_run,
        global_best_run=global_best_run,
        current_best_run=current_best_run,
        improved=improved,
        rollback=rollback,
        test_trigger_reason=test_trigger_reason,
        warning_tags=warning_tag_string,
        issues=issues,
        primary_change=primary_change_label,
        secondary_changes=secondary_changes_label,
        next_action=primary_change_next_run,
        test_metrics=test_metrics,
        recommend_phase_upgrade=recommend_phase_upgrade,
        effective_run=effective_run,
        manual_intervention_required=manual_intervention_required,
        above_random_gate=above_random_gate,
        updated_global_best=improved,
    )
    write_markdown(summary_path, summary_lines)

    if args.phase_end or count_consecutive_no_improvement(all_results, args.phase) >= 3 or recommend_phase_upgrade:
        phase_summary_path = REPORTS_DIR / f"core9_phase{args.phase}_phase_summary.md"
        write_markdown(
            phase_summary_path,
            build_phase_summary_lines(
                phase=args.phase,
                phase_best_run=phase_best_run,
                invalid_directions="none" if not issues else ";".join(issues),
                recommend_upgrade=recommend_phase_upgrade,
                retry_next=primary_change_next_run,
                manual_intervention_required=manual_intervention_required,
            ),
        )

    if recommend_phase_upgrade and args.phase < 4:
        next_resume_from = f"phase{args.phase + 1}:run_001"
    else:
        next_resume_from = f"phase{args.phase}:{primary_change_next_run}"

    recommended_resume_action = args.recommended_resume_action or primary_change_next_run

    write_markdown(
        SESSION_SUMMARY_PATH,
        build_session_summary_lines(
            current_phase=args.phase,
            last_completed_run=run_label,
            phase_best_run=phase_best_run,
            global_best_run=global_best_run,
            manifest_sha1=manifest_sha1,
            manual_intervention_required=manual_intervention_required,
            next_resume_from=next_resume_from,
            recommended_resume_action=recommended_resume_action,
        ),
    )

    val_macro_f1_all_for_log = best_val_metrics["macro_f1"] if best_val_metrics is not None else 0.0
    val_macro_f1_stable_for_log = 0.0
    val_accuracy_for_log = best_val_metrics["accuracy"] if best_val_metrics is not None else 0.0
    if effective_run:
        try:
            val_macro_f1_stable_for_log = next(
                row["macro_f1"] for row in val_eval["review_split_rows"] if row["group_tag"] == "stable"
            )
        except Exception:
            val_macro_f1_stable_for_log = 0.0
    append_change_log_row(
        CHANGE_LOG_PATH,
        {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()),
            "phase": args.phase,
            "run_id": run_id,
            "parent_run": args.parent_run,
            "primary_change_this_run": primary_change_label,
            "secondary_changes": secondary_changes_label,
            "reason_for_change": reason_for_change,
            "expected_success_signal": expected_signal,
            "rollback_condition": rollback_condition,
            "result_effective_run": "yes" if effective_run else "no",
            "result_best_val_macro_f1_all": f"{val_macro_f1_all_for_log:.6f}",
            "result_best_val_macro_f1_stable": f"{val_macro_f1_stable_for_log:.6f}",
            "result_best_val_accuracy_all": f"{val_accuracy_for_log:.6f}",
            "updated_global_best": "yes" if improved else "no",
            "ran_test": "yes" if test_trigger_reason != "not_run" else "no",
            "test_trigger_reason": test_trigger_reason,
            "manual_intervention_required": "yes" if manual_intervention_required else "no",
        },
    )

    print(summary_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
