from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import train_core9_stage2 as stage2
import train_core9_stage3 as stage3


REPORTS_DIR = ROOT / "reports"
ARTIFACTS_DIR = ROOT / "artifacts" / "core9_stage3"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Finalize a completed Stage 3 run without retraining")
    parser.add_argument("--run-id", required=True, help="Run suffix, e.g. s3_001")
    return parser.parse_args()


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _best_fold_rows(metric_rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    grouped: dict[int, list[dict[str, str]]] = {}
    for row in metric_rows:
        grouped.setdefault(int(row["fold"]), []).append(row)
    best_rows: list[dict[str, Any]] = []
    for fold, rows in sorted(grouped.items()):
        best = max(rows, key=lambda row: (float(row["val_macro_f1"]), -float(row["val_loss"]), -int(row["epoch"])))
        best_rows.append(
            {
                "fold": fold,
                "best_epoch": int(best["epoch"]),
                "val_macro_f1": float(best["val_macro_f1"]),
                "val_accuracy": float(best["val_accuracy"]),
                "val_loss": float(best["val_loss"]),
            }
        )
    return best_rows


def _aggregated_metrics_from_confusion(path: Path) -> dict[str, float]:
    rows = _read_csv(path)
    confusion = np.zeros((len(stage2.CLASS_NAMES), len(stage2.CLASS_NAMES)), dtype=np.int64)
    for i, row in enumerate(rows):
        for j, pred_label in enumerate(stage2.CLASS_NAMES):
            confusion[i, j] = int(row[f"pred_{pred_label}"])
    metrics = stage2.compute_classification_metrics(confusion, 0.0, int(confusion.sum()))
    return {
        "macro_f1": float(metrics["macro_f1"]),
        "accuracy": float(metrics["accuracy"]),
    }


def main() -> int:
    args = parse_args()
    run_label = f"stage3_run_{args.run_id}"
    run_dir = ARTIFACTS_DIR / run_label
    if not run_dir.exists():
        raise FileNotFoundError(f"run dir not found: {run_dir}")

    run_config = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))
    stack_config = run_dir / "stack_config.json"
    metrics_path = REPORTS_DIR / f"{run_label}_metrics.csv"
    confusion_path = REPORTS_DIR / f"{run_label}_confusion_matrix_raw.csv"
    per_class_path = REPORTS_DIR / f"{run_label}_per_class.csv"
    if not metrics_path.exists() or not confusion_path.exists() or not per_class_path.exists():
        raise FileNotFoundError("required training outputs missing for finalize")

    metric_rows = _read_csv(metrics_path)
    best_fold_rows = _best_fold_rows(metric_rows)
    agg_metrics = _aggregated_metrics_from_confusion(confusion_path)
    target_epochs = int(torch.load(run_dir / "best.pt", map_location="cpu", weights_only=True).get("epoch", 0))

    local_single_results = REPORTS_DIR / f"{run_label}_{stage3.LOCAL_TEST_MANIFEST.stem}_results.csv"
    local_single_summary = REPORTS_DIR / f"{run_label}_{stage3.LOCAL_TEST_MANIFEST.stem}_summary.md"
    full9_single_results = REPORTS_DIR / f"{run_label}_{stage3.FULL9_MANIFEST.stem}_results.csv"
    full9_single_summary = REPORTS_DIR / f"{run_label}_{stage3.FULL9_MANIFEST.stem}_summary.md"
    stage3._ensure_eval_results(stack_config, stage3.LOCAL_TEST_MANIFEST, local_single_results, local_single_summary)
    stage3._ensure_eval_results(stack_config, stage3.FULL9_MANIFEST, full9_single_results, full9_single_summary)

    frozen_ensemble_local_results = REPORTS_DIR / f"stage3_best_ensemble_s2_004_s2_003_{stage3.LOCAL_TEST_MANIFEST.stem}_results.csv"
    frozen_ensemble_local_summary = REPORTS_DIR / f"stage3_best_ensemble_s2_004_s2_003_{stage3.LOCAL_TEST_MANIFEST.stem}_summary.md"
    frozen_ensemble_full9_results = REPORTS_DIR / f"stage3_best_ensemble_s2_004_s2_003_{stage3.FULL9_MANIFEST.stem}_results.csv"
    frozen_ensemble_full9_summary = REPORTS_DIR / f"stage3_best_ensemble_s2_004_s2_003_{stage3.FULL9_MANIFEST.stem}_summary.md"
    stage3._ensure_eval_results(stage3.FROZEN_ENSEMBLE_STACK, stage3.LOCAL_TEST_MANIFEST, frozen_ensemble_local_results, frozen_ensemble_local_summary)
    stage3._ensure_eval_results(stage3.FROZEN_ENSEMBLE_STACK, stage3.FULL9_MANIFEST, frozen_ensemble_full9_results, frozen_ensemble_full9_summary)

    local_counts = stage3._pass_counts(local_single_results)
    full9_counts = stage3._pass_counts(full9_single_results)
    best_known = stage3._update_best_known_stack(run_label, local_counts, full9_counts, stack_config)

    mean_val_f1 = float(np.mean([row["val_macro_f1"] for row in best_fold_rows]))
    std_val_f1 = float(np.std([row["val_macro_f1"] for row in best_fold_rows]))
    mean_val_acc = float(np.mean([row["val_accuracy"] for row in best_fold_rows]))

    run_result = {
        "run_label": run_label,
        "base_run": run_config["base_run"],
        "mode": "stage3_crossval_with_train_only_augmentation",
        "folds": run_config["folds"],
        "mean_val_macro_f1": mean_val_f1,
        "std_val_macro_f1": std_val_f1,
        "mean_val_accuracy": mean_val_acc,
        "aggregated_macro_f1": agg_metrics["macro_f1"],
        "aggregated_accuracy": agg_metrics["accuracy"],
        "target_epochs": target_epochs,
        "augmentation_sample_count": int(run_config.get("augmentation_sample_count", 0)),
        "fold_results": best_fold_rows,
        "local_test_eval": local_counts,
        "full9_eval": full9_counts,
        "best_known_stack_type_after_run": best_known.get("best_known_stack_type", "ensemble"),
        "finalized_without_retraining": True,
    }
    (run_dir / "run_result.json").write_text(json.dumps(run_result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    summary_lines = [
        f"# {run_label} Summary",
        "",
        f"- base_run: `{run_config['base_run']}`",
        f"- augmentation_manifest: `{run_config['augmentation_manifest']}`",
        f"- augmentation_sample_count: `{run_config['augmentation_sample_count']}`",
        f"- split_policy: `{run_config['split_policy']}`",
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
    for row in best_fold_rows:
        summary_lines.append(f"| {row['fold']} | {row['val_macro_f1']:.4f} | {row['val_accuracy']:.4f} | {row['best_epoch']} |")
    stage3._write_md(REPORTS_DIR / f"{run_label}_summary.md", summary_lines)

    issue_lines = [
        f"# {run_label} Issues",
        "",
    ]
    if full9_counts["passed"] < full9_counts["total"]:
        issue_lines.append(f"- full9 single-model eval remains below full pass at `{full9_counts['passed']}/{full9_counts['total']}`.")
    if local_counts["passed"] < local_counts["total"]:
        issue_lines.append(f"- local test_video single-model eval remains below full pass at `{local_counts['passed']}/{local_counts['total']}`.")
    if int(run_config.get("augmentation_sample_count", 0)) == 0:
        issue_lines.append("- no external WLASL augmentation samples were available; Stage 3 is data-limited.")
    if len(issue_lines) == 2:
        issue_lines.append("- none")
    stage3._write_md(REPORTS_DIR / f"{run_label}_issues.md", issue_lines)

    next_step_lines = [
        f"# {run_label} Next Step",
        "",
    ]
    if full9_counts["passed"] >= full9_counts["total"] and local_counts["passed"] >= local_counts["total"]:
        next_step_lines.append("- promote the single-model stack to best-known if deployment constraints prefer one checkpoint over the ensemble.")
    else:
        next_step_lines.append("- if single-model full9 remains below ensemble, try one follow-up run with the same augmentation plus a low confusion-pair loss within the s2_004 family.")
    stage3._write_md(REPORTS_DIR / f"{run_label}_next_step.md", next_step_lines)

    print(REPORTS_DIR / f"{run_label}_summary.md")
    print(REPORTS_DIR / f"{run_label}_issues.md")
    print(REPORTS_DIR / f"{run_label}_next_step.md")
    print(run_dir / "run_result.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())