from __future__ import annotations

import argparse
import csv
import json
import warnings
from pathlib import Path

import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
from torch.utils.data import DataLoader

from final29_train_common import (
    FusionDataset,
    build_label_maps,
    limit_samples,
    load_manifest_samples,
    load_success_ids,
    read_json,
    split_samples,
    write_json,
)
from train_demo8_fusion import build_fusion_model

warnings.filterwarnings("ignore", category=FutureWarning)


def evaluate_with_temperature(model, loader, device, labels, temperature: float):
    model.eval()
    all_targets = []
    all_preds = []
    all_conf = []
    with torch.no_grad():
        for sk, rgb, y, _ in loader:
            logits = model(sk.to(device), rgb.to(device)) / max(temperature, 1e-6)
            probs = torch.softmax(logits, dim=1)
            conf, pred = probs.max(dim=1)
            all_targets.extend(y.tolist())
            all_preds.extend(pred.cpu().tolist())
            all_conf.extend(conf.cpu().tolist())
    if not all_targets:
        return {
            "top1_accuracy": 0.0,
            "macro_f1": 0.0,
            "per_class_recall": {},
            "confusion": [],
            "num_samples": 0,
            "mean_confidence": 0.0,
        }
    acc = float(accuracy_score(all_targets, all_preds))
    macro_f1 = float(f1_score(all_targets, all_preds, average="macro", zero_division=0))
    recalls = recall_score(all_targets, all_preds, labels=list(range(len(labels))), average=None, zero_division=0)
    conf = confusion_matrix(all_targets, all_preds, labels=list(range(len(labels))))
    rows = []
    for i, tg in enumerate(labels):
        for j, pg in enumerate(labels):
            count = int(conf[i, j])
            if count > 0:
                rows.append({"true_gloss": tg, "pred_gloss": pg, "count": count})
    return {
        "top1_accuracy": acc,
        "macro_f1": macro_f1,
        "per_class_recall": {labels[i]: float(recalls[i]) for i in range(len(labels))},
        "confusion": rows,
        "num_samples": len(all_targets),
        "mean_confidence": float(sum(all_conf) / len(all_conf)),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate demo8 fusion head.")
    parser.add_argument("--config", type=Path, default=Path("configs/demo8_training_config.json"))
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/demo8/best.pt"))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    cfg = read_json(args.config)
    report_dir = Path(cfg["report_dir"])
    report_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() and cfg["device_preference"] == "cuda" else "cpu")

    samples = load_manifest_samples(Path(cfg["manifest_path"]))
    success = load_success_ids(Path(cfg["processed_root"]) / "metadata" / "skeleton_metadata.csv").intersection(
        load_success_ids(Path(cfg["processed_root"]) / "metadata" / "preprocess_metadata.csv")
    )
    samples = [sample for sample in samples if sample.clip_id in success and sample.gloss in set(cfg["labels"])]
    labels, label_to_idx = build_label_maps(samples)
    by_split = split_samples(samples)

    ckpt = torch.load(args.checkpoint, map_location=device)
    model = build_fusion_model(cfg, labels, device)
    model.load_state_dict(ckpt["model_state"])

    temperature_path = Path(cfg["checkpoint_dir"]) / "temperature.json"
    temperature = 1.0
    if temperature_path.exists():
        temperature = float(json.loads(temperature_path.read_text(encoding="utf-8")).get("temperature", 1.0))

    split_order = ["train", "val", "test", "test_self"]
    limit = int(cfg["fusion"]["smoke"]["max_eval_per_split"]) if args.smoke else 0
    metrics_rows = []
    confusion_rows = []
    for split in split_order:
        split_samples_list = by_split.get(split, [])
        if limit > 0:
            split_samples_list = limit_samples(split_samples_list, limit)
        loader = DataLoader(
            FusionDataset(split_samples_list, Path(cfg["processed_root"]) / "skeleton", Path(cfg["processed_root"]) / "rgb_clips", label_to_idx),
            batch_size=int(cfg["fusion"]["batch_size"]),
            shuffle=False,
            num_workers=int(cfg["fusion"]["num_workers"]),
        )
        out = evaluate_with_temperature(model, loader, device, labels, temperature)
        metrics_rows.append(
            {
                "split": split,
                "top1_accuracy": out["top1_accuracy"],
                "macro_f1": out["macro_f1"],
                "num_samples": out["num_samples"],
                "mean_confidence": out["mean_confidence"],
                "per_class_recall_json": json.dumps(out["per_class_recall"], ensure_ascii=False),
            }
        )
        for row in out["confusion"]:
            rr = dict(row)
            rr["split"] = split
            confusion_rows.append(rr)

    with (report_dir / "demo8_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["split", "top1_accuracy", "macro_f1", "num_samples", "mean_confidence", "per_class_recall_json"],
        )
        writer.writeheader()
        writer.writerows(metrics_rows)

    with (report_dir / "demo8_confusion_matrix.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["split", "true_gloss", "pred_gloss", "count"])
        writer.writeheader()
        writer.writerows(confusion_rows)

    lines = [
        "# Demo8 Eval Report",
        "",
        f"- Checkpoint: `{args.checkpoint}`",
        f"- Temperature: {temperature:.4f}",
        f"- Device: {device}",
        "",
    ]
    for row in metrics_rows:
        lines.append(
            f"- {row['split']}: top1={float(row['top1_accuracy']):.4f}, macro_f1={float(row['macro_f1']):.4f}, mean_conf={float(row['mean_confidence']):.4f}, n={int(row['num_samples'])}"
        )
    (report_dir / "demo8_eval_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_json(
        report_dir / "demo8_eval_status.json",
        {
            "checkpoint": str(args.checkpoint),
            "temperature": temperature,
            "metrics_csv": str(report_dir / "demo8_metrics.csv"),
            "confusion_csv": str(report_dir / "demo8_confusion_matrix.csv"),
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
