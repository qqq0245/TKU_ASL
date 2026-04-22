from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from final29_train_common import (
    RGBBiGRUClassifier,
    RGBDataset,
    evaluate_classifier,
    load_manifest_samples,
    load_success_ids,
    read_json,
    split_samples,
    write_confusion_csv,
    write_json,
    write_metrics_csv,
)

warnings.filterwarnings("ignore", category=FutureWarning)


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate final29 RGB baseline.")
    parser.add_argument("--config", type=Path, default=Path("configs/final29_training_config.json"))
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/final29/rgb/best.pt"))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    cfg = read_json(args.config)
    p5 = cfg["phase5"]
    report_dir = Path(p5["report_dir"])
    report_dir.mkdir(parents=True, exist_ok=True)
    processed_root = Path(cfg["processed_root"])

    device = torch.device("cuda" if torch.cuda.is_available() and cfg["device_preference"] == "cuda" else "cpu")
    ckpt = torch.load(args.checkpoint, map_location=device)
    idx_to_label = ckpt["idx_to_label"]
    label_to_idx = ckpt["label_to_idx"]

    model = RGBBiGRUClassifier(
        num_classes=len(idx_to_label),
        hidden_dim=int(p5["hidden_dim"]),
        dropout=float(p5["dropout"]),
        use_pretrained=False,
        freeze_blocks=int(p5["freeze_blocks"]),
    ).to(device)
    model.load_state_dict(ckpt["model_state"])

    samples = load_manifest_samples(Path(cfg["manifest_path"]))
    rgb_success = load_success_ids(processed_root / "metadata" / "preprocess_metadata.csv")
    samples = [s for s in samples if s.clip_id in rgb_success and s.gloss in label_to_idx]
    by_split = split_samples(samples)

    split_order = ["train", "val", "test", "test_self"]
    limit = int(p5["smoke"]["max_eval_per_split"]) if args.smoke else 0
    metric_rows = []
    conf_rows = []
    for split in split_order:
        split_subset = by_split.get(split, [])
        if limit > 0:
            split_subset = split_subset[:limit]
        ds = RGBDataset(split_subset, processed_root / "rgb_clips", label_to_idx)
        loader = DataLoader(ds, batch_size=int(p5["batch_size"]), shuffle=False, num_workers=int(p5["num_workers"]))
        out = evaluate_classifier(model, loader, device, idx_to_label, criterion=None, mode="single")
        metric_rows.append(
            {
                "split": split,
                "top1_accuracy": out["top1_accuracy"],
                "macro_f1": out["macro_f1"],
                "loss": out["loss"],
                "num_samples": out["num_samples"],
                "per_class_recall_json": json.dumps(out["per_class_recall"], ensure_ascii=False),
            }
        )
        for r in out["confusion"]:
            rr = dict(r)
            rr["split"] = split
            conf_rows.append(rr)

    write_metrics_csv(report_dir / "phase5_metrics.csv", metric_rows)
    write_confusion_csv(report_dir / "phase5_confusion_matrix.csv", conf_rows)

    lines = ["# Phase 5 Eval Report", "", f"- Device: {device}", f"- Checkpoint: `{args.checkpoint}`", ""]
    for r in metric_rows:
        lines.append(
            f"- {r['split']}: top1={float(r['top1_accuracy']):.4f}, macro_f1={float(r['macro_f1']):.4f}, n={int(r['num_samples'])}"
        )
    (report_dir / "phase5_eval_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    status_path = report_dir / "phase5_status.json"
    status = {}
    if status_path.exists():
        status = json.loads(status_path.read_text(encoding="utf-8"))
    status.update(
        {
            "eval_completed": True,
            "metrics_csv": str(report_dir / "phase5_metrics.csv"),
            "confusion_csv": str(report_dir / "phase5_confusion_matrix.csv"),
            "test_evaluated": any(r["split"] == "test" and int(r["num_samples"]) > 0 for r in metric_rows),
            "test_self_evaluated": any(r["split"] == "test_self" and int(r["num_samples"]) > 0 for r in metric_rows),
        }
    )
    write_json(status_path, status)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
