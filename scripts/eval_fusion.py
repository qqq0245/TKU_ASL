from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from final29_train_common import (
    FusionClassifier,
    FusionDataset,
    RGBBiGRUClassifier,
    RGBDataset,
    SkeletonBiGRUClassifier,
    SkeletonDataset,
    evaluate_classifier,
    load_manifest_samples,
    load_success_ids,
    read_json,
    split_samples,
    write_confusion_csv,
    write_json,
)

warnings.filterwarnings("ignore", category=FutureWarning)


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate final29 fusion model with ablation rows.")
    parser.add_argument("--config", type=Path, default=Path("configs/final29_training_config.json"))
    parser.add_argument("--fusion-checkpoint", type=Path, default=Path("checkpoints/final29/fusion/best.pt"))
    parser.add_argument("--skeleton-checkpoint", type=Path, default=Path("checkpoints/final29/skeleton/best.pt"))
    parser.add_argument("--rgb-checkpoint", type=Path, default=Path("checkpoints/final29/rgb/best.pt"))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    cfg = read_json(args.config)
    p4, p5, p6 = cfg["phase4"], cfg["phase5"], cfg["phase6"]
    report_dir = Path(p6["report_dir"])
    report_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() and cfg["device_preference"] == "cuda" else "cpu")

    samples = load_manifest_samples(Path(cfg["manifest_path"]))
    sk_success = load_success_ids(Path(cfg["processed_root"]) / "metadata" / "skeleton_metadata.csv")
    rgb_success = load_success_ids(Path(cfg["processed_root"]) / "metadata" / "preprocess_metadata.csv")
    ok = sk_success.intersection(rgb_success)
    samples = [s for s in samples if s.clip_id in ok]
    by_split = split_samples(samples)

    sk_ckpt = torch.load(args.skeleton_checkpoint, map_location=device)
    rgb_ckpt = torch.load(args.rgb_checkpoint, map_location=device)
    fusion_ckpt = torch.load(args.fusion_checkpoint, map_location=device)
    idx_to_label = fusion_ckpt["idx_to_label"]
    label_to_idx = fusion_ckpt["label_to_idx"]

    sk_model = SkeletonBiGRUClassifier(
        input_dim=int(p4["input_dim"]),
        proj_dim=int(p4["proj_dim"]),
        hidden_dim=int(p4["hidden_dim"]),
        num_classes=len(idx_to_label),
        dropout=float(p4["dropout"]),
    ).to(device)
    sk_model.load_state_dict(sk_ckpt["model_state"])

    rgb_model = RGBBiGRUClassifier(
        num_classes=len(idx_to_label),
        hidden_dim=int(p5["hidden_dim"]),
        dropout=float(p5["dropout"]),
        use_pretrained=False,
        freeze_blocks=int(p5["freeze_blocks"]),
    ).to(device)
    rgb_model.load_state_dict(rgb_ckpt["model_state"])

    fusion_model = FusionClassifier(
        skeleton_encoder=sk_model,
        rgb_encoder=rgb_model,
        num_classes=len(idx_to_label),
        fusion_hidden=int(p6["fusion_hidden"]),
        dropout=float(p6["dropout"]),
    ).to(device)
    fusion_model.load_state_dict(fusion_ckpt["model_state"])

    split_order = ["train", "val", "test", "test_self"]
    limit = int(p6["smoke"]["max_eval_per_split"]) if args.smoke else 0
    metric_rows = []
    conf_rows = []

    for split in split_order:
        s_list = by_split.get(split, [])
        if limit > 0:
            s_list = s_list[:limit]

        sk_ds = SkeletonDataset(s_list, Path(cfg["processed_root"]) / "skeleton", label_to_idx)
        rgb_ds = RGBDataset(s_list, Path(cfg["processed_root"]) / "rgb_clips", label_to_idx)
        fu_ds = FusionDataset(
            s_list,
            Path(cfg["processed_root"]) / "skeleton",
            Path(cfg["processed_root"]) / "rgb_clips",
            label_to_idx,
        )
        sk_loader = DataLoader(sk_ds, batch_size=int(p4["batch_size"]), shuffle=False, num_workers=int(p4["num_workers"]))
        rgb_loader = DataLoader(rgb_ds, batch_size=int(p5["batch_size"]), shuffle=False, num_workers=int(p5["num_workers"]))
        fu_loader = DataLoader(fu_ds, batch_size=int(p6["batch_size"]), shuffle=False, num_workers=int(p6["num_workers"]))

        sk_out = evaluate_classifier(sk_model, sk_loader, device, idx_to_label, mode="single")
        rgb_out = evaluate_classifier(rgb_model, rgb_loader, device, idx_to_label, mode="single")
        fu_out = evaluate_classifier(fusion_model, fu_loader, device, idx_to_label, mode="fusion")
        for model_name, out in [("skeleton_only", sk_out), ("rgb_only", rgb_out), ("fusion", fu_out)]:
            metric_rows.append(
                {
                    "model": model_name,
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
                rr["model"] = model_name
                conf_rows.append(rr)

    with (report_dir / "phase6_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        import csv

        writer = csv.DictWriter(
            f,
            fieldnames=["model", "split", "top1_accuracy", "macro_f1", "loss", "num_samples", "per_class_recall_json"],
        )
        writer.writeheader()
        writer.writerows(metric_rows)

    # Save confusion for all ablations to a single file
    with (report_dir / "phase6_confusion_matrix.csv").open("w", newline="", encoding="utf-8") as f:
        import csv

        writer = csv.DictWriter(f, fieldnames=["model", "split", "true_gloss", "pred_gloss", "count"])
        writer.writeheader()
        writer.writerows(conf_rows)

    lines = ["# Phase 6 Eval Report", "", f"- Device: {device}", f"- Fusion checkpoint: `{args.fusion_checkpoint}`", ""]
    for model_name in ["skeleton_only", "rgb_only", "fusion"]:
        lines.append(f"## {model_name}")
        for split in split_order:
            row = next((r for r in metric_rows if r["model"] == model_name and r["split"] == split), None)
            if row is None:
                continue
            lines.append(
                f"- {split}: top1={float(row['top1_accuracy']):.4f}, macro_f1={float(row['macro_f1']):.4f}, n={int(row['num_samples'])}"
            )
        lines.append("")
    (report_dir / "phase6_eval_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    status_path = report_dir / "phase6_status.json"
    status = {}
    if status_path.exists():
        status = json.loads(status_path.read_text(encoding="utf-8"))
    status.update(
        {
            "eval_completed": True,
            "metrics_csv": str(report_dir / "phase6_metrics.csv"),
            "confusion_csv": str(report_dir / "phase6_confusion_matrix.csv"),
            "test_evaluated": True,
            "test_self_evaluated": True,
        }
    )
    write_json(status_path, status)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
