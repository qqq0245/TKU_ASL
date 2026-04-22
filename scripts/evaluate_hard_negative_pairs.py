from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from final29_train_common import (
    FusionClassifier,
    FusionDataset,
    RGBBiGRUClassifier,
    RGBDataset,
    SkeletonBiGRUClassifier,
    load_manifest_samples,
    load_success_ids,
    read_json,
)


TARGET_PAIRS = [
    ("STUDY", "SCHOOL"),
    ("BOOK", "STUDY"),
    ("DRINK", "WATER"),
    ("STUDENT", "FAMILY"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate targeted hard-negative pairs on the current final29 mainline.")
    parser.add_argument("--config", type=Path, default=Path("configs/final29_training_config.json"))
    parser.add_argument("--fusion-checkpoint", type=Path, default=Path("checkpoints/final29/fusion/best.pt"))
    parser.add_argument("--rgb-checkpoint", type=Path, default=Path("checkpoints/final29/rgb/best.pt"))
    parser.add_argument("--skeleton-checkpoint", type=Path, default=Path("checkpoints/final29/skeleton/best.pt"))
    parser.add_argument("--models", nargs="+", choices=["fusion", "rgb"], default=["fusion", "rgb"])
    parser.add_argument("--splits", nargs="+", default=["test", "val"])
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--topk", type=int, default=5)
    parser.add_argument("--report-dir", type=Path, default=Path("reports/hard_negative_pairs"))
    return parser.parse_args()


def build_models(config: dict, args: argparse.Namespace, device: torch.device):
    p4 = config["phase4"]
    p5 = config["phase5"]
    p6 = config["phase6"]

    sk_ckpt = torch.load(args.skeleton_checkpoint, map_location=device)
    rgb_ckpt = torch.load(args.rgb_checkpoint, map_location=device)
    fusion_ckpt = torch.load(args.fusion_checkpoint, map_location=device)
    idx_to_label = fusion_ckpt["idx_to_label"]
    label_to_idx = fusion_ckpt["label_to_idx"]

    skeleton_model = SkeletonBiGRUClassifier(
        input_dim=int(p4["input_dim"]),
        proj_dim=int(p4["proj_dim"]),
        hidden_dim=int(p4["hidden_dim"]),
        num_classes=len(idx_to_label),
        dropout=float(p4["dropout"]),
    ).to(device)
    skeleton_model.load_state_dict(sk_ckpt["model_state"])
    skeleton_model.eval()

    rgb_model = RGBBiGRUClassifier(
        num_classes=len(idx_to_label),
        hidden_dim=int(p5["hidden_dim"]),
        dropout=float(p5["dropout"]),
        use_pretrained=False,
        freeze_blocks=int(p5["freeze_blocks"]),
    ).to(device)
    rgb_model.load_state_dict(rgb_ckpt["model_state"])
    rgb_model.eval()

    fusion_model = FusionClassifier(
        skeleton_encoder=skeleton_model,
        rgb_encoder=rgb_model,
        num_classes=len(idx_to_label),
        fusion_hidden=int(p6["fusion_hidden"]),
        dropout=float(p6["dropout"]),
    ).to(device)
    fusion_model.load_state_dict(fusion_ckpt["model_state"])
    fusion_model.eval()

    return {
        "fusion": fusion_model,
        "rgb": rgb_model,
    }, idx_to_label, label_to_idx


def pick_samples(config: dict, label_to_idx: dict[str, int], splits: list[str]):
    manifest_path = Path(config["manifest_path"])
    processed_root = Path(config["processed_root"])
    samples = load_manifest_samples(manifest_path)
    success = load_success_ids(processed_root / "metadata" / "preprocess_metadata.csv").intersection(
        load_success_ids(processed_root / "metadata" / "skeleton_metadata.csv")
    )
    target_labels = {label for pair in TARGET_PAIRS for label in pair}
    filtered = [
        sample
        for sample in samples
        if sample.clip_id in success and sample.split in splits and sample.gloss in target_labels and sample.gloss in label_to_idx
    ]
    return filtered


def build_loader(model_name: str, samples, processed_root: Path, label_to_idx: dict[str, int], batch_size: int):
    if model_name == "fusion":
        dataset = FusionDataset(samples, processed_root / "skeleton", processed_root / "rgb_clips", label_to_idx)
    else:
        dataset = RGBDataset(samples, processed_root / "rgb_clips", label_to_idx)
    return DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)


def batch_forward(model_name: str, model, batch, device: torch.device) -> tuple[torch.Tensor, list[str], list[int]]:
    if model_name == "fusion":
        sk, rgb, y, clip_ids = batch
        logits = model(sk.to(device), rgb.to(device))
    else:
        x, y, clip_ids = batch
        logits = model(x.to(device))
    return logits, list(clip_ids), y.tolist()


def evaluate_model(
    model_name: str,
    model,
    loader,
    idx_to_label: list[str],
    device: torch.device,
    topk: int,
):
    per_clip_rows: list[dict[str, object]] = []
    with torch.no_grad():
        for batch in loader:
            logits, clip_ids, targets = batch_forward(model_name, model, batch, device)
            probs = torch.softmax(logits, dim=1).cpu()
            k = min(topk, probs.shape[1])
            top_probs, top_indices = torch.topk(probs, k=k, dim=1)
            for row_idx, clip_id in enumerate(clip_ids):
                true_index = int(targets[row_idx])
                true_label = idx_to_label[true_index]
                pred_index = int(top_indices[row_idx, 0].item())
                pred_label = idx_to_label[pred_index]
                clip_row = {
                    "clip_id": clip_id,
                    "true_gloss": true_label,
                    "pred_gloss": pred_label,
                    "correct": pred_label == true_label,
                    "true_confidence": float(probs[row_idx, true_index].item()),
                    "pred_confidence": float(top_probs[row_idx, 0].item()),
                    "topk_json": json.dumps(
                        [
                            {
                                "gloss": idx_to_label[int(top_indices[row_idx, col].item())],
                                "confidence": float(top_probs[row_idx, col].item()),
                            }
                            for col in range(k)
                        ],
                        ensure_ascii=False,
                    ),
                }
                per_clip_rows.append(clip_row)
    return per_clip_rows


def summarize_pair(rows: list[dict[str, object]], left: str, right: str) -> dict[str, object]:
    pair_rows = [row for row in rows if row["true_gloss"] in {left, right}]
    left_rows = [row for row in pair_rows if row["true_gloss"] == left]
    right_rows = [row for row in pair_rows if row["true_gloss"] == right]

    def mean_of(items, key: str) -> float:
        if not items:
            return 0.0
        return float(sum(float(item[key]) for item in items) / len(items))

    def pair_confusions(items, confused_target: str) -> int:
        return sum(1 for item in items if item["pred_gloss"] == confused_target)

    return {
        "pair": f"{left} vs {right}",
        "sample_count": len(pair_rows),
        "left_count": len(left_rows),
        "right_count": len(right_rows),
        "left_exact": mean_of([{"score": 1.0 if row["correct"] else 0.0} for row in left_rows], "score"),
        "right_exact": mean_of([{"score": 1.0 if row["correct"] else 0.0} for row in right_rows], "score"),
        "left_to_right_confusions": pair_confusions(left_rows, right),
        "right_to_left_confusions": pair_confusions(right_rows, left),
        "left_mean_true_confidence": mean_of(left_rows, "true_confidence"),
        "right_mean_true_confidence": mean_of(right_rows, "true_confidence"),
        "left_mean_pred_confidence": mean_of(left_rows, "pred_confidence"),
        "right_mean_pred_confidence": mean_of(right_rows, "pred_confidence"),
    }


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def build_report(summary_rows: list[dict[str, object]], detail_rows: list[dict[str, object]], config: dict, args: argparse.Namespace) -> str:
    lines = [
        "# Hard Negative Pair Evaluation",
        "",
        "- Date: 2026-04-20",
        f"- Manifest: `{config['manifest_path']}`",
        f"- Models: `{', '.join(args.models)}`",
        f"- Splits: `{', '.join(args.splits)}`",
        "",
        "## Pair Summary",
        "",
        "| model | split | pair | n | left_exact | right_exact | left->right | right->left |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in summary_rows:
        lines.append(
            f"| {row['model']} | {row['split']} | {row['pair']} | {row['sample_count']} | "
            f"{float(row['left_exact']):.3f} | {float(row['right_exact']):.3f} | "
            f"{int(row['left_to_right_confusions'])} | {int(row['right_to_left_confusions'])} |"
        )

    lines.extend(["", "## Notable Misclassifications", ""])
    misclassified = [row for row in detail_rows if not row["correct"]]
    if not misclassified:
        lines.append("- No pairwise misclassifications found on the evaluated splits.")
    else:
        for row in misclassified[:24]:
            lines.append(
                f"- `{row['model']}` / `{row['split']}` / `{row['clip_id']}`: "
                f"`{row['true_gloss']}` -> `{row['pred_gloss']}` "
                f"(true={float(row['true_confidence']):.4f}, pred={float(row['pred_confidence']):.4f})"
            )
    return "\n".join(lines) + "\n"


def main() -> int:
    args = parse_args()
    config = read_json(args.config)
    processed_root = Path(config["processed_root"])
    device = torch.device("cuda" if torch.cuda.is_available() and config["device_preference"] == "cuda" else "cpu")

    models, idx_to_label, label_to_idx = build_models(config, args, device)
    samples = pick_samples(config, label_to_idx, args.splits)

    summary_rows: list[dict[str, object]] = []
    detail_rows: list[dict[str, object]] = []

    grouped_samples: dict[str, list] = defaultdict(list)
    for sample in samples:
        grouped_samples[sample.split].append(sample)

    for model_name in args.models:
        for split in args.splits:
            split_samples = grouped_samples.get(split, [])
            if not split_samples:
                continue
            loader = build_loader(model_name, split_samples, processed_root, label_to_idx, args.batch_size)
            rows = evaluate_model(model_name, models[model_name], loader, idx_to_label, device, args.topk)
            for row in rows:
                row["model"] = model_name
                row["split"] = split
            detail_rows.extend(rows)
            for left, right in TARGET_PAIRS:
                pair_summary = summarize_pair(rows, left, right)
                pair_summary["model"] = model_name
                pair_summary["split"] = split
                summary_rows.append(pair_summary)

    report_dir = args.report_dir
    write_csv(
        report_dir / "hard_negative_pair_summary.csv",
        summary_rows,
        [
            "model",
            "split",
            "pair",
            "sample_count",
            "left_count",
            "right_count",
            "left_exact",
            "right_exact",
            "left_to_right_confusions",
            "right_to_left_confusions",
            "left_mean_true_confidence",
            "right_mean_true_confidence",
            "left_mean_pred_confidence",
            "right_mean_pred_confidence",
        ],
    )
    write_csv(
        report_dir / "hard_negative_pair_detail.csv",
        detail_rows,
        [
            "model",
            "split",
            "clip_id",
            "true_gloss",
            "pred_gloss",
            "correct",
            "true_confidence",
            "pred_confidence",
            "topk_json",
        ],
    )
    report_path = report_dir / "hard_negative_pair_report.md"
    report_path.write_text(build_report(summary_rows, detail_rows, config, args), encoding="utf-8")
    payload = {
        "config": str(args.config),
        "models": args.models,
        "splits": args.splits,
        "summary_csv": str(report_dir / "hard_negative_pair_summary.csv"),
        "detail_csv": str(report_dir / "hard_negative_pair_detail.csv"),
        "report_md": str(report_path),
    }
    (report_dir / "hard_negative_pair_status.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(report_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
