from __future__ import annotations

import argparse
import csv
import warnings
from pathlib import Path

import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from final29_train_common import (
    FocalLoss,
    RGBBiGRUClassifier,
    RGBDataset,
    build_label_maps,
    class_weight_tensor,
    limit_samples,
    load_manifest_samples,
    load_success_ids,
    read_json,
    set_seed,
    split_samples,
    write_json,
)

warnings.filterwarnings("ignore", category=FutureWarning)


def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    total = 0
    for x, y, _ in loader:
        x = x.to(device)
        y = y.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        total_loss += float(loss.item()) * x.size(0)
        total += x.size(0)
    return total_loss / max(total, 1)


def eval_macro_f1(model, loader, device):
    from sklearn.metrics import f1_score

    model.eval()
    ys, ps = [], []
    with torch.no_grad():
        for x, y, _ in loader:
            x = x.to(device)
            pred = torch.argmax(model(x), dim=1).cpu().tolist()
            ys.extend(y.tolist())
            ps.extend(pred)
    if not ys:
        return 0.0
    return float(f1_score(ys, ps, average="macro", zero_division=0))


def make_weighted_sampler(train_samples, label_to_idx):
    class_counts = {}
    for s in train_samples:
        class_counts[s.gloss] = class_counts.get(s.gloss, 0) + 1
    weights = [1.0 / class_counts[s.gloss] for s in train_samples]
    return WeightedRandomSampler(weights=torch.tensor(weights, dtype=torch.double), num_samples=len(weights), replacement=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Train final29 RGB baseline.")
    parser.add_argument("--config", type=Path, default=Path("configs/final29_training_config.json"))
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", type=Path, default=None)
    args = parser.parse_args()

    cfg = read_json(args.config)
    p5 = cfg["phase5"]
    manifest_path = Path(cfg["manifest_path"])
    processed_root = Path(cfg["processed_root"])
    report_dir = Path(p5["report_dir"])
    ckpt_dir = Path(p5["checkpoint_dir"])
    report_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    set_seed(int(cfg["seed"]))
    device = torch.device("cuda" if torch.cuda.is_available() and cfg["device_preference"] == "cuda" else "cpu")

    samples = load_manifest_samples(manifest_path)
    rgb_success = load_success_ids(processed_root / "metadata" / "preprocess_metadata.csv")
    samples = [s for s in samples if s.clip_id in rgb_success]
    labels, label_to_idx = build_label_maps(samples)
    by_split = split_samples(samples)
    train_samples = by_split.get("train", [])
    val_samples = by_split.get("val", [])

    if args.smoke:
        train_samples = limit_samples(train_samples, int(p5["smoke"]["max_train"]))
        val_samples = limit_samples(val_samples, int(p5["smoke"]["max_eval_per_split"]))
        epochs = int(p5["smoke"]["epochs"])
        run_name = "smoke"
    else:
        epochs = int(p5["epochs"])
        run_name = "full"

    train_ds = RGBDataset(train_samples, processed_root / "rgb_clips", label_to_idx)
    val_ds = RGBDataset(val_samples, processed_root / "rgb_clips", label_to_idx)

    sampler = make_weighted_sampler(train_samples, label_to_idx)
    train_loader = DataLoader(
        train_ds,
        batch_size=int(p5["batch_size"]),
        sampler=sampler,
        num_workers=int(p5["num_workers"]),
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=int(p5["batch_size"]),
        shuffle=False,
        num_workers=int(p5["num_workers"]),
        pin_memory=True,
    )

    model = RGBBiGRUClassifier(
        num_classes=len(labels),
        hidden_dim=int(p5["hidden_dim"]),
        dropout=float(p5["dropout"]),
        use_pretrained=bool(p5["use_pretrained"]),
        freeze_blocks=int(p5["freeze_blocks"]),
    ).to(device)
    w = class_weight_tensor(train_samples, label_to_idx, device=device)
    criterion = FocalLoss(gamma=float(p5["focal_gamma"]), weight=w)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(p5["lr"]), weight_decay=float(p5["weight_decay"]))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, int(p5["scheduler_t_max"])))

    start_epoch = 1
    best_val_f1 = -1.0
    best_path = ckpt_dir / "best.pt"
    last_path = ckpt_dir / "last.pt"
    if args.resume and args.resume.exists():
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        scheduler.load_state_dict(ckpt["scheduler_state"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_val_f1 = float(ckpt.get("best_val_macro_f1", -1.0))

    history = []
    for epoch in range(start_epoch, epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_f1 = eval_macro_f1(model, val_loader, device)
        scheduler.step()
        rec = {"epoch": epoch, "train_loss": train_loss, "val_macro_f1": val_f1}
        history.append(rec)

        state = {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "best_val_macro_f1": best_val_f1,
            "label_to_idx": label_to_idx,
            "idx_to_label": labels,
            "config": cfg,
            "run_name": run_name,
            "pretrained_loaded": model.pretrained_loaded,
        }
        torch.save(state, last_path)
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            state["best_val_macro_f1"] = best_val_f1
            torch.save(state, best_path)

    hist_csv = report_dir / "phase5_train_history.csv"
    with hist_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["epoch", "train_loss", "val_macro_f1"])
        writer.writeheader()
        writer.writerows(history)

    report = report_dir / "phase5_train_report.md"
    report.write_text(
        "\n".join(
            [
                "# Phase 5 Train Report",
                "",
                f"- Run mode: {run_name}",
                f"- Device: {device}",
                f"- Train samples: {len(train_samples)}",
                f"- Val samples: {len(val_samples)}",
                f"- Epochs: {epochs}",
                f"- Best val macro F1: {best_val_f1:.6f}",
                f"- Backbone: EfficientNet-B0",
                f"- Pretrained loaded: {'yes' if model.pretrained_loaded else 'no'}",
                f"- Best checkpoint: `{best_path}`",
                f"- Last checkpoint: `{last_path}`",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    status = {
        "phase": "phase5",
        "run_mode": run_name,
        "device": str(device),
        "train_completed": True,
        "eval_completed": False,
        "best_checkpoint": str(best_path),
        "last_checkpoint": str(last_path),
        "best_val_macro_f1": best_val_f1,
        "train_samples": len(train_samples),
        "val_samples": len(val_samples),
        "backbone": "efficientnet_b0",
        "pretrained_loaded": bool(model.pretrained_loaded),
    }
    write_json(report_dir / "phase5_status.json", status)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
