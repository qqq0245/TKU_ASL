from __future__ import annotations

import argparse
import csv
import json
import warnings
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from final29_train_common import (
    FusionClassifier,
    FusionDataset,
    RGBBiGRUClassifier,
    SkeletonBiGRUClassifier,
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
    for sk, rgb, y, _ in loader:
        sk = sk.to(device)
        rgb = rgb.to(device)
        y = y.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(sk, rgb)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        total_loss += float(loss.item()) * y.size(0)
        total += y.size(0)
    return total_loss / max(total, 1)


def eval_macro_f1(model, loader, device):
    from sklearn.metrics import f1_score

    model.eval()
    ys, ps = [], []
    with torch.no_grad():
        for sk, rgb, y, _ in loader:
            sk = sk.to(device)
            rgb = rgb.to(device)
            pred = torch.argmax(model(sk, rgb), dim=1).cpu().tolist()
            ys.extend(y.tolist())
            ps.extend(pred)
    if not ys:
        return 0.0
    return float(f1_score(ys, ps, average="macro", zero_division=0))


def phase_ready(status_path: Path) -> bool:
    if not status_path.exists():
        return False
    status = json.loads(status_path.read_text(encoding="utf-8"))
    return bool(status.get("train_completed")) and bool(status.get("eval_completed")) and bool(
        status.get("test_evaluated")
    ) and bool(status.get("test_self_evaluated"))


def main() -> int:
    parser = argparse.ArgumentParser(description="Train final29 fusion baseline.")
    parser.add_argument("--config", type=Path, default=Path("configs/final29_training_config.json"))
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--skeleton-ckpt", type=Path, default=Path("checkpoints/final29/skeleton/best.pt"))
    parser.add_argument("--rgb-ckpt", type=Path, default=Path("checkpoints/final29/rgb/best.pt"))
    args = parser.parse_args()

    cfg = read_json(args.config)
    p6 = cfg["phase6"]
    manifest_path = Path(cfg["manifest_path"])
    processed_root = Path(cfg["processed_root"])
    report_dir = Path(p6["report_dir"])
    ckpt_dir = Path(p6["checkpoint_dir"])
    report_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    ready = phase_ready(Path(cfg["phase4"]["report_dir"]) / "phase4_status.json") and phase_ready(
        Path(cfg["phase5"]["report_dir"]) / "phase5_status.json"
    )
    if not ready:
        write_json(
            report_dir / "phase6_status.json",
            {
                "phase": "phase6",
                "executed": False,
                "reason": "phase4_or_phase5_not_ready",
                "required": ["phase4 train+eval+test+test_self", "phase5 train+eval+test+test_self"],
            },
        )
        return 2

    set_seed(int(cfg["seed"]))
    device = torch.device("cuda" if torch.cuda.is_available() and cfg["device_preference"] == "cuda" else "cpu")

    samples = load_manifest_samples(manifest_path)
    sk_success = load_success_ids(processed_root / "metadata" / "skeleton_metadata.csv")
    rgb_success = load_success_ids(processed_root / "metadata" / "preprocess_metadata.csv")
    ok = sk_success.intersection(rgb_success)
    samples = [s for s in samples if s.clip_id in ok]
    labels, label_to_idx = build_label_maps(samples)
    by_split = split_samples(samples)
    train_samples = by_split.get("train", [])
    val_samples = by_split.get("val", [])

    if args.smoke:
        train_samples = limit_samples(train_samples, int(p6["smoke"]["max_train"]))
        val_samples = limit_samples(val_samples, int(p6["smoke"]["max_eval_per_split"]))
        epochs = int(p6["smoke"]["epochs"])
        run_name = "smoke"
    else:
        epochs = int(p6["epochs"])
        run_name = "full"

    train_ds = FusionDataset(train_samples, processed_root / "skeleton", processed_root / "rgb_clips", label_to_idx)
    val_ds = FusionDataset(val_samples, processed_root / "skeleton", processed_root / "rgb_clips", label_to_idx)
    train_loader = DataLoader(train_ds, batch_size=int(p6["batch_size"]), shuffle=True, num_workers=int(p6["num_workers"]))
    val_loader = DataLoader(val_ds, batch_size=int(p6["batch_size"]), shuffle=False, num_workers=int(p6["num_workers"]))

    sk_ckpt = torch.load(args.skeleton_ckpt, map_location=device)
    rgb_ckpt = torch.load(args.rgb_ckpt, map_location=device)
    sk_model = SkeletonBiGRUClassifier(
        input_dim=int(cfg["phase4"]["input_dim"]),
        proj_dim=int(cfg["phase4"]["proj_dim"]),
        hidden_dim=int(cfg["phase4"]["hidden_dim"]),
        num_classes=len(labels),
        dropout=float(cfg["phase4"]["dropout"]),
    ).to(device)
    sk_model.load_state_dict(sk_ckpt["model_state"])

    rgb_model = RGBBiGRUClassifier(
        num_classes=len(labels),
        hidden_dim=int(cfg["phase5"]["hidden_dim"]),
        dropout=float(cfg["phase5"]["dropout"]),
        use_pretrained=False,
        freeze_blocks=int(cfg["phase5"]["freeze_blocks"]),
    ).to(device)
    rgb_model.load_state_dict(rgb_ckpt["model_state"])

    model = FusionClassifier(
        skeleton_encoder=sk_model,
        rgb_encoder=rgb_model,
        num_classes=len(labels),
        fusion_hidden=int(p6["fusion_hidden"]),
        dropout=float(p6["dropout"]),
    ).to(device)

    w = class_weight_tensor(train_samples, label_to_idx, device=device)
    criterion = torch.nn.CrossEntropyLoss(weight=w)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(p6["lr"]), weight_decay=float(p6["weight_decay"]))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, int(p6["scheduler_t_max"])))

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
        history.append({"epoch": epoch, "train_loss": train_loss, "val_macro_f1": val_f1})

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
            "skeleton_ckpt": str(args.skeleton_ckpt),
            "rgb_ckpt": str(args.rgb_ckpt),
        }
        torch.save(state, last_path)
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            state["best_val_macro_f1"] = best_val_f1
            torch.save(state, best_path)

    with (report_dir / "phase6_train_history.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["epoch", "train_loss", "val_macro_f1"])
        writer.writeheader()
        writer.writerows(history)

    (report_dir / "phase6_train_report.md").write_text(
        "\n".join(
            [
                "# Phase 6 Train Report",
                "",
                f"- Run mode: {run_name}",
                f"- Device: {device}",
                f"- Train samples: {len(train_samples)}",
                f"- Val samples: {len(val_samples)}",
                f"- Epochs: {epochs}",
                f"- Best val macro F1: {best_val_f1:.6f}",
                f"- Skeleton checkpoint: `{args.skeleton_ckpt}`",
                f"- RGB checkpoint: `{args.rgb_ckpt}`",
                f"- Best checkpoint: `{best_path}`",
                f"- Last checkpoint: `{last_path}`",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    write_json(
        report_dir / "phase6_status.json",
        {
            "phase": "phase6",
            "executed": True,
            "run_mode": run_name,
            "device": str(device),
            "train_completed": True,
            "eval_completed": False,
            "best_checkpoint": str(best_path),
            "last_checkpoint": str(last_path),
            "best_val_macro_f1": best_val_f1,
            "train_samples": len(train_samples),
            "val_samples": len(val_samples),
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
