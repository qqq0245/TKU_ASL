from __future__ import annotations

import argparse
import csv
import json
import warnings
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from final29_train_common import (
    SkeletonBiGRUClassifier,
    SkeletonDataset,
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
            logits = model(x)
            pred = torch.argmax(logits, dim=1).cpu().tolist()
            ys.extend(y.tolist())
            ps.extend(pred)
    if not ys:
        return 0.0
    return float(f1_score(ys, ps, average="macro", zero_division=0))


def main() -> int:
    parser = argparse.ArgumentParser(description="Train final29 skeleton baseline.")
    parser.add_argument("--config", type=Path, default=Path("configs/final29_training_config.json"))
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", type=Path, default=None)
    args = parser.parse_args()

    cfg = read_json(args.config)
    p4 = cfg["phase4"]
    manifest_path = Path(cfg["manifest_path"])
    processed_root = Path(cfg["processed_root"])
    report_dir = Path(p4["report_dir"])
    ckpt_dir = Path(p4["checkpoint_dir"])
    report_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    set_seed(int(cfg["seed"]))
    device = torch.device("cuda" if torch.cuda.is_available() and cfg["device_preference"] == "cuda" else "cpu")

    samples = load_manifest_samples(manifest_path)
    sk_success = load_success_ids(processed_root / "metadata" / "skeleton_metadata.csv")
    samples = [s for s in samples if s.clip_id in sk_success]
    labels, label_to_idx = build_label_maps(samples)
    by_split = split_samples(samples)
    train_samples = by_split.get("train", [])
    val_samples = by_split.get("val", [])

    if args.smoke:
        train_samples = limit_samples(train_samples, int(p4["smoke"]["max_train"]))
        val_samples = limit_samples(val_samples, int(p4["smoke"]["max_eval_per_split"]))
        epochs = int(p4["smoke"]["epochs"])
        run_name = "smoke"
    else:
        epochs = int(p4["epochs"])
        run_name = "full"

    train_ds = SkeletonDataset(train_samples, processed_root / "skeleton", label_to_idx)
    val_ds = SkeletonDataset(val_samples, processed_root / "skeleton", label_to_idx)
    train_loader = DataLoader(train_ds, batch_size=int(p4["batch_size"]), shuffle=True, num_workers=int(p4["num_workers"]))
    val_loader = DataLoader(val_ds, batch_size=int(p4["batch_size"]), shuffle=False, num_workers=int(p4["num_workers"]))

    model = SkeletonBiGRUClassifier(
        input_dim=int(p4["input_dim"]),
        proj_dim=int(p4["proj_dim"]),
        hidden_dim=int(p4["hidden_dim"]),
        num_classes=len(labels),
        dropout=float(p4["dropout"]),
    ).to(device)

    w = class_weight_tensor(train_samples, label_to_idx, device=device)
    criterion = torch.nn.CrossEntropyLoss(weight=w)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(p4["lr"]), weight_decay=float(p4["weight_decay"]))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, int(p4["scheduler_t_max"])))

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
        }
        torch.save(state, last_path)
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            state["best_val_macro_f1"] = best_val_f1
            torch.save(state, best_path)

    hist_csv = report_dir / "phase4_train_history.csv"
    with hist_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["epoch", "train_loss", "val_macro_f1"])
        writer.writeheader()
        writer.writerows(history)

    report = report_dir / "phase4_train_report.md"
    report.write_text(
        "\n".join(
            [
                "# Phase 4 Train Report",
                "",
                f"- Run mode: {run_name}",
                f"- Device: {device}",
                f"- Train samples: {len(train_samples)}",
                f"- Val samples: {len(val_samples)}",
                f"- Epochs: {epochs}",
                f"- Best val macro F1: {best_val_f1:.6f}",
                f"- Best checkpoint: `{best_path}`",
                f"- Last checkpoint: `{last_path}`",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    status = {
        "phase": "phase4",
        "run_mode": run_name,
        "device": str(device),
        "train_completed": True,
        "eval_completed": False,
        "best_checkpoint": str(best_path),
        "last_checkpoint": str(last_path),
        "best_val_macro_f1": best_val_f1,
        "train_samples": len(train_samples),
        "val_samples": len(val_samples),
    }
    write_json(report_dir / "phase4_status.json", status)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
