from __future__ import annotations

import argparse
import csv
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
    evaluate_classifier,
    limit_samples,
    load_manifest_samples,
    load_success_ids,
    read_json,
    set_seed,
    split_samples,
    write_json,
)

warnings.filterwarnings("ignore", category=FutureWarning)


def build_fusion_model(cfg: dict, labels: list[str], device: torch.device) -> FusionClassifier:
    sk_ckpt = torch.load(Path(cfg["skeleton_checkpoint"]), map_location=device)
    rgb_ckpt = torch.load(Path(cfg["rgb_checkpoint"]), map_location=device)

    p4 = sk_ckpt["config"]["phase4"]
    p5 = rgb_ckpt["config"]["phase5"]

    sk_model = SkeletonBiGRUClassifier(
        input_dim=int(p4["input_dim"]),
        proj_dim=int(p4["proj_dim"]),
        hidden_dim=int(p4["hidden_dim"]),
        num_classes=len(sk_ckpt["idx_to_label"]),
        dropout=float(p4["dropout"]),
    ).to(device)
    sk_model.load_state_dict(sk_ckpt["model_state"])

    rgb_model = RGBBiGRUClassifier(
        num_classes=len(rgb_ckpt["idx_to_label"]),
        hidden_dim=int(p5["hidden_dim"]),
        dropout=float(p5["dropout"]),
        use_pretrained=False,
        freeze_blocks=int(p5["freeze_blocks"]),
    ).to(device)
    rgb_model.load_state_dict(rgb_ckpt["model_state"])

    fusion_cfg = cfg["fusion"]
    return FusionClassifier(
        skeleton_encoder=sk_model,
        rgb_encoder=rgb_model,
        num_classes=len(labels),
        fusion_hidden=int(fusion_cfg["fusion_hidden"]),
        dropout=float(fusion_cfg["dropout"]),
    ).to(device)


def hard_negative_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    label_to_idx: dict[str, int],
    pairs: list[list[str]],
    margin: float,
) -> torch.Tensor:
    losses = []
    for pair in pairs:
        if len(pair) != 2:
            continue
        a_name, b_name = pair
        if a_name not in label_to_idx or b_name not in label_to_idx:
            continue
        a_idx = label_to_idx[a_name]
        b_idx = label_to_idx[b_name]
        for true_idx, neg_idx in [(a_idx, b_idx), (b_idx, a_idx)]:
            mask = targets == true_idx
            if mask.any():
                gap = logits[mask, true_idx] - logits[mask, neg_idx]
                losses.append(torch.relu(margin - gap).mean())
    if not losses:
        return logits.new_tensor(0.0)
    return torch.stack(losses).mean()


def collect_logits(model, loader, device):
    logits_list = []
    targets_list = []
    model.eval()
    with torch.no_grad():
        for sk, rgb, y, _ in loader:
            logits = model(sk.to(device), rgb.to(device))
            logits_list.append(logits)
            targets_list.append(y.to(device))
    if not logits_list:
        return torch.empty(0, device=device), torch.empty(0, dtype=torch.long, device=device)
    return torch.cat(logits_list, dim=0), torch.cat(targets_list, dim=0)


def fit_temperature(logits: torch.Tensor, targets: torch.Tensor, max_iter: int) -> float:
    if logits.numel() == 0:
        return 1.0
    temperature = torch.nn.Parameter(torch.ones(1, device=logits.device))
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.LBFGS([temperature], lr=0.1, max_iter=max_iter)

    def closure():
        optimizer.zero_grad()
        loss = criterion(logits / temperature.clamp_min(1e-3), targets)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(temperature.detach().clamp_min(1e-3).item())


def mean_confidence_gap(logits: torch.Tensor, targets: torch.Tensor, temperature: float) -> tuple[float, float]:
    if logits.numel() == 0:
        return 0.0, 0.0
    probs = torch.softmax(logits / max(temperature, 1e-6), dim=1)
    conf, pred = probs.max(dim=1)
    acc = (pred == targets).float().mean().item()
    return float(conf.mean().item()), float(acc)


def main() -> int:
    parser = argparse.ArgumentParser(description="Train demo8 fusion finetune head.")
    parser.add_argument("--config", type=Path, default=Path("configs/demo8_training_config.json"))
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", type=Path, default=None)
    args = parser.parse_args()

    cfg = read_json(args.config)
    report_dir = Path(cfg["report_dir"])
    ckpt_dir = Path(cfg["checkpoint_dir"])
    report_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    set_seed(int(cfg["seed"]))
    device = torch.device("cuda" if torch.cuda.is_available() and cfg["device_preference"] == "cuda" else "cpu")

    samples = load_manifest_samples(Path(cfg["manifest_path"]))
    success = load_success_ids(Path(cfg["processed_root"]) / "metadata" / "skeleton_metadata.csv").intersection(
        load_success_ids(Path(cfg["processed_root"]) / "metadata" / "preprocess_metadata.csv")
    )
    samples = [sample for sample in samples if sample.clip_id in success and sample.gloss in set(cfg["labels"])]
    labels, label_to_idx = build_label_maps(samples)
    by_split = split_samples(samples)
    train_samples = by_split.get("train", [])
    val_samples = by_split.get("val", [])

    fusion_cfg = cfg["fusion"]
    if args.smoke:
        train_samples = limit_samples(train_samples, int(fusion_cfg["smoke"]["max_train"]))
        val_samples = limit_samples(val_samples, int(fusion_cfg["smoke"]["max_eval_per_split"]))
        epochs = int(fusion_cfg["smoke"]["epochs"])
        run_mode = "smoke"
    else:
        epochs = int(fusion_cfg["epochs"])
        run_mode = "full"

    train_ds = FusionDataset(train_samples, Path(cfg["processed_root"]) / "skeleton", Path(cfg["processed_root"]) / "rgb_clips", label_to_idx)
    val_ds = FusionDataset(val_samples, Path(cfg["processed_root"]) / "skeleton", Path(cfg["processed_root"]) / "rgb_clips", label_to_idx)
    train_loader = DataLoader(train_ds, batch_size=int(fusion_cfg["batch_size"]), shuffle=True, num_workers=int(fusion_cfg["num_workers"]))
    val_loader = DataLoader(val_ds, batch_size=int(fusion_cfg["batch_size"]), shuffle=False, num_workers=int(fusion_cfg["num_workers"]))

    model = build_fusion_model(cfg, labels, device)
    optimizer = torch.optim.AdamW(model.fusion.parameters(), lr=float(fusion_cfg["lr"]), weight_decay=float(fusion_cfg["weight_decay"]))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, int(fusion_cfg["scheduler_t_max"])))
    criterion = torch.nn.CrossEntropyLoss(weight=class_weight_tensor(train_samples, label_to_idx, device))

    start_epoch = 1
    best_val_f1 = -1.0
    best_path = ckpt_dir / "best.pt"
    last_path = ckpt_dir / "last.pt"
    if args.resume and args.resume.exists():
        resume = torch.load(args.resume, map_location=device)
        model.load_state_dict(resume["model_state"])
        optimizer.load_state_dict(resume["optimizer_state"])
        scheduler.load_state_dict(resume["scheduler_state"])
        start_epoch = int(resume["epoch"]) + 1
        best_val_f1 = float(resume.get("best_val_macro_f1", -1.0))

    history = []
    pair_list = list(cfg.get("hard_negative_pairs", []))
    for epoch in range(start_epoch, epochs + 1):
        model.train()
        running_loss = 0.0
        total = 0
        for sk, rgb, y, _ in train_loader:
            sk = sk.to(device)
            rgb = rgb.to(device)
            y = y.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(sk, rgb)
            ce_loss = criterion(logits, y)
            hn_loss = hard_negative_loss(
                logits,
                y,
                label_to_idx,
                pair_list,
                margin=float(fusion_cfg["hard_negative_margin"]),
            )
            loss = ce_loss + float(fusion_cfg["hard_negative_weight"]) * hn_loss
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * y.size(0)
            total += y.size(0)
        scheduler.step()
        val_metrics = evaluate_classifier(model, val_loader, device, labels, criterion=criterion, mode="fusion")
        epoch_loss = running_loss / max(total, 1)
        history.append(
            {
                "epoch": epoch,
                "train_loss": epoch_loss,
                "val_macro_f1": val_metrics["macro_f1"],
                "val_top1_accuracy": val_metrics["top1_accuracy"],
            }
        )
        state = {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "best_val_macro_f1": best_val_f1,
            "label_to_idx": label_to_idx,
            "idx_to_label": labels,
            "config": cfg,
            "run_mode": run_mode,
        }
        torch.save(state, last_path)
        if val_metrics["macro_f1"] > best_val_f1:
            best_val_f1 = float(val_metrics["macro_f1"])
            state["best_val_macro_f1"] = best_val_f1
            torch.save(state, best_path)

    best_ckpt = torch.load(best_path, map_location=device)
    model.load_state_dict(best_ckpt["model_state"])
    val_logits, val_targets = collect_logits(model, val_loader, device)
    temperature = fit_temperature(val_logits, val_targets, int(cfg["calibration"]["max_iter"])) if cfg["calibration"]["enabled"] else 1.0
    pre_conf, pre_acc = mean_confidence_gap(val_logits, val_targets, 1.0)
    post_conf, post_acc = mean_confidence_gap(val_logits, val_targets, temperature)

    (report_dir / "demo8_train_history.csv").write_text(
        "".join([
            "epoch,train_loss,val_macro_f1,val_top1_accuracy\n",
            *[
                f"{row['epoch']},{row['train_loss']:.6f},{row['val_macro_f1']:.6f},{row['val_top1_accuracy']:.6f}\n"
                for row in history
            ],
        ]),
        encoding="utf-8",
    )
    (ckpt_dir / "temperature.json").write_text(
        json_dumps(
            {
                "temperature": temperature,
                "fit_split": cfg["calibration"]["fit_split"],
                "pre_calibration_mean_confidence": pre_conf,
                "pre_calibration_accuracy": pre_acc,
                "post_calibration_mean_confidence": post_conf,
                "post_calibration_accuracy": post_acc,
            }
        ),
        encoding="utf-8",
    )
    (report_dir / "demo8_training_report.md").write_text(
        "\n".join(
            [
                "# Demo8 Training Report",
                "",
                f"- Run mode: {run_mode}",
                f"- Device: {device}",
                f"- Labels: {', '.join(labels)}",
                f"- Train samples: {len(train_samples)}",
                f"- Val samples: {len(val_samples)}",
                f"- Best val macro F1: {best_val_f1:.6f}",
                f"- Best checkpoint: `{best_path}`",
                f"- Last checkpoint: `{last_path}`",
                f"- Temperature scaling: {temperature:.4f}",
                f"- Hard negative pairs configured: {', '.join(['/'.join(pair) for pair in pair_list])}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (report_dir / "demo8_calibration_report.md").write_text(
        "\n".join(
            [
                "# Demo8 Calibration Report",
                "",
                f"- Temperature: {temperature:.4f}",
                f"- Pre-calibration mean confidence: {pre_conf:.4f}",
                f"- Pre-calibration accuracy: {pre_acc:.4f}",
                f"- Post-calibration mean confidence: {post_conf:.4f}",
                f"- Post-calibration accuracy: {post_acc:.4f}",
                f"- Confidence-accuracy gap before: {abs(pre_conf - pre_acc):.4f}",
                f"- Confidence-accuracy gap after: {abs(post_conf - post_acc):.4f}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    write_json(
        report_dir / "demo8_status.json",
        {
            "run_mode": run_mode,
            "train_completed": True,
            "best_checkpoint": str(best_path),
            "last_checkpoint": str(last_path),
            "temperature_path": str(ckpt_dir / "temperature.json"),
            "best_val_macro_f1": best_val_f1,
        },
    )
    return 0


def json_dumps(payload: dict) -> str:
    import json
    return json.dumps(payload, indent=2, ensure_ascii=False) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
