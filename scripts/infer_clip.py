from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import torch

from final29_train_common import FusionClassifier, RGBBiGRUClassifier, SkeletonBiGRUClassifier, read_json

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("GLOG_minloglevel", "3")

POSE_POINTS = 33
HAND_POINTS = 21
TOTAL_POINTS = 75
FEATURE_DIM = 4


def read_video_frames(video_path: Path) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(video_path))
    frames: list[np.ndarray] = []
    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(frame)
    cap.release()
    return frames


def sample_to_16(frames: list[np.ndarray], size: int = 224) -> np.ndarray:
    if len(frames) == 0:
        return np.zeros((16, size, size, 3), dtype=np.uint8)
    idx = np.linspace(0, len(frames) - 1, num=16, dtype=np.int32)
    out = []
    for i in idx:
        out.append(cv2.resize(frames[int(i)], (size, size), interpolation=cv2.INTER_AREA))
    return np.stack(out, axis=0).astype(np.uint8)


def normalize_rgb(frames16: np.ndarray) -> torch.Tensor:
    x = torch.from_numpy(frames16.astype(np.float32) / 255.0).permute(0, 3, 1, 2)
    mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)
    return (x - mean) / std


def extract_skeleton(frames16: np.ndarray) -> torch.Tensor:
    seq = np.zeros((16, TOTAL_POINTS, FEATURE_DIM), dtype=np.float32)
    with mp.solutions.holistic.Holistic(
        static_image_mode=False,
        model_complexity=1,
        smooth_landmarks=True,
        enable_segmentation=False,
        refine_face_landmarks=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as detector:
        for t in range(16):
            res = detector.process(frames16[t])
            if res.pose_landmarks:
                for i, lm in enumerate(res.pose_landmarks.landmark):
                    seq[t, i, :] = [lm.x, lm.y, lm.z, getattr(lm, "visibility", 0.0)]
            if res.left_hand_landmarks:
                for i, lm in enumerate(res.left_hand_landmarks.landmark):
                    seq[t, POSE_POINTS + i, :] = [lm.x, lm.y, lm.z, 1.0]
            if res.right_hand_landmarks:
                for i, lm in enumerate(res.right_hand_landmarks.landmark):
                    seq[t, POSE_POINTS + HAND_POINTS + i, :] = [lm.x, lm.y, lm.z, 1.0]
    seq = seq.reshape(16, -1)
    return torch.from_numpy(seq)


def build_models(config_path: Path, model_type: str, checkpoint: Path, device: torch.device):
    cfg = read_json(config_path)
    ckpt = torch.load(checkpoint, map_location=device)
    labels = ckpt["idx_to_label"]
    if model_type == "rgb":
        p5 = cfg["phase5"]
        model = RGBBiGRUClassifier(
            num_classes=len(labels),
            hidden_dim=int(p5["hidden_dim"]),
            dropout=float(p5["dropout"]),
            use_pretrained=False,
            freeze_blocks=int(p5["freeze_blocks"]),
        ).to(device)
        model.load_state_dict(ckpt["model_state"])
        model.eval()
        return model, labels, None

    p4 = cfg["phase4"]
    p5 = cfg["phase5"]
    p6 = cfg["phase6"]
    sk_ckpt = torch.load(Path("checkpoints/final29/skeleton/best.pt"), map_location=device)
    rgb_ckpt = torch.load(Path("checkpoints/final29/rgb/best.pt"), map_location=device)
    sk_model = SkeletonBiGRUClassifier(
        input_dim=int(p4["input_dim"]),
        proj_dim=int(p4["proj_dim"]),
        hidden_dim=int(p4["hidden_dim"]),
        num_classes=len(labels),
        dropout=float(p4["dropout"]),
    ).to(device)
    sk_model.load_state_dict(sk_ckpt["model_state"])
    rgb_model = RGBBiGRUClassifier(
        num_classes=len(labels),
        hidden_dim=int(p5["hidden_dim"]),
        dropout=float(p5["dropout"]),
        use_pretrained=False,
        freeze_blocks=int(p5["freeze_blocks"]),
    ).to(device)
    rgb_model.load_state_dict(rgb_ckpt["model_state"])
    model = FusionClassifier(
        skeleton_encoder=sk_model,
        rgb_encoder=rgb_model,
        num_classes=len(labels),
        fusion_hidden=int(p6["fusion_hidden"]),
        dropout=float(p6["dropout"]),
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, labels, (sk_model, rgb_model)


def main() -> int:
    parser = argparse.ArgumentParser(description="Infer single clip with final29 rgb/fusion model.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--model", choices=["fusion", "rgb"], default="fusion")
    parser.add_argument("--config", type=Path, default=Path("configs/final29_training_config.json"))
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--topk", type=int, default=5)
    parser.add_argument("--demo-constrained", action="store_true")
    parser.add_argument("--output-json", type=Path, default=Path("reports/phase7/clip_infer_result.json"))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.checkpoint is None:
        args.checkpoint = Path("checkpoints/final29/fusion/best.pt" if args.model == "fusion" else "checkpoints/final29/rgb/best.pt")
    model, labels, _ = build_models(args.config, args.model, args.checkpoint, device)

    frames = read_video_frames(args.input)
    clip = sample_to_16(frames, size=224)
    rgb_tensor = normalize_rgb(clip).unsqueeze(0).to(device)

    with torch.no_grad():
        if args.model == "rgb":
            logits = model(rgb_tensor)
        else:
            sk_tensor = extract_skeleton(clip).unsqueeze(0).to(device)
            logits = model(sk_tensor, rgb_tensor)
        probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()
    top_idx = np.argsort(-probs)[: args.topk]
    if args.demo_constrained:
        allowed = {"STUDENT", "GO", "SCHOOL", "STUDY", "BOOK", "MOTHER", "DRINK", "WATER"}
        filt = [i for i in np.argsort(-probs) if labels[int(i)] in allowed]
        if filt:
            top_idx = np.array(filt[: args.topk], dtype=np.int32)
    result = {
        "input": str(args.input),
        "model": args.model,
        "checkpoint": str(args.checkpoint),
        "top1": labels[int(top_idx[0])] if len(top_idx) else "",
        "top1_confidence": float(probs[int(top_idx[0])]) if len(top_idx) else 0.0,
        "topk": [{"gloss": labels[int(i)], "confidence": float(probs[int(i)])} for i in top_idx],
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
