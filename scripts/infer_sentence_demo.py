from __future__ import annotations

import argparse
import csv
import json
import os
import warnings
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch

from final29_train_common import FusionClassifier, RGBBiGRUClassifier, SkeletonBiGRUClassifier, read_json

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("GLOG_minloglevel", "3")
warnings.filterwarnings("ignore", category=FutureWarning)

POSE_POINTS = 33
HAND_POINTS = 21
TOTAL_POINTS = 75
FEATURE_DIM = 4

DEMO_VOCAB = ["STUDENT", "GO", "SCHOOL", "STUDY", "BOOK", "MOTHER", "DRINK", "WATER"]
DEMO_TEMPLATES = [
    ["STUDENT", "GO", "SCHOOL"],
    ["STUDENT", "STUDY", "BOOK"],
    ["MOTHER", "DRINK", "WATER"],
]


def load_mediapipe():
    import mediapipe as mp
    return mp


@dataclass
class DecodeConfig:
    window_size: int
    stride: int
    smoothing_window: int
    confidence_threshold: float
    min_token_run: int
    blank_gap_windows: int
    repeated_token_collapse: bool
    margin_threshold: float
    decode_mode: str
    topk: int


def clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def list_videos(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    exts = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}
    return sorted([p for p in path.rglob("*") if p.is_file() and p.suffix.lower() in exts])


def read_frames(video_path: Path) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(video_path))
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    return frames


def parse_expected_tokens(video_name: str) -> str:
    stem = Path(video_name).stem
    parts = stem.split("_")
    if len(parts) >= 4 and parts[0].lower().startswith("sentence"):
        return " ".join(parts[1:4])
    return ""


def sample_window(frames: list[np.ndarray], start: int, window_size: int, out_size: int = 224) -> np.ndarray:
    end = min(start + window_size, len(frames))
    chunk = frames[start:end]
    if len(chunk) == 0:
        return np.zeros((16, out_size, out_size, 3), dtype=np.uint8)
    idx = np.linspace(0, len(chunk) - 1, num=16, dtype=np.int32)
    out = [cv2.resize(chunk[int(i)], (out_size, out_size), interpolation=cv2.INTER_AREA) for i in idx]
    return np.stack(out, axis=0).astype(np.uint8)


def normalize_rgb(frames16: np.ndarray) -> torch.Tensor:
    x = torch.from_numpy(frames16.astype(np.float32) / 255.0).permute(0, 3, 1, 2)
    mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)
    return (x - mean) / std


def extract_skeleton(frames16: np.ndarray, detector) -> torch.Tensor:
    seq = np.zeros((16, TOTAL_POINTS, FEATURE_DIM), dtype=np.float32)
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
    return torch.from_numpy(seq.reshape(16, -1))


def moving_average(prob_list: list[np.ndarray], k: int) -> list[np.ndarray]:
    if k <= 1 or len(prob_list) <= 1:
        return prob_list
    out = []
    half = k // 2
    for i in range(len(prob_list)):
        l = max(0, i - half)
        r = min(len(prob_list), i + half + 1)
        out.append(np.mean(np.stack(prob_list[l:r], axis=0), axis=0))
    return out


def build_model(model_type: str, cfg: dict, device: torch.device, checkpoint: Path):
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
        return model, labels

    p4 = cfg["phase4"]
    p5 = cfg["phase5"]
    p6 = cfg["phase6"]
    sk_ckpt = torch.load(Path("checkpoints/final29/skeleton/best.pt"), map_location=device)
    rgb_ckpt = torch.load(Path("checkpoints/final29/rgb/best.pt"), map_location=device)
    sk_num_classes = len(sk_ckpt["idx_to_label"])
    rgb_num_classes = len(rgb_ckpt["idx_to_label"])
    sk_model = SkeletonBiGRUClassifier(
        input_dim=int(p4["input_dim"]),
        proj_dim=int(p4["proj_dim"]),
        hidden_dim=int(p4["hidden_dim"]),
        num_classes=sk_num_classes,
        dropout=float(p4["dropout"]),
    ).to(device)
    sk_model.load_state_dict(sk_ckpt["model_state"])
    rgb_model = RGBBiGRUClassifier(
        num_classes=rgb_num_classes,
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
    return model, labels


def decode_unconstrained(
    probs: list[np.ndarray],
    labels: list[str],
    topk_idx: list[np.ndarray],
    cfg: DecodeConfig,
) -> tuple[str, float, list[dict]]:
    smoothed = moving_average(probs, cfg.smoothing_window)
    segments: list[dict] = []
    current = None
    blanks = 0

    per_window = []
    for i, p in enumerate(smoothed):
        order = np.argsort(-p)
        best, second = int(order[0]), int(order[1])
        conf = float(p[best])
        margin = conf - float(p[second])
        token = labels[best]
        blank = conf < cfg.confidence_threshold or margin < cfg.margin_threshold
        tok = "BLANK" if blank else token
        per_window.append({"window_index": i, "token": tok, "conf": conf, "margin": margin})

        if tok == "BLANK":
            blanks += 1
            if current is not None and blanks > cfg.blank_gap_windows:
                segments.append(current)
                current = None
            continue

        blanks = 0
        if current is None or current["token"] != tok:
            if current is not None:
                segments.append(current)
            current = {"token": tok, "start": i, "end": i, "count": 1, "score": conf}
        else:
            current["end"] = i
            current["count"] += 1
            current["score"] += conf

    if current is not None:
        segments.append(current)

    kept = [s for s in segments if s["count"] >= cfg.min_token_run]

    if not kept:
        # top-k rescue by cumulative score and frequency
        label_to_score = {g: 0.0 for g in labels}
        label_to_cnt = {g: 0 for g in labels}
        label_first = {g: 10**9 for g in labels}
        for wi, p in enumerate(smoothed):
            tk = topk_idx[wi]
            for idx in tk:
                g = labels[int(idx)]
                label_to_score[g] += float(p[int(idx)])
                label_to_cnt[g] += 1
                label_first[g] = min(label_first[g], wi)
        rescue = []
        for g in labels:
            if label_to_cnt[g] >= cfg.min_token_run and label_to_score[g] >= cfg.confidence_threshold * cfg.min_token_run * 0.8:
                rescue.append((label_first[g], g, label_to_score[g]))
        rescue.sort(key=lambda x: (x[0], -x[2]))
        tokens = [r[1] for r in rescue[:3]]
    else:
        tokens = [s["token"] for s in kept]

    if cfg.repeated_token_collapse:
        collapsed = []
        prev = None
        for t in tokens:
            if t != prev:
                collapsed.append(t)
            prev = t
        tokens = collapsed

    avg_conf = float(np.mean([w["conf"] for w in per_window])) if per_window else 0.0
    return " ".join(tokens), avg_conf, kept


def decode_constrained_demo(probs: list[np.ndarray], labels: list[str], cfg: DecodeConfig) -> tuple[str, float, list[dict]]:
    smoothed = moving_average(probs, cfg.smoothing_window)
    l2i = {g: i for i, g in enumerate(labels)}
    # keep only allowed vocab for constrained mode
    valid_vocab = [g for g in DEMO_VOCAB if g in l2i]
    if not valid_vocab:
        return "", 0.0, []

    n = len(smoothed)
    template_scores = []
    for tpl in DEMO_TEMPLATES:
        if any(t not in l2i for t in tpl):
            continue
        seg_score = 0.0
        seg_rows = []
        for si, tok in enumerate(tpl):
            l = int(round(si * n / len(tpl)))
            r = int(round((si + 1) * n / len(tpl)))
            r = max(r, l + 1)
            idx = l2i[tok]
            vals = [float(smoothed[k][idx]) for k in range(l, min(r, n))]
            best = max(vals) if vals else 0.0
            seg_score += best
            seg_rows.append({"token": tok, "start_window": l, "end_window": min(r - 1, n - 1), "score": best})
        template_scores.append({"template": tpl, "score": seg_score, "segments": seg_rows})

    if not template_scores:
        return "", 0.0, []

    template_scores.sort(key=lambda x: x["score"], reverse=True)
    best = template_scores[0]
    seq = " ".join(best["template"])
    conf = float(best["score"] / max(1, len(best["template"])))
    return seq, conf, best["segments"]


def score_template_match(pred_tokens: list[str]) -> float:
    if not pred_tokens:
        return 0.0
    best = 0.0
    for template in DEMO_TEMPLATES:
        overlap = sum(1 for i, tok in enumerate(pred_tokens) if i < len(template) and template[i] == tok)
        best = max(best, overlap / max(len(template), len(pred_tokens), 1))
    return clamp01(best)


def score_template_candidates(pred_tokens: list[str]) -> tuple[float, float]:
    if not pred_tokens:
        return 0.0, 0.0
    scores = []
    for template in DEMO_TEMPLATES:
        overlap = sum(1 for i, tok in enumerate(pred_tokens) if i < len(template) and template[i] == tok)
        scores.append(overlap / max(len(template), len(pred_tokens), 1))
    scores.sort(reverse=True)
    best = scores[0] if scores else 0.0
    second = scores[1] if len(scores) > 1 else 0.0
    return clamp01(best), clamp01(best - second)


def compute_decision_confidence(
    window_rows: list[dict],
    predicted_sequence: str,
    segments: list[dict],
    decode_mode: str,
) -> dict[str, float]:
    if not window_rows:
        return {
            "raw_model_confidence": 0.0,
            "final_decision_confidence": 0.0,
            "avg_margin": 0.0,
            "segment_consistency": 0.0,
            "template_match": 0.0,
            "template_margin": 0.0,
            "collapse_stability": 0.0,
        }

    raw_model_confidence = float(np.mean([float(r.get("top1_conf_raw", 0.0)) for r in window_rows]))
    avg_smooth_conf = float(np.mean([float(r.get("top1_conf_smooth", 0.0)) for r in window_rows]))
    avg_margin = float(np.mean([float(r.get("margin_smooth", 0.0)) for r in window_rows]))

    stable_tokens = [str(r.get("top1_smooth", "")).strip() for r in window_rows if str(r.get("top1_smooth", "")).strip() and str(r.get("top1_smooth", "")).strip() != "BLANK"]
    if stable_tokens:
        token_counts: dict[str, int] = {}
        for token in stable_tokens:
            token_counts[token] = token_counts.get(token, 0) + 1
        segment_consistency = max(token_counts.values()) / len(stable_tokens)
    else:
        segment_consistency = 0.0

    collapsed = []
    prev = None
    for token in stable_tokens:
        if token != prev:
            collapsed.append(token)
        prev = token
    pred_tokens = [token for token in predicted_sequence.split() if token.strip()]
    if collapsed or pred_tokens:
        collapse_stability = min(len(collapsed), len(pred_tokens)) / max(len(collapsed), len(pred_tokens), 1)
    else:
        collapse_stability = 0.0

    if decode_mode == "constrained_demo":
        template_match, template_margin = score_template_candidates(pred_tokens)
    else:
        template_match, template_margin = clamp01(collapse_stability), clamp01(avg_margin / 0.20)
    segment_avg = float(np.mean([float(seg.get("score", avg_smooth_conf)) for seg in segments])) if segments else avg_smooth_conf

    final_decision_confidence = (
        0.20 * clamp01(raw_model_confidence / 0.45)
        + 0.20 * clamp01(segment_avg / 0.55)
        + 0.15 * clamp01(avg_margin / 0.20)
        + 0.20 * clamp01(segment_consistency)
        + 0.20 * clamp01(template_match)
        + 0.05 * clamp01(template_margin / 0.20)
        + 0.10 * clamp01(collapse_stability)
    )

    return {
        "raw_model_confidence": raw_model_confidence,
        "final_decision_confidence": clamp01(final_decision_confidence),
        "avg_margin": avg_margin,
        "segment_consistency": float(segment_consistency),
        "template_match": float(template_match),
        "template_margin": float(template_margin),
        "collapse_stability": float(collapse_stability),
    }


def run_windows(model_type: str, model, labels: list[str], video_path: Path, cfg: DecodeConfig, detector) -> tuple[list[dict], str, float, list[dict], dict]:
    device = next(model.parameters()).device
    frames = read_frames(video_path)
    if len(frames) == 0:
        return [], "", 0.0, []

    starts = list(range(0, max(1, len(frames) - cfg.window_size + 1), cfg.stride))
    if starts[-1] != max(0, len(frames) - cfg.window_size):
        starts.append(max(0, len(frames) - cfg.window_size))

    probs_list: list[np.ndarray] = []
    topk_idx: list[np.ndarray] = []
    window_rows: list[dict] = []

    for wi, st in enumerate(starts):
        clip16 = sample_window(frames, st, cfg.window_size)
        rgb_tensor = normalize_rgb(clip16).unsqueeze(0).to(device)
        with torch.no_grad():
            if model_type == "rgb":
                logits = model(rgb_tensor)
            else:
                if detector is None:
                    raise RuntimeError("MediaPipe detector is required for fusion model.")
                sk = extract_skeleton(clip16, detector).unsqueeze(0).to(device)
                logits = model(sk, rgb_tensor)
            probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()
        probs_list.append(probs)
        tk = np.argsort(-probs)[: cfg.topk]
        topk_idx.append(tk)
        window_rows.append(
            {
                "video_path": str(video_path),
                "model": model_type,
                "decode_mode": cfg.decode_mode,
                "window_index": wi,
                "start_frame": st,
                "end_frame": min(len(frames) - 1, st + cfg.window_size - 1),
                "top1_raw": labels[int(tk[0])],
                "top1_conf_raw": float(probs[int(tk[0])]),
                "top2_raw": labels[int(tk[1])] if len(tk) > 1 else "",
                "top2_conf_raw": float(probs[int(tk[1])]) if len(tk) > 1 else 0.0,
                "margin_raw": float(probs[int(tk[0])] - probs[int(tk[1])]) if len(tk) > 1 else 0.0,
                "topk_raw": "|".join([f"{labels[int(i)]}:{float(probs[int(i)]):.4f}" for i in tk]),
            }
        )

    if cfg.decode_mode == "constrained_demo":
        seq, avg_conf, segs = decode_constrained_demo(probs_list, labels, cfg)
    else:
        seq, avg_conf, segs = decode_unconstrained(probs_list, labels, topk_idx, cfg)

    # attach smoothed top1 for diagnostics
    smooth = moving_average(probs_list, cfg.smoothing_window)
    for i, p in enumerate(smooth):
        tk = np.argsort(-p)
        b1 = int(tk[0])
        b2 = int(tk[1]) if len(tk) > 1 else b1
        conf = float(p[b1])
        margin = conf - float(p[b2])
        blank = conf < cfg.confidence_threshold or margin < cfg.margin_threshold
        window_rows[i]["top1_smooth"] = "BLANK" if blank else labels[b1]
        window_rows[i]["top1_conf_smooth"] = conf
        window_rows[i]["margin_smooth"] = margin

    confidence_stats = compute_decision_confidence(window_rows, seq, segs, cfg.decode_mode)
    return window_rows, seq, avg_conf, segs, confidence_stats


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description="Sentence-level demo inference with heuristic decoding and constrained mode.")
    parser.add_argument("--input", type=Path, default=Path("dataset/processed/final29/demo_inputs"))
    parser.add_argument("--models", type=str, default="fusion,rgb", help="comma list: fusion,rgb")
    parser.add_argument("--decode-mode", choices=["unconstrained", "constrained_demo"], default="unconstrained")
    parser.add_argument("--config", type=Path, default=Path("configs/final29_training_config.json"))
    parser.add_argument("--fusion-checkpoint", type=Path, default=Path("checkpoints/final29/fusion/best.pt"))
    parser.add_argument("--rgb-checkpoint", type=Path, default=Path("checkpoints/final29/rgb/best.pt"))
    parser.add_argument("--window-size", type=int, default=32)
    parser.add_argument("--stride", type=int, default=8)
    parser.add_argument("--smoothing-window", type=int, default=3)
    parser.add_argument("--confidence-threshold", type=float, default=0.30)
    parser.add_argument("--min-token-run", type=int, default=2)
    parser.add_argument("--blank-gap-frames", type=int, default=8)
    parser.add_argument("--repeated-token-collapse", action="store_true")
    parser.add_argument("--suppress-low-margin-predictions", type=float, default=0.08)
    parser.add_argument("--enable-fallback", action="store_true")
    parser.add_argument("--fallback-model", choices=["rgb", "fusion"], default="rgb")
    parser.add_argument("--fallback-confidence-threshold", type=float, default=0.35)
    parser.add_argument("--topk", type=int, default=5)
    parser.add_argument("--window-csv", type=Path, default=Path("reports/phase7/phase7_window_predictions.csv"))
    parser.add_argument("--sequence-csv", type=Path, default=Path("reports/phase7/phase7_sequence_outputs.csv"))
    parser.add_argument("--status-json", type=Path, default=Path("reports/phase7/phase7_status.json"))
    args = parser.parse_args()

    cfg = read_json(args.config)
    videos = list_videos(args.input)
    models = [m.strip().lower() for m in args.models.split(",") if m.strip()]
    device = torch.device("cuda" if torch.cuda.is_available() and cfg.get("device_preference") == "cuda" else "cpu")

    dec_cfg = DecodeConfig(
        window_size=args.window_size,
        stride=args.stride,
        smoothing_window=args.smoothing_window,
        confidence_threshold=args.confidence_threshold,
        min_token_run=max(1, args.min_token_run),
        blank_gap_windows=max(0, int(round(args.blank_gap_frames / max(1, args.stride)))),
        repeated_token_collapse=bool(args.repeated_token_collapse),
        margin_threshold=max(0.0, args.suppress_low_margin_predictions),
        decode_mode=args.decode_mode,
        topk=args.topk,
    )

    model_cache = {}
    for m in set(models + ([args.fallback_model] if args.enable_fallback else [])):
        ckpt = args.fusion_checkpoint if m == "fusion" else args.rgb_checkpoint
        model_cache[m] = build_model(m, cfg, device, ckpt)

    window_rows: list[dict] = []
    seq_rows: list[dict] = []
    seg_rows: list[dict] = []

    mp = load_mediapipe()
    with mp.solutions.holistic.Holistic(
        static_image_mode=False,
        model_complexity=1,
        smooth_landmarks=True,
        enable_segmentation=False,
        refine_face_landmarks=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as detector:
        for vp in videos:
            expected = parse_expected_tokens(vp.name)
            per_model = {}
            for m in models:
                model, labels = model_cache[m]
                w, seq, conf, segs, conf_stats = run_windows(m, model, labels, vp, dec_cfg, detector)
                window_rows.extend(w)
                for s in segs:
                    seg_rows.append(
                        {
                            "video_path": str(vp),
                            "model": m,
                            "decode_mode": args.decode_mode,
                            "token": s.get("token", ""),
                            "start_window": s.get("start", s.get("start_window", -1)),
                            "end_window": s.get("end", s.get("end_window", -1)),
                            "count_or_len": s.get("count", 1),
                            "score": s.get("score", 0.0),
                        }
                    )
                per_model[m] = {"seq": seq, "conf": conf, **conf_stats}
                seq_rows.append(
                    {
                        "video_path": str(vp),
                        "model": m,
                        "decode_mode": args.decode_mode,
                        "expected_sequence": expected,
                        "pred_sequence": seq,
                        "num_windows": len([x for x in w if x["video_path"] == str(vp)]),
                        "avg_confidence": conf,
                        "raw_model_confidence": conf_stats["raw_model_confidence"],
                        "final_decision_confidence": conf_stats["final_decision_confidence"],
                        "avg_margin": conf_stats["avg_margin"],
                        "segment_consistency": conf_stats["segment_consistency"],
                        "template_match": conf_stats["template_match"],
                        "template_margin": conf_stats["template_margin"],
                        "collapse_stability": conf_stats["collapse_stability"],
                        "used_fallback": "no",
                        "fallback_reason": "",
                        "status": "ok" if seq or args.decode_mode == "constrained_demo" else "empty_sequence",
                    }
                )

            # fallback decision on primary fusion path
            if args.enable_fallback and "fusion" in per_model and args.fallback_model in per_model:
                base = per_model["fusion"]
                fb = per_model[args.fallback_model]
                broken = (not base["seq"]) or (len(base["seq"].split()) <= 1 and args.decode_mode == "unconstrained")
                if base["conf"] < args.fallback_confidence_threshold or broken:
                    if fb["conf"] >= base["conf"] and fb["seq"]:
                        seq_rows.append(
                            {
                                "video_path": str(vp),
                                "model": "fusion_with_fallback",
                                "decode_mode": args.decode_mode,
                                "expected_sequence": expected,
                                "pred_sequence": fb["seq"],
                                "num_windows": 0,
                                "avg_confidence": fb["conf"],
                                "raw_model_confidence": fb.get("raw_model_confidence", 0.0),
                                "final_decision_confidence": fb.get("final_decision_confidence", 0.0),
                                "avg_margin": fb.get("avg_margin", 0.0),
                                "segment_consistency": fb.get("segment_consistency", 0.0),
                                "template_match": fb.get("template_match", 0.0),
                                "template_margin": fb.get("template_margin", 0.0),
                                "collapse_stability": fb.get("collapse_stability", 0.0),
                                "used_fallback": "yes",
                                "fallback_reason": f"fusion_low_conf_or_broken->{args.fallback_model}",
                                "status": "ok",
                            }
                        )
                    else:
                        seq_rows.append(
                            {
                                "video_path": str(vp),
                                "model": "fusion_with_fallback",
                                "decode_mode": args.decode_mode,
                                "expected_sequence": expected,
                                "pred_sequence": base["seq"],
                                "num_windows": 0,
                                "avg_confidence": base["conf"],
                                "raw_model_confidence": base.get("raw_model_confidence", 0.0),
                                "final_decision_confidence": base.get("final_decision_confidence", 0.0),
                                "avg_margin": base.get("avg_margin", 0.0),
                                "segment_consistency": base.get("segment_consistency", 0.0),
                                "template_match": base.get("template_match", 0.0),
                                "template_margin": base.get("template_margin", 0.0),
                                "collapse_stability": base.get("collapse_stability", 0.0),
                                "used_fallback": "no",
                                "fallback_reason": "fallback_not_better",
                                "status": "ok" if base["seq"] else "empty_sequence",
                            }
                        )

    write_csv(
        args.window_csv,
        window_rows,
        [
            "video_path",
            "model",
            "decode_mode",
            "window_index",
            "start_frame",
            "end_frame",
            "top1_raw",
            "top1_conf_raw",
            "top2_raw",
            "top2_conf_raw",
            "margin_raw",
            "topk_raw",
            "top1_smooth",
            "top1_conf_smooth",
            "margin_smooth",
        ],
    )
    write_csv(
        args.sequence_csv,
        seq_rows,
        [
            "video_path",
            "model",
            "decode_mode",
            "expected_sequence",
            "pred_sequence",
            "num_windows",
            "avg_confidence",
            "raw_model_confidence",
            "final_decision_confidence",
            "avg_margin",
            "segment_consistency",
            "template_match",
            "template_margin",
            "collapse_stability",
            "used_fallback",
            "fallback_reason",
            "status",
        ],
    )
    seg_csv = args.sequence_csv.parent / "phase7b_segment_analysis.csv"
    write_csv(
        seg_csv,
        seg_rows,
        ["video_path", "model", "decode_mode", "token", "start_window", "end_window", "count_or_len", "score"],
    )

    status = {
        "phase": "phase7b",
        "input": str(args.input),
        "models": models,
        "decode_mode": args.decode_mode,
        "videos_processed": len(videos),
        "window_size": args.window_size,
        "stride": args.stride,
        "smoothing_window": args.smoothing_window,
        "confidence_threshold": args.confidence_threshold,
        "min_token_run": args.min_token_run,
        "blank_gap_frames": args.blank_gap_frames,
        "margin_threshold": args.suppress_low_margin_predictions,
        "fallback_enabled": args.enable_fallback,
        "fallback_model": args.fallback_model,
        "window_csv": str(args.window_csv),
        "sequence_csv": str(args.sequence_csv),
        "segment_csv": str(seg_csv),
        "ready": len(videos) > 0,
    }
    args.status_json.parent.mkdir(parents=True, exist_ok=True)
    args.status_json.write_text(json.dumps(status, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
