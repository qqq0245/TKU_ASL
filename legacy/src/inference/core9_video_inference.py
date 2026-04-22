from __future__ import annotations

import csv
import json
import statistics
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from landmarks.core19_extractor import extract_frame_landmarks, frame_timestamp_ms, open_models
from sequences.core9_sequence_export import compute_uniform_indices
from training.core9_baseline_model import Core9PoolingBaseline
from training.core9_strategy_reset_model import Core9BiGRUAttentionPoolStrategyReset, Core9BiGRUMeanMaxPoolStrategyReset, Core9BiGRUMeanPoolStrategyReset, Core9BiGRUStrategyReset, Core9GRUStrategyReset
from training.core9_stage2_model import Stage2EmbeddingModel
from training.core9_enhanced_model import Core9EnhancedBiGRU, Core9EnhancedBiGRUMeanPool, Core9EnhancedBiGRUAttnPool
from data.feature_transform import FeatureTransformConfig, apply_transforms
from project_paths import PROJECT_ROOT, normalize_path_fields, resolve_legacy_path


ROOT = PROJECT_ROOT
REPORTS_DIR = ROOT / "reports"
FINAL_MANIFEST = REPORTS_DIR / "core9_v1_training_manifest_final.csv"
EXPERIMENT_INDEX = REPORTS_DIR / "legacy" / "core19" / "core19_round1_experiment_index.csv"
OBS_EVAL_MANIFEST = REPORTS_DIR / "core9_obs_eval_manifest.csv"
OBS_EVAL_RESULTS = REPORTS_DIR / "core9_obs_eval_results.csv"
OBS_EVAL_SUMMARY = REPORTS_DIR / "core9_obs_eval_summary.md"
OBS_EVAL_CONFIG = ROOT / "artifacts" / "core9_obs_eval" / "inference_config.json"

CLASS_NAMES = [
    "TEACHER",
    "STUDENT",
    "FAMILY",
    "WANT",
    "GO",
    "LEARN",
    "STUDY",
    "WORK",
    "SCHOOL",
]


@dataclass(frozen=True)
class InferenceConfig:
    checkpoint_path: str
    run_reference: str
    inference_config_reference: str
    hidden_dim: int
    dropout: float
    secondary_checkpoint_path: str | None = None
    secondary_run_reference: str | None = None
    switch_label: str | None = None
    switch_stability_min: float | None = None
    switch_false_trigger_max: float | None = None
    tertiary_checkpoint_path: str | None = None
    tertiary_run_reference: str | None = None
    tertiary_current_label: str | None = None
    tertiary_source_label: str | None = None
    tertiary_target_label: str | None = None
    tertiary_switch_stability_min: float | None = None
    tertiary_switch_false_trigger_max: float | None = None
    threshold: float = 0.40
    majority_window_min: int = 3
    stability_ratio_min: float = 0.50
    false_trigger_ratio_max: float = 0.50
    rolling_stride: int = 4
    min_live_frames: int = 8
    decision_mode: str = "accepted_majority"


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return [normalize_path_fields(row) for row in csv.DictReader(f)]


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _write_md(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _load_run_config(run_label: str) -> dict[str, Any]:
    if run_label.startswith("stage3_run_"):
        cfg_path = ROOT / "artifacts" / "core9_stage3" / run_label / "run_config.json"
        return json.loads(cfg_path.read_text(encoding="utf-8"))
    if run_label.startswith("stage2_run_"):
        cfg_path = ROOT / "artifacts" / "core9_strategy_reset" / run_label / "run_config.json"
        return json.loads(cfg_path.read_text(encoding="utf-8"))
    if run_label.startswith("strategy_reset_run_"):
        cfg_path = ROOT / "artifacts" / "core9_strategy_reset" / run_label / "run_config.json"
        return json.loads(cfg_path.read_text(encoding="utf-8"))
    phase, run_id = run_label.replace("phase", "").split("_run_")
    cfg_path = ROOT / "artifacts" / "core9" / f"phase{phase}_run_{run_id}" / "run_config.json"
    return json.loads(cfg_path.read_text(encoding="utf-8"))


def build_obs_eval_manifest() -> list[dict[str, Any]]:
    final_rows = [row for row in _read_csv(FINAL_MANIFEST) if row["experiment_split"] == "test" and row["exclude_from_train"] == "no"]
    index_rows = {row["sample_id"]: row for row in _read_csv(EXPERIMENT_INDEX)}

    out: list[dict[str, Any]] = []
    for row in final_rows:
        idx = index_rows.get(row["sample_id"])
        if idx is None:
            continue
        out.append(
            {
                "video_id": idx["video_id"],
                "video_path": str(resolve_legacy_path(idx["local_path"])),
                "expected_label": row["gloss"],
                "source_split": row["experiment_split"],
                "used_for_training": "no",
                "notes": f"sample_id={row['sample_id']};clip_boundary_type={idx['clip_boundary_type']}",
                "sample_id": row["sample_id"],
                "clip_start_frame": idx["clip_start_frame"],
                "clip_end_frame": idx["clip_end_frame"],
            }
        )
    _write_csv(OBS_EVAL_MANIFEST, out)
    return out


def load_model_from_run(
    run_label: str,
    device: torch.device,
    *,
    threshold: float = 0.40,
    stability_ratio_min: float = 0.50,
    false_trigger_ratio_max: float = 0.50,
    decision_mode: str = "accepted_majority",
) -> tuple[torch.nn.Module, InferenceConfig]:
    cfg = _load_run_config(run_label)
    if run_label.startswith(("stage2_run_", "stage3_run_")):
        artifacts_parent = "core9_strategy_reset" if run_label.startswith("stage2_run_") else "core9_stage3"
        checkpoint_path = ROOT / "artifacts" / artifacts_parent / run_label / "best.pt"
        model_family = str(cfg.get("model_family", "bigru_attnpool"))
        if model_family.endswith("_strategy_reset"):
            model_family = model_family.replace("_strategy_reset", "")
        model = Stage2EmbeddingModel(
            model_family=model_family,
            hidden_dim=int(cfg.get("hidden_dim", 128)),
            num_classes=len(CLASS_NAMES),
            dropout=float(cfg.get("dropout", 0.1)),
            head_type=str(cfg.get("head_type", "linear")),
            margin=float(cfg.get("margin", 0.3)),
            scale=float(cfg.get("scale", 30.0)),
        ).to(device)
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        inference_cfg = InferenceConfig(
            checkpoint_path=str(checkpoint_path),
            run_reference=run_label,
            inference_config_reference=str(OBS_EVAL_CONFIG),
            hidden_dim=int(cfg.get("hidden_dim", 128)),
            dropout=float(cfg.get("dropout", 0.1)),
            threshold=threshold,
            stability_ratio_min=stability_ratio_min,
            false_trigger_ratio_max=false_trigger_ratio_max,
            decision_mode=decision_mode,
        )
        OBS_EVAL_CONFIG.parent.mkdir(parents=True, exist_ok=True)
        OBS_EVAL_CONFIG.write_text(json.dumps(inference_cfg.__dict__, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
        return model, inference_cfg
    if run_label.startswith("strategy_reset_run_"):
        checkpoint_path = ROOT / "artifacts" / "core9_strategy_reset" / run_label / "best.pt"
        model_family = str(cfg.get("model_family", "gru_strategy_reset"))
        if model_family.startswith("bigru_meanmaxpool"):
            model = Core9BiGRUMeanMaxPoolStrategyReset(hidden_dim=int(cfg["hidden_dim"]), num_classes=len(CLASS_NAMES), dropout=float(cfg["dropout"])).to(device)
        elif model_family.startswith("bigru_attnpool"):
            model = Core9BiGRUAttentionPoolStrategyReset(hidden_dim=int(cfg["hidden_dim"]), num_classes=len(CLASS_NAMES), dropout=float(cfg["dropout"])).to(device)
        elif model_family.startswith("bigru_meanpool"):
            model = Core9BiGRUMeanPoolStrategyReset(hidden_dim=int(cfg["hidden_dim"]), num_classes=len(CLASS_NAMES), dropout=float(cfg["dropout"])).to(device)
        elif model_family.startswith("bigru"):
            model = Core9BiGRUStrategyReset(hidden_dim=int(cfg["hidden_dim"]), num_classes=len(CLASS_NAMES), dropout=float(cfg["dropout"])).to(device)
        else:
            model = Core9GRUStrategyReset(hidden_dim=int(cfg["hidden_dim"]), num_classes=len(CLASS_NAMES), dropout=float(cfg["dropout"])).to(device)
    else:
        phase, run_id = run_label.replace("phase", "").split("_run_")
        checkpoint_path = ROOT / "artifacts" / "core9" / f"phase{phase}_run_{run_id}" / "best_val_macro_f1.pt"
        model = Core9PoolingBaseline(hidden_dim=int(cfg["hidden_dim"]), num_classes=len(CLASS_NAMES), dropout=float(cfg["dropout"])).to(device)
    ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    inference_cfg = InferenceConfig(
        checkpoint_path=str(checkpoint_path),
        run_reference=run_label,
        inference_config_reference=str(OBS_EVAL_CONFIG),
        hidden_dim=int(cfg["hidden_dim"]),
        dropout=float(cfg["dropout"]),
        threshold=threshold,
        stability_ratio_min=stability_ratio_min,
        false_trigger_ratio_max=false_trigger_ratio_max,
        decision_mode=decision_mode,
    )
    OBS_EVAL_CONFIG.parent.mkdir(parents=True, exist_ok=True)
    OBS_EVAL_CONFIG.write_text(json.dumps(inference_cfg.__dict__, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    return model, inference_cfg


def _build_sequence(landmark_frames: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    frame_count = len(landmark_frames)
    if frame_count == 0:
        return np.zeros((96, 75, 4), dtype=np.float32), np.zeros((96,), dtype=np.uint8)
    landmarks = np.stack(landmark_frames).astype(np.float32)
    if frame_count < 96:
        sequence_tensor = np.zeros((96, 75, 4), dtype=np.float32)
        temporal_mask = np.zeros((96,), dtype=np.uint8)
        sequence_tensor[:frame_count] = landmarks
        temporal_mask[:frame_count] = 1
        return sequence_tensor, temporal_mask
    if frame_count > 96:
        indices = compute_uniform_indices(frame_count, 96)
        return landmarks[indices].astype(np.float32), np.ones((96,), dtype=np.uint8)
    return landmarks.astype(np.float32), np.ones((96,), dtype=np.uint8)


def _predict(model: torch.nn.Module, device: torch.device, landmark_frames: list[np.ndarray],
             *, feature_config: FeatureTransformConfig | None = None) -> tuple[str, float, np.ndarray]:
    x_np, mask_np = _build_sequence(landmark_frames)
    if feature_config is not None:
        x_enhanced, _ = apply_transforms(x_np, mask_np, feature_config)
        x = torch.from_numpy(x_enhanced).unsqueeze(0).to(device=device, dtype=torch.float32)
    else:
        x = torch.from_numpy(x_np).unsqueeze(0).to(device=device, dtype=torch.float32)
    mask = torch.from_numpy(mask_np).unsqueeze(0).to(device=device)
    with torch.no_grad():
        logits = model(x, mask)
        probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()
    pred_idx = int(np.argmax(probs))
    return CLASS_NAMES[pred_idx], float(probs[pred_idx]), probs


def load_enhanced_model(
    run_label: str,
    device: torch.device,
    *,
    threshold: float = 0.25,
    stability_ratio_min: float = 0.35,
    false_trigger_ratio_max: float = 0.60,
    decision_mode: str = "accepted_majority",
) -> tuple[torch.nn.Module, InferenceConfig, FeatureTransformConfig]:
    """Load an enhanced model with its feature transform config."""
    run_dir = ROOT / "artifacts" / "core9_enhanced" / run_label
    cfg = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))
    checkpoint_path = run_dir / "best.pt"

    # Build feature config from saved config
    feature_flags = {f.strip().lower() for f in cfg["features"].split(",")}
    feature_config = FeatureTransformConfig(
        keep_original=True,
        velocity="velocity" in feature_flags,
        acceleration="acceleration" in feature_flags,
        wrist_relative_hands="wrist_relative" in feature_flags,
        torso_relative="torso_relative" in feature_flags,
        hand_to_head="hand_to_head" in feature_flags,
        bone_lengths="bone_lengths" in feature_flags,
        visibility_weight="visibility_weight" in feature_flags,
    )
    feature_dim = feature_config.compute_feature_dim()

    model_family = cfg.get("model_family", "bigru_meanpool")
    if model_family == "bigru_attnpool":
        model = Core9EnhancedBiGRUAttnPool(input_dim=feature_dim, hidden_dim=int(cfg["hidden_dim"]),
                                            num_classes=len(CLASS_NAMES), dropout=float(cfg["dropout"])).to(device)
    elif model_family == "bigru_meanpool":
        model = Core9EnhancedBiGRUMeanPool(input_dim=feature_dim, hidden_dim=int(cfg["hidden_dim"]),
                                            num_classes=len(CLASS_NAMES), dropout=float(cfg["dropout"])).to(device)
    else:
        model = Core9EnhancedBiGRU(input_dim=feature_dim, hidden_dim=int(cfg["hidden_dim"]),
                                    num_classes=len(CLASS_NAMES), dropout=float(cfg["dropout"])).to(device)

    ckpt = torch.load(str(checkpoint_path), map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    inference_cfg = InferenceConfig(
        checkpoint_path=str(checkpoint_path),
        run_reference=run_label,
        inference_config_reference="enhanced",
        hidden_dim=int(cfg["hidden_dim"]),
        dropout=float(cfg["dropout"]),
        threshold=threshold,
        stability_ratio_min=stability_ratio_min,
        false_trigger_ratio_max=false_trigger_ratio_max,
        decision_mode=decision_mode,
    )
    return model, inference_cfg, feature_config


def _parse_temporal_stability_summary(summary: str) -> tuple[float, float]:
    parts: dict[str, str] = {}
    for piece in summary.split(";"):
        if "=" not in piece:
            continue
        key, value = piece.split("=", 1)
        parts[key] = value
    return float(parts.get("stability_ratio", 0.0)), float(parts.get("false_trigger_ratio", 1.0))


def _parse_confidence_summary(summary: str) -> float:
    parts: dict[str, str] = {}
    for piece in summary.split(";"):
        if "=" not in piece:
            continue
        key, value = piece.split("=", 1)
        parts[key] = value
    return float(parts.get("avg_conf", 0.0))


def _should_switch_to_secondary(
    secondary_result: dict[str, Any],
    *,
    switch_label: str,
    switch_stability_min: float,
    switch_false_trigger_max: float,
) -> bool:
    if secondary_result["predicted_label"] != switch_label:
        return False
    stability_ratio, false_trigger_ratio = _parse_temporal_stability_summary(secondary_result["temporal_stability_summary"])
    return stability_ratio >= switch_stability_min and false_trigger_ratio <= switch_false_trigger_max


def _relabel_eval_result(
    eval_result: dict[str, Any],
    *,
    new_predicted_label: str,
    expected_label: str,
    threshold: float,
    stability_ratio_min: float,
    false_trigger_ratio_max: float,
) -> dict[str, Any]:
    avg_conf = _parse_confidence_summary(eval_result["confidence_summary"])
    stability_ratio, false_trigger_ratio = _parse_temporal_stability_summary(eval_result["temporal_stability_summary"])
    failure_reasons: list[str] = []
    if new_predicted_label != expected_label:
        failure_reasons.append("wrong_class")
    if avg_conf < threshold:
        failure_reasons.append("low_confidence")
    if stability_ratio < stability_ratio_min:
        failure_reasons.append("unstable_prediction")
    if false_trigger_ratio > false_trigger_ratio_max:
        failure_reasons.append("false_trigger")
    updated = dict(eval_result)
    updated["predicted_label"] = new_predicted_label
    updated["pass_fail"] = "pass" if not failure_reasons else "fail"
    updated["failure_reason"] = ";".join(failure_reasons) if failure_reasons else "none"
    return updated


def extract_video_landmarks(
    video_path: str,
    clip_start_frame: int | None = None,
    clip_end_frame: int | None = None,
    pose_model: Any | None = None,
    hands_model: Any | None = None,
    timestamp_offset_ms: int = 0,
) -> dict[str, Any]:
    resolved_video_path = resolve_legacy_path(video_path)
    cap = cv2.VideoCapture(str(resolved_video_path))
    if not cap.isOpened():
        return {
            "ok": False,
            "failure_reason": "video_open_failed",
            "landmarks": [],
            "read_frames": 0,
        }

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    raw_frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    start_idx = max(0, int(clip_start_frame or 0))
    if start_idx > 0:
        start_idx -= 1
    end_idx = int(clip_end_frame) if clip_end_frame not in ("", None) else None
    if end_idx is not None and end_idx <= 0:
        end_idx = None
    elif end_idx is not None:
        end_idx -= 1
    if start_idx > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_idx)

    if end_idx is not None:
        max_frames_to_read = max(0, end_idx - start_idx + 1)
    elif raw_frame_count > 0:
        # Guard against decoder loops on malformed containers while keeping full-video behavior.
        max_frames_to_read = max(0, raw_frame_count - start_idx + 5)
    else:
        # Last-resort safety cap when metadata is missing or unreliable.
        max_frames_to_read = 10000

    owns_models = pose_model is None or hands_model is None
    if owns_models:
        pose_model, hands_model = open_models()

    sample_tags: set[str] = set()
    landmarks: list[np.ndarray] = []
    frame_idx = start_idx
    read_frames = 0
    try:
        while True:
            if end_idx is not None and frame_idx > end_idx:
                break
            if max_frames_to_read is not None and read_frames >= max_frames_to_read:
                break
            ok, frame = cap.read()
            if not ok:
                break
            timestamp_ms = frame_timestamp_ms(frame_idx, fps) + timestamp_offset_ms
            lm, _ = extract_frame_landmarks(frame, pose_model, hands_model, timestamp_ms, sample_tags)
            landmarks.append(lm.astype(np.float32))
            read_frames += 1
            frame_idx += 1
    finally:
        if owns_models:
            pose_model.close()
            hands_model.close()
        cap.release()

    if read_frames == 0:
        return {
            "ok": False,
            "failure_reason": "video_decode_zero_frames",
            "landmarks": [],
            "read_frames": 0,
        }

    return {
        "ok": True,
        "failure_reason": "none",
        "landmarks": landmarks,
        "read_frames": read_frames,
    }


def run_live_simulation_from_landmarks(
    model: Core9PoolingBaseline,
    device: torch.device,
    expected_label: str,
    cfg: InferenceConfig,
    landmarks: list[np.ndarray],
    read_frames: int,
) -> dict[str, Any]:
    if read_frames == 0 or not landmarks:
        return {
            "predicted_label": "",
            "pass_fail": "fail",
            "failure_reason": "video_decode_zero_frames",
            "confidence_summary": "none",
            "temporal_stability_summary": "none",
            "warning_tags": "none",
        }

    rolling_labels: list[str] = []
    rolling_confidences: list[float] = []
    for live_count in range(len(landmarks)):
        current_size = live_count + 1
        if current_size >= cfg.min_live_frames and ((current_size - cfg.min_live_frames) % cfg.rolling_stride == 0):
            label, conf, _ = _predict(model, device, landmarks[:current_size])
            rolling_labels.append(label)
            rolling_confidences.append(conf)

    if not rolling_labels:
        label, conf, _ = _predict(model, device, landmarks)
        rolling_labels = [label]
        rolling_confidences = [conf]

    accepted = [(label, conf) for label, conf in zip(rolling_labels, rolling_confidences) if conf >= cfg.threshold]
    all_votes = list(zip(rolling_labels, rolling_confidences))

    if cfg.decision_mode == "accepted_majority":
        used = accepted if accepted else all_votes
        vote_counter = Counter(label for label, _ in used)
        predicted_label, vote_count = vote_counter.most_common(1)[0]
        avg_conf = statistics.mean(conf for label, conf in used if label == predicted_label)
        stability_ratio = vote_count / max(1, len(used))
        decisions_count = len(used)
    elif cfg.decision_mode == "weighted_vote_all":
        score_by_label: dict[str, float] = {}
        count_by_label: dict[str, int] = {}
        for label, conf in all_votes:
            score_by_label[label] = score_by_label.get(label, 0.0) + conf
            count_by_label[label] = count_by_label.get(label, 0) + 1
        predicted_label = max(score_by_label.items(), key=lambda item: item[1])[0]
        avg_conf = score_by_label[predicted_label] / max(1, count_by_label[predicted_label])
        stability_ratio = count_by_label[predicted_label] / max(1, len(all_votes))
        decisions_count = len(all_votes)
    elif cfg.decision_mode == "last_step":
        predicted_label = rolling_labels[-1]
        avg_conf = rolling_confidences[-1]
        stability_ratio = sum(1 for label in rolling_labels if label == predicted_label) / max(1, len(rolling_labels))
        decisions_count = len(rolling_labels)
    elif cfg.decision_mode == "full_clip":
        predicted_label, avg_conf, _ = _predict(model, device, landmarks)
        stability_ratio = sum(1 for label in rolling_labels if label == predicted_label) / max(1, len(rolling_labels))
        decisions_count = len(rolling_labels)
    else:
        raise ValueError(f"unsupported decision_mode: {cfg.decision_mode}")

    false_trigger_ratio = sum(1 for label in rolling_labels if label != predicted_label) / max(1, len(rolling_labels))

    failure_reasons: list[str] = []
    if predicted_label != expected_label:
        failure_reasons.append("wrong_class")
    if avg_conf < cfg.threshold:
        failure_reasons.append("low_confidence")
    if stability_ratio < cfg.stability_ratio_min:
        failure_reasons.append("unstable_prediction")
    if false_trigger_ratio > cfg.false_trigger_ratio_max:
        failure_reasons.append("false_trigger")

    return {
        "predicted_label": predicted_label,
        "pass_fail": "pass" if not failure_reasons else "fail",
        "failure_reason": ";".join(failure_reasons) if failure_reasons else "none",
        "confidence_summary": f"avg_conf={avg_conf:.4f};threshold={cfg.threshold:.2f};decisions={decisions_count}",
        "temporal_stability_summary": f"stability_ratio={stability_ratio:.4f};false_trigger_ratio={false_trigger_ratio:.4f};raw_steps={len(rolling_labels)};frames={read_frames}",
        "warning_tags": "none",
    }


def run_video_live_simulation(
    model: Core9PoolingBaseline,
    device: torch.device,
    video_path: str,
    expected_label: str,
    cfg: InferenceConfig,
    clip_start_frame: int | None = None,
    clip_end_frame: int | None = None,
    pose_model: Any | None = None,
    hands_model: Any | None = None,
    timestamp_offset_ms: int = 0,
) -> dict[str, Any]:
    extraction_result = extract_video_landmarks(
        video_path=video_path,
        clip_start_frame=clip_start_frame,
        clip_end_frame=clip_end_frame,
        pose_model=pose_model,
        hands_model=hands_model,
        timestamp_offset_ms=timestamp_offset_ms,
    )
    if not extraction_result["ok"]:
        return {
            "predicted_label": "",
            "pass_fail": "fail",
            "failure_reason": extraction_result["failure_reason"],
            "confidence_summary": "none",
            "temporal_stability_summary": "none",
            "warning_tags": "none",
        }
    return run_live_simulation_from_landmarks(
        model=model,
        device=device,
        expected_label=expected_label,
        cfg=cfg,
        landmarks=extraction_result["landmarks"],
        read_frames=extraction_result["read_frames"],
    )


def run_obs_eval(
    run_label: str,
    device_name: str = "auto",
    *,
    threshold: float = 0.40,
    stability_ratio_min: float = 0.50,
    false_trigger_ratio_max: float = 0.50,
    decision_mode: str = "accepted_majority",
) -> dict[str, Any]:
    device = torch.device("cuda" if device_name == "auto" and torch.cuda.is_available() else device_name if device_name != "auto" else "cpu")
    manifest_rows = build_obs_eval_manifest()
    model, cfg = load_model_from_run(
        run_label,
        device,
        threshold=threshold,
        stability_ratio_min=stability_ratio_min,
        false_trigger_ratio_max=false_trigger_ratio_max,
        decision_mode=decision_mode,
    )

    results: list[dict[str, Any]] = []
    for row in manifest_rows:
        eval_result = run_video_live_simulation(
            model=model,
            device=device,
            video_path=row["video_path"],
            expected_label=row["expected_label"],
            cfg=cfg,
            clip_start_frame=int(row["clip_start_frame"]) if row["clip_start_frame"] else None,
            clip_end_frame=int(row["clip_end_frame"]) if row["clip_end_frame"] else None,
        )
        results.append(
            {
                "timestamp": __import__("time").strftime("%Y-%m-%d %H:%M:%S"),
                "run_reference": run_label,
                "checkpoint_used": cfg.checkpoint_path,
                "inference_config_reference": cfg.inference_config_reference,
                "video_id": row["video_id"],
                "expected_label": row["expected_label"],
                "predicted_label": eval_result["predicted_label"],
                "pass_fail": eval_result["pass_fail"],
                "failure_reason": eval_result["failure_reason"],
                "confidence_summary": eval_result["confidence_summary"],
                "temporal_stability_summary": eval_result["temporal_stability_summary"],
            }
        )

    _write_csv(OBS_EVAL_RESULTS, results)

    passed = [r for r in results if r["pass_fail"] == "pass"]
    failed = [r for r in results if r["pass_fail"] == "fail"]
    lines = [
        "# Core9 OBS Eval Summary",
        "",
        f"- run_reference: `{run_label}`",
        f"- checkpoint_used: `{cfg.checkpoint_path}`",
        f"- inference_config_reference: `{cfg.inference_config_reference}`",
        "- eval_mode: `equivalent_live_webcam_simulation_from_video`",
        f"- decision_mode: `{cfg.decision_mode}`",
        f"- threshold: `{cfg.threshold:.2f}`",
        f"- false_trigger_ratio_max: `{cfg.false_trigger_ratio_max:.2f}`",
        f"- total_videos: `{len(results)}`",
        f"- passed: `{len(passed)}`",
        f"- failed: `{len(failed)}`",
        f"- pass_rate: `{(len(passed) / len(results)) if results else 0.0:.4f}`",
        "",
        "## Failed Videos",
        "",
    ]
    if failed:
        for row in failed:
            lines.append(f"- `{row['video_id']}` expected=`{row['expected_label']}` predicted=`{row['predicted_label']}` reason=`{row['failure_reason']}`")
    else:
        lines.append("- none")
    _write_md(OBS_EVAL_SUMMARY, lines)

    return {
        "manifest_path": str(OBS_EVAL_MANIFEST),
        "results_path": str(OBS_EVAL_RESULTS),
        "summary_path": str(OBS_EVAL_SUMMARY),
        "passed": len(passed),
        "failed": len(failed),
        "total": len(results),
    }


def run_obs_eval_with_secondary_switch(
    primary_run_label: str,
    secondary_run_label: str,
    device_name: str = "auto",
    *,
    threshold: float = 0.40,
    stability_ratio_min: float = 0.50,
    false_trigger_ratio_max: float = 0.50,
    decision_mode: str = "accepted_majority",
    switch_label: str = "WORK",
    switch_stability_min: float = 0.40,
    switch_false_trigger_max: float = 0.60,
    tertiary_run_label: str | None = None,
    tertiary_current_label: str | None = None,
    tertiary_source_label: str | None = None,
    tertiary_target_label: str | None = None,
    tertiary_switch_stability_min: float = 0.0,
    tertiary_switch_false_trigger_max: float = 1.0,
) -> dict[str, Any]:
    device = torch.device("cuda" if device_name == "auto" and torch.cuda.is_available() else device_name if device_name != "auto" else "cpu")
    manifest_rows = build_obs_eval_manifest()
    primary_model, primary_cfg = load_model_from_run(
        primary_run_label,
        device,
        threshold=threshold,
        stability_ratio_min=stability_ratio_min,
        false_trigger_ratio_max=false_trigger_ratio_max,
        decision_mode=decision_mode,
    )
    secondary_model, secondary_cfg = load_model_from_run(
        secondary_run_label,
        device,
        threshold=threshold,
        stability_ratio_min=stability_ratio_min,
        false_trigger_ratio_max=false_trigger_ratio_max,
        decision_mode=decision_mode,
    )
    tertiary_model: torch.nn.Module | None = None
    tertiary_cfg: InferenceConfig | None = None
    if tertiary_run_label:
        tertiary_model, tertiary_cfg = load_model_from_run(
            tertiary_run_label,
            device,
            threshold=threshold,
            stability_ratio_min=stability_ratio_min,
            false_trigger_ratio_max=false_trigger_ratio_max,
            decision_mode=decision_mode,
        )

    combined_run_reference = f"{primary_run_label}+switch:{secondary_run_label}:{switch_label}"
    if tertiary_run_label and tertiary_source_label and tertiary_target_label and tertiary_current_label:
        combined_run_reference += f"+switch:{tertiary_run_label}:{tertiary_source_label}_to_{tertiary_target_label}"
    combined_cfg = InferenceConfig(
        checkpoint_path=primary_cfg.checkpoint_path,
        run_reference=combined_run_reference,
        inference_config_reference=str(OBS_EVAL_CONFIG),
        hidden_dim=primary_cfg.hidden_dim,
        dropout=primary_cfg.dropout,
        secondary_checkpoint_path=secondary_cfg.checkpoint_path,
        secondary_run_reference=secondary_run_label,
        switch_label=switch_label,
        switch_stability_min=switch_stability_min,
        switch_false_trigger_max=switch_false_trigger_max,
        tertiary_checkpoint_path=tertiary_cfg.checkpoint_path if tertiary_cfg else None,
        tertiary_run_reference=tertiary_run_label,
        tertiary_current_label=tertiary_current_label,
        tertiary_source_label=tertiary_source_label,
        tertiary_target_label=tertiary_target_label,
        tertiary_switch_stability_min=tertiary_switch_stability_min if tertiary_run_label else None,
        tertiary_switch_false_trigger_max=tertiary_switch_false_trigger_max if tertiary_run_label else None,
        threshold=threshold,
        stability_ratio_min=stability_ratio_min,
        false_trigger_ratio_max=false_trigger_ratio_max,
        decision_mode=decision_mode,
    )
    OBS_EVAL_CONFIG.parent.mkdir(parents=True, exist_ok=True)
    OBS_EVAL_CONFIG.write_text(json.dumps(combined_cfg.__dict__, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")

    results: list[dict[str, Any]] = []
    for row in manifest_rows:
        primary_eval = run_video_live_simulation(
            model=primary_model,
            device=device,
            video_path=row["video_path"],
            expected_label=row["expected_label"],
            cfg=primary_cfg,
            clip_start_frame=int(row["clip_start_frame"]) if row["clip_start_frame"] else None,
            clip_end_frame=int(row["clip_end_frame"]) if row["clip_end_frame"] else None,
        )
        secondary_eval = run_video_live_simulation(
            model=secondary_model,
            device=device,
            video_path=row["video_path"],
            expected_label=row["expected_label"],
            cfg=secondary_cfg,
            clip_start_frame=int(row["clip_start_frame"]) if row["clip_start_frame"] else None,
            clip_end_frame=int(row["clip_end_frame"]) if row["clip_end_frame"] else None,
        )
        use_secondary = _should_switch_to_secondary(
            secondary_eval,
            switch_label=switch_label,
            switch_stability_min=switch_stability_min,
            switch_false_trigger_max=switch_false_trigger_max,
        )
        chosen_eval = secondary_eval if use_secondary else primary_eval
        chosen_checkpoint = secondary_cfg.checkpoint_path if use_secondary else primary_cfg.checkpoint_path
        if tertiary_model is not None and tertiary_cfg is not None and tertiary_current_label and tertiary_source_label and tertiary_target_label:
            tertiary_eval = run_video_live_simulation(
                model=tertiary_model,
                device=device,
                video_path=row["video_path"],
                expected_label=row["expected_label"],
                cfg=tertiary_cfg,
                clip_start_frame=int(row["clip_start_frame"]) if row["clip_start_frame"] else None,
                clip_end_frame=int(row["clip_end_frame"]) if row["clip_end_frame"] else None,
            )
            if chosen_eval["predicted_label"] == tertiary_current_label and tertiary_eval["predicted_label"] == tertiary_source_label:
                stability_ratio, false_trigger_ratio = _parse_temporal_stability_summary(tertiary_eval["temporal_stability_summary"])
                if stability_ratio >= tertiary_switch_stability_min and false_trigger_ratio <= tertiary_switch_false_trigger_max:
                    chosen_eval = _relabel_eval_result(
                        tertiary_eval,
                        new_predicted_label=tertiary_target_label,
                        expected_label=row["expected_label"],
                        threshold=threshold,
                        stability_ratio_min=stability_ratio_min,
                        false_trigger_ratio_max=false_trigger_ratio_max,
                    )
                    chosen_checkpoint = tertiary_cfg.checkpoint_path
        results.append(
            {
                "timestamp": __import__("time").strftime("%Y-%m-%d %H:%M:%S"),
                "run_reference": combined_run_reference,
                "checkpoint_used": chosen_checkpoint,
                "inference_config_reference": combined_cfg.inference_config_reference,
                "video_id": row["video_id"],
                "expected_label": row["expected_label"],
                "predicted_label": chosen_eval["predicted_label"],
                "pass_fail": chosen_eval["pass_fail"],
                "failure_reason": chosen_eval["failure_reason"],
                "confidence_summary": chosen_eval["confidence_summary"],
                "temporal_stability_summary": chosen_eval["temporal_stability_summary"],
            }
        )

    _write_csv(OBS_EVAL_RESULTS, results)

    passed = [r for r in results if r["pass_fail"] == "pass"]
    failed = [r for r in results if r["pass_fail"] == "fail"]
    checkpoint_summary = f"{primary_cfg.checkpoint_path} | {secondary_cfg.checkpoint_path}"
    if tertiary_cfg is not None:
        checkpoint_summary += f" | {tertiary_cfg.checkpoint_path}"
    lines = [
        "# Core9 OBS Eval Summary",
        "",
        f"- run_reference: `{combined_run_reference}`",
        f"- checkpoint_used: `{checkpoint_summary}`",
        f"- inference_config_reference: `{combined_cfg.inference_config_reference}`",
        "- eval_mode: `equivalent_live_webcam_simulation_from_video`",
        f"- decision_mode: `{combined_cfg.decision_mode}`",
        f"- threshold: `{combined_cfg.threshold:.2f}`",
        f"- false_trigger_ratio_max: `{combined_cfg.false_trigger_ratio_max:.2f}`",
        f"- secondary_run_reference: `{secondary_run_label}`",
        f"- switch_rule: `use {secondary_run_label} when predicted_label={switch_label} and stability_ratio>={switch_stability_min:.2f} and false_trigger_ratio<={switch_false_trigger_max:.2f}`",
        f"- tertiary_run_reference: `{tertiary_run_label}`" if tertiary_run_label else "- tertiary_run_reference: `none`",
        (
            f"- tertiary_switch_rule: `when current_label={tertiary_current_label} and {tertiary_run_label} predicts {tertiary_source_label} with stability_ratio>={tertiary_switch_stability_min:.2f} and false_trigger_ratio<={tertiary_switch_false_trigger_max:.2f}, relabel to {tertiary_target_label}`"
            if tertiary_run_label and tertiary_current_label and tertiary_source_label and tertiary_target_label
            else "- tertiary_switch_rule: `none`"
        ),
        f"- total_videos: `{len(results)}`",
        f"- passed: `{len(passed)}`",
        f"- failed: `{len(failed)}`",
        f"- pass_rate: `{(len(passed) / len(results)) if results else 0.0:.4f}`",
        "",
        "## Failed Videos",
        "",
    ]
    if failed:
        for row in failed:
            lines.append(f"- `{row['video_id']}` expected=`{row['expected_label']}` predicted=`{row['predicted_label']}` reason=`{row['failure_reason']}`")
    else:
        lines.append("- none")
    _write_md(OBS_EVAL_SUMMARY, lines)

    return {
        "manifest_path": str(OBS_EVAL_MANIFEST),
        "results_path": str(OBS_EVAL_RESULTS),
        "summary_path": str(OBS_EVAL_SUMMARY),
        "passed": len(passed),
        "failed": len(failed),
        "total": len(results),
    }
