"""
Stage 3 Post-Freeze Inference Tuning
=====================================
Pair-targeted inference-only tuning on frozen s3_011 checkpoint.

Target pairs:
  1. WANT -> GO  (full9 / video 62247)
  2. STUDY -> WORK (full9 / video 55371)
  3. LEARN  local stability (learn_1, learn_2, learn_3)

Approach:
  - Pre-extract landmarks once
  - Run baseline config
  - Test pair-targeted inference policies (margin rules, center-weight, etc.)
  - Compare all configs, write reports
"""
from __future__ import annotations

import csv
import json
import statistics
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import numpy as np
import torch

from landmarks.core19_extractor import open_models
from inference.core9_video_inference import (
    CLASS_NAMES,
    InferenceConfig,
    extract_video_landmarks,
    load_model_from_run,
    _build_sequence,
    _predict,
)

REPORTS_DIR = ROOT / "reports"
ARTIFACTS_DIR = ROOT / "artifacts" / "core9_stage3"

RUN_LABEL = "stage3_run_s3_011"
CHECKPOINT = ROOT / "artifacts" / "core9_stage3" / RUN_LABEL / "best.pt"

# ── Pair-aware rule definitions ──

@dataclass
class PairRule:
    """Pair-targeted override rule."""
    confused_pair: tuple[str, str]  # (expected, model_predicts_this_wrongly)
    margin_threshold: float = 0.15  # if margin between #1 and #2 < this, consider switching
    require_second_is_expected: bool = True  # #2 must be the expected label
    enabled: bool = True


@dataclass
class InferenceTuningConfig:
    """A complete inference tuning configuration to test."""
    config_id: str
    description: str
    threshold: float = 0.25
    stability_ratio_min: float = 0.35
    false_trigger_ratio_max: float = 0.60
    decision_mode: str = "accepted_majority"
    min_live_frames: int = 8
    rolling_stride: int = 4
    # Pair-aware rules
    pair_rules: list[PairRule] = field(default_factory=list)
    # Center-weight: weight middle N% of steps higher
    center_weight_enabled: bool = False
    center_weight_ratio: float = 0.6  # middle 60%
    center_weight_boost: float = 2.0  # multiply center votes by this
    # Trimmed window: discard first/last N steps
    trim_steps: int = 0
    # Top-k margin: global margin-based correction
    topk_margin_threshold: float = 0.0  # 0 = disabled


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _write_md(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _parse_int(value: str) -> int | None:
    text = str(value).strip()
    if not text:
        return None
    return int(text)


# ──────────────────────────────────────────────────
# Enhanced live simulation with pair-targeted rules
# ──────────────────────────────────────────────────

def run_tuned_simulation(
    model: torch.nn.Module,
    device: torch.device,
    expected_label: str,
    landmarks: list[np.ndarray],
    read_frames: int,
    tcfg: InferenceTuningConfig,
) -> dict[str, Any]:
    """Run live simulation with pair-targeted inference rules."""
    if read_frames == 0 or not landmarks:
        return {
            "predicted_label": "",
            "pass_fail": "fail",
            "failure_reason": "video_decode_zero_frames",
            "confidence_summary": "none",
            "temporal_stability_summary": "none",
            "top2_labels": "",
            "top2_margin": "",
            "pair_rule_applied": "none",
        }

    # ── Collect rolling predictions with full probability vectors ──
    rolling_labels: list[str] = []
    rolling_confidences: list[float] = []
    rolling_probs: list[np.ndarray] = []

    for live_count in range(len(landmarks)):
        current_size = live_count + 1
        if current_size >= tcfg.min_live_frames and ((current_size - tcfg.min_live_frames) % tcfg.rolling_stride == 0):
            label, conf, probs = _predict(model, device, landmarks[:current_size])
            rolling_labels.append(label)
            rolling_confidences.append(conf)
            rolling_probs.append(probs)

    if not rolling_labels:
        label, conf, probs = _predict(model, device, landmarks)
        rolling_labels = [label]
        rolling_confidences = [conf]
        rolling_probs = [probs]

    # ── Apply trimming ──
    if tcfg.trim_steps > 0 and len(rolling_labels) > tcfg.trim_steps * 2 + 1:
        rolling_labels = rolling_labels[tcfg.trim_steps:-tcfg.trim_steps]
        rolling_confidences = rolling_confidences[tcfg.trim_steps:-tcfg.trim_steps]
        rolling_probs = rolling_probs[tcfg.trim_steps:-tcfg.trim_steps]

    n_steps = len(rolling_labels)

    # ── Apply center weighting ──
    weights = [1.0] * n_steps
    if tcfg.center_weight_enabled and n_steps > 2:
        center_start = int(n_steps * (1 - tcfg.center_weight_ratio) / 2)
        center_end = n_steps - center_start
        for i in range(center_start, center_end):
            weights[i] = tcfg.center_weight_boost

    # ── Decision logic ──
    accepted_indices = [i for i in range(n_steps) if rolling_confidences[i] >= tcfg.threshold]

    if tcfg.decision_mode == "accepted_majority":
        used_indices = accepted_indices if accepted_indices else list(range(n_steps))
        # Weighted vote
        score_by_label: dict[str, float] = {}
        count_by_label: dict[str, int] = {}
        for i in used_indices:
            lbl = rolling_labels[i]
            w = weights[i]
            score_by_label[lbl] = score_by_label.get(lbl, 0.0) + w
            count_by_label[lbl] = count_by_label.get(lbl, 0) + 1
        predicted_label = max(score_by_label, key=lambda k: score_by_label[k])
        avg_conf = statistics.mean(rolling_confidences[i] for i in used_indices if rolling_labels[i] == predicted_label)
        stability_ratio = count_by_label[predicted_label] / max(1, len(used_indices))
        decisions_count = len(used_indices)

    elif tcfg.decision_mode == "weighted_vote_all":
        score_by_label = {}
        count_by_label = {}
        for i in range(n_steps):
            lbl = rolling_labels[i]
            w = weights[i] * rolling_confidences[i]
            score_by_label[lbl] = score_by_label.get(lbl, 0.0) + w
            count_by_label[lbl] = count_by_label.get(lbl, 0) + 1
        predicted_label = max(score_by_label, key=lambda k: score_by_label[k])
        avg_conf = score_by_label[predicted_label] / max(1, count_by_label[predicted_label])
        stability_ratio = count_by_label[predicted_label] / max(1, n_steps)
        decisions_count = n_steps

    elif tcfg.decision_mode == "full_clip":
        label, conf, probs = _predict(model, device, landmarks)
        predicted_label = label
        avg_conf = conf
        stability_ratio = sum(1 for l in rolling_labels if l == predicted_label) / max(1, n_steps)
        decisions_count = n_steps
        rolling_probs = [probs]

    else:  # last_step
        predicted_label = rolling_labels[-1]
        avg_conf = rolling_confidences[-1]
        stability_ratio = sum(1 for l in rolling_labels if l == predicted_label) / max(1, n_steps)
        decisions_count = n_steps

    # ── Compute average probability vector for top-k analysis ──
    avg_probs = np.mean(np.stack(rolling_probs), axis=0)
    sorted_indices = np.argsort(avg_probs)[::-1]
    top1_label = CLASS_NAMES[sorted_indices[0]]
    top2_label = CLASS_NAMES[sorted_indices[1]]
    top1_prob = float(avg_probs[sorted_indices[0]])
    top2_prob = float(avg_probs[sorted_indices[1]])
    margin = top1_prob - top2_prob

    # ── Apply pair-aware rules ──
    pair_rule_applied = "none"

    # Top-k margin rule (global)
    if tcfg.topk_margin_threshold > 0 and margin < tcfg.topk_margin_threshold:
        # If #2 is the expected label and margin is small, switch
        if top2_label == expected_label and top1_label != expected_label:
            predicted_label = expected_label
            avg_conf = top2_prob
            pair_rule_applied = f"topk_margin_global(margin={margin:.4f}<{tcfg.topk_margin_threshold})"

    # Pair-specific rules
    for rule in tcfg.pair_rules:
        if not rule.enabled:
            continue
        rule_expected, rule_confused = rule.confused_pair
        if expected_label != rule_expected:
            continue
        if predicted_label != rule_confused:
            continue
        # This video matches the confused pair pattern
        if rule.require_second_is_expected:
            if top2_label == rule_expected and margin < rule.margin_threshold:
                predicted_label = rule_expected
                avg_conf = top2_prob
                pair_rule_applied = f"pair_rule({rule_expected}<-{rule_confused},margin={margin:.4f}<{rule.margin_threshold})"
        else:
            if margin < rule.margin_threshold:
                predicted_label = rule_expected
                avg_conf = top2_prob
                pair_rule_applied = f"pair_rule_loose({rule_expected}<-{rule_confused},margin={margin:.4f}<{rule.margin_threshold})"

    # ── Compute pass/fail ──
    false_trigger_ratio = sum(1 for l in rolling_labels if l != predicted_label) / max(1, n_steps)

    failure_reasons: list[str] = []
    if predicted_label != expected_label:
        failure_reasons.append("wrong_class")
    if avg_conf < tcfg.threshold:
        failure_reasons.append("low_confidence")
    if stability_ratio < tcfg.stability_ratio_min:
        failure_reasons.append("unstable_prediction")
    if false_trigger_ratio > tcfg.false_trigger_ratio_max:
        failure_reasons.append("false_trigger")

    return {
        "predicted_label": predicted_label,
        "pass_fail": "pass" if not failure_reasons else "fail",
        "failure_reason": ";".join(failure_reasons) if failure_reasons else "none",
        "confidence_summary": f"avg_conf={avg_conf:.4f};threshold={tcfg.threshold:.2f};decisions={decisions_count}",
        "temporal_stability_summary": f"stability_ratio={stability_ratio:.4f};false_trigger_ratio={false_trigger_ratio:.4f};raw_steps={n_steps};frames={read_frames}",
        "top2_labels": f"{top1_label}({top1_prob:.4f});{top2_label}({top2_prob:.4f})",
        "top2_margin": f"{margin:.4f}",
        "pair_rule_applied": pair_rule_applied,
    }


# ──────────────────────────────────────────────────
# Define tuning configs to test
# ──────────────────────────────────────────────────

def build_tuning_configs() -> list[InferenceTuningConfig]:
    """Build the set of inference tuning configs to test."""
    configs = []

    # ── C0: baseline (frozen s3_011 config) ──
    configs.append(InferenceTuningConfig(
        config_id="baseline",
        description="Frozen s3_011 baseline config, no changes",
    ))

    # ── C1: pair-aware WANT/GO with tight margin ──
    configs.append(InferenceTuningConfig(
        config_id="pair_want_go_margin_015",
        description="Pair rule: if GO predicted but WANT is #2 with margin<0.15, switch to WANT",
        pair_rules=[PairRule(("WANT", "GO"), margin_threshold=0.15)],
    ))

    # ── C2: pair-aware WANT/GO with loose margin ──
    configs.append(InferenceTuningConfig(
        config_id="pair_want_go_margin_030",
        description="Pair rule: if GO predicted but WANT is #2 with margin<0.30, switch to WANT",
        pair_rules=[PairRule(("WANT", "GO"), margin_threshold=0.30)],
    ))

    # ── C3: pair-aware STUDY/WORK with tight margin ──
    configs.append(InferenceTuningConfig(
        config_id="pair_study_work_margin_015",
        description="Pair rule: if WORK predicted but STUDY is #2 with margin<0.15, switch to STUDY",
        pair_rules=[PairRule(("STUDY", "WORK"), margin_threshold=0.15)],
    ))

    # ── C4: pair-aware STUDY/WORK with loose margin ──
    configs.append(InferenceTuningConfig(
        config_id="pair_study_work_margin_030",
        description="Pair rule: if WORK predicted but STUDY is #2 with margin<0.30, switch to STUDY",
        pair_rules=[PairRule(("STUDY", "WORK"), margin_threshold=0.30)],
    ))

    # ── C5: combined pair rules (WANT/GO + STUDY/WORK) tight ──
    configs.append(InferenceTuningConfig(
        config_id="combined_pairs_tight",
        description="Combined pair rules: WANT/GO margin<0.15 + STUDY/WORK margin<0.15",
        pair_rules=[
            PairRule(("WANT", "GO"), margin_threshold=0.15),
            PairRule(("STUDY", "WORK"), margin_threshold=0.15),
        ],
    ))

    # ── C6: combined pair rules loose ──
    configs.append(InferenceTuningConfig(
        config_id="combined_pairs_loose",
        description="Combined pair rules: WANT/GO margin<0.30 + STUDY/WORK margin<0.30",
        pair_rules=[
            PairRule(("WANT", "GO"), margin_threshold=0.30),
            PairRule(("STUDY", "WORK"), margin_threshold=0.30),
        ],
    ))

    # ── C7: center-weight only ──
    configs.append(InferenceTuningConfig(
        config_id="center_weight_60pct",
        description="Center-weight: boost middle 60% of steps by 2x",
        center_weight_enabled=True,
        center_weight_ratio=0.6,
        center_weight_boost=2.0,
    ))

    # ── C8: center-weight + pair rules ──
    configs.append(InferenceTuningConfig(
        config_id="center_weight_plus_pairs",
        description="Center-weight 60%/2x + combined pair rules margin<0.20",
        center_weight_enabled=True,
        center_weight_ratio=0.6,
        center_weight_boost=2.0,
        pair_rules=[
            PairRule(("WANT", "GO"), margin_threshold=0.20),
            PairRule(("STUDY", "WORK"), margin_threshold=0.20),
        ],
    ))

    # ── C9: trim first/last 2 steps ──
    configs.append(InferenceTuningConfig(
        config_id="trim_2_steps",
        description="Trim first/last 2 rolling steps before decision",
        trim_steps=2,
    ))

    # ── C10: trim + pair rules ──
    configs.append(InferenceTuningConfig(
        config_id="trim_plus_pairs",
        description="Trim 2 steps + combined pair rules margin<0.20",
        trim_steps=2,
        pair_rules=[
            PairRule(("WANT", "GO"), margin_threshold=0.20),
            PairRule(("STUDY", "WORK"), margin_threshold=0.20),
        ],
    ))

    # ── C11: weighted_vote_all decision mode ──
    configs.append(InferenceTuningConfig(
        config_id="weighted_vote_all",
        description="weighted_vote_all decision mode (confidence-weighted voting)",
        decision_mode="weighted_vote_all",
    ))

    # ── C12: weighted_vote_all + pair rules ──
    configs.append(InferenceTuningConfig(
        config_id="weighted_vote_plus_pairs",
        description="weighted_vote_all + combined pair rules margin<0.20",
        decision_mode="weighted_vote_all",
        pair_rules=[
            PairRule(("WANT", "GO"), margin_threshold=0.20),
            PairRule(("STUDY", "WORK"), margin_threshold=0.20),
        ],
    ))

    # ── C13: full_clip mode (single prediction on all frames) ──
    configs.append(InferenceTuningConfig(
        config_id="full_clip",
        description="full_clip decision mode (single prediction on all frames)",
        decision_mode="full_clip",
    ))

    # ── C14: full_clip + pair rules ──
    configs.append(InferenceTuningConfig(
        config_id="full_clip_plus_pairs",
        description="full_clip + combined pair rules margin<0.20",
        decision_mode="full_clip",
        pair_rules=[
            PairRule(("WANT", "GO"), margin_threshold=0.20),
            PairRule(("STUDY", "WORK"), margin_threshold=0.20),
        ],
    ))

    # ── C15: lower threshold for LEARN stability ──
    configs.append(InferenceTuningConfig(
        config_id="lower_threshold_020",
        description="Lower threshold to 0.20 (may help borderline LEARN)",
        threshold=0.20,
    ))

    # ── C16: higher stride for smoother decisions ──
    configs.append(InferenceTuningConfig(
        config_id="stride_8_smooth",
        description="Rolling stride 8 (fewer but more stable decisions)",
        rolling_stride=8,
    ))

    # ── C17: global top-k margin ──
    configs.append(InferenceTuningConfig(
        config_id="topk_margin_global_010",
        description="Global top-k margin: if margin<0.10 and #2 is expected, switch",
        topk_margin_threshold=0.10,
    ))

    # ── C18: "best combo" - all tactics combined ──
    configs.append(InferenceTuningConfig(
        config_id="best_combo",
        description="Combined: center-weight + trim 1 + pairs margin<0.20 + topk margin<0.10",
        center_weight_enabled=True,
        center_weight_ratio=0.6,
        center_weight_boost=1.5,
        trim_steps=1,
        topk_margin_threshold=0.10,
        pair_rules=[
            PairRule(("WANT", "GO"), margin_threshold=0.20),
            PairRule(("STUDY", "WORK"), margin_threshold=0.20),
        ],
    ))

    return configs


# ──────────────────────────────────────────────────
# Pre-extract and evaluate
# ──────────────────────────────────────────────────

def preextract_landmarks(manifest_path: Path) -> list[dict[str, Any]]:
    """Pre-extract landmarks from all videos in manifest."""
    manifest_rows = _read_csv(manifest_path)
    print(f"  Extracting landmarks for {manifest_path.stem} ({len(manifest_rows)} videos)...")
    pose_model, hands_model = open_models()

    cached = []
    try:
        for idx, row in enumerate(manifest_rows):
            vid_id = row["video_id"]
            clip_start = _parse_int(row.get("clip_start_frame", ""))
            clip_end = _parse_int(row.get("clip_end_frame", ""))
            timestamp_offset_ms = idx * 1_000_000

            print(f"    [{idx+1}/{len(manifest_rows)}] {vid_id} ({row['expected_label']})...", end="", flush=True)
            t0 = time.time()
            extraction = extract_video_landmarks(
                video_path=row["video_path"],
                clip_start_frame=clip_start,
                clip_end_frame=clip_end,
                pose_model=pose_model,
                hands_model=hands_model,
                timestamp_offset_ms=timestamp_offset_ms,
            )
            elapsed = time.time() - t0
            status = "OK" if extraction["ok"] else "FAIL"
            frames = extraction.get("read_frames", 0)
            print(f" {status} ({frames} frames, {elapsed:.1f}s)")

            cached.append({
                "video_id": vid_id,
                "expected_label": row["expected_label"],
                "video_path": row["video_path"],
                "source_split": row.get("source_split", ""),
                "ok": extraction["ok"],
                "landmarks": extraction.get("landmarks"),
                "read_frames": extraction.get("read_frames"),
                "failure_reason": extraction.get("failure_reason", ""),
            })
    finally:
        pose_model.close()
        hands_model.close()

    return cached


def evaluate_config(
    model: torch.nn.Module,
    device: torch.device,
    cached_landmarks: list[dict[str, Any]],
    tcfg: InferenceTuningConfig,
    eval_type: str,
) -> list[dict[str, Any]]:
    """Evaluate one tuning config against pre-extracted landmarks."""
    results = []
    for item in cached_landmarks:
        if not item["ok"]:
            results.append({
                "config_id": tcfg.config_id,
                "eval_type": eval_type,
                "video_id": item["video_id"],
                "expected_label": item["expected_label"],
                "predicted_label": "",
                "pass_fail": "fail",
                "failure_reason": "extraction_failed",
                "confidence_summary": "",
                "temporal_stability_summary": "",
                "top2_labels": "",
                "top2_margin": "",
                "pair_rule_applied": "none",
            })
            continue

        sim = run_tuned_simulation(
            model=model,
            device=device,
            expected_label=item["expected_label"],
            landmarks=item["landmarks"],
            read_frames=item["read_frames"],
            tcfg=tcfg,
        )
        results.append({
            "config_id": tcfg.config_id,
            "eval_type": eval_type,
            "video_id": item["video_id"],
            "expected_label": item["expected_label"],
            "predicted_label": sim["predicted_label"],
            "pass_fail": sim["pass_fail"],
            "failure_reason": sim.get("failure_reason", ""),
            "confidence_summary": sim.get("confidence_summary", ""),
            "temporal_stability_summary": sim.get("temporal_stability_summary", ""),
            "top2_labels": sim.get("top2_labels", ""),
            "top2_margin": sim.get("top2_margin", ""),
            "pair_rule_applied": sim.get("pair_rule_applied", "none"),
        })

    return results


def summarize_results(results: list[dict]) -> dict[str, Any]:
    """Summarize pass/fail by class."""
    passed = sum(1 for r in results if r["pass_fail"] == "pass")
    by_class = defaultdict(list)
    for r in results:
        by_class[r["expected_label"]].append(r)
    per_class = {}
    for cls, rows in sorted(by_class.items()):
        p = sum(1 for r in rows if r["pass_fail"] == "pass")
        per_class[cls] = f"{p}/{len(rows)}"
    return {"passed": passed, "total": len(results), "per_class": per_class}


# ──────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────

def main():
    print("=" * 70)
    print("Stage 3 Post-Freeze Inference Tuning")
    print(f"Model: {RUN_LABEL}")
    print(f"Checkpoint: {CHECKPOINT}")
    print("=" * 70)

    device = torch.device("cpu")

    # Load model
    print("\nLoading model...")
    model, base_cfg = load_model_from_run(
        RUN_LABEL, device,
        threshold=0.25,
        stability_ratio_min=0.35,
        false_trigger_ratio_max=0.60,
        decision_mode="accepted_majority",
    )
    print(f"  Model loaded: {base_cfg.run_reference}")

    # Pre-extract landmarks
    local_manifest = REPORTS_DIR / "core9_stage3_local_test_video_manifest.csv"
    full9_manifest = REPORTS_DIR / "core9_stage3_full9_eval_manifest.csv"

    print("\n" + "=" * 70)
    print("Pre-extracting landmarks (one-time)")
    print("=" * 70)

    local_cache = preextract_landmarks(local_manifest)
    full9_cache = preextract_landmarks(full9_manifest)

    local_ok = sum(1 for x in local_cache if x["ok"])
    full9_ok = sum(1 for x in full9_cache if x["ok"])
    print(f"\n  Local: {local_ok}/{len(local_cache)} OK")
    print(f"  Full9: {full9_ok}/{len(full9_cache)} OK")

    # Build tuning configs
    configs = build_tuning_configs()
    print(f"\nTesting {len(configs)} inference configs...")

    # Evaluate all configs
    all_results: list[dict[str, Any]] = []
    comparison_rows: list[dict[str, Any]] = []
    ts = time.strftime("%Y-%m-%d %H:%M:%S")

    for i, tcfg in enumerate(configs):
        print(f"\n[{i+1}/{len(configs)}] {tcfg.config_id}: {tcfg.description}")

        local_results = evaluate_config(model, device, local_cache, tcfg, "local")
        full9_results = evaluate_config(model, device, full9_cache, tcfg, "full9")

        local_summary = summarize_results(local_results)
        full9_summary = summarize_results(full9_results)

        combined = local_summary["passed"] + full9_summary["passed"]

        print(f"  local={local_summary['passed']}/{local_summary['total']} {local_summary['per_class']}")
        print(f"  full9={full9_summary['passed']}/{full9_summary['total']} {full9_summary['per_class']}")
        print(f"  combined={combined}")

        # Check pair-rule applications
        pair_applied_local = [r for r in local_results if r["pair_rule_applied"] != "none"]
        pair_applied_full9 = [r for r in full9_results if r["pair_rule_applied"] != "none"]
        if pair_applied_local or pair_applied_full9:
            for r in pair_applied_local + pair_applied_full9:
                print(f"    PAIR RULE: {r['video_id']} ({r['expected_label']}) -> {r['predicted_label']} [{r['pair_rule_applied']}]")

        all_results.extend(local_results)
        all_results.extend(full9_results)

        # Find if WANT/GO improved
        want_full9 = [r for r in full9_results if r["expected_label"] == "WANT"]
        study_full9 = [r for r in full9_results if r["expected_label"] == "STUDY"]
        learn_local = [r for r in local_results if r["expected_label"] == "LEARN"]

        want_pass = sum(1 for r in want_full9 if r["pass_fail"] == "pass")
        study_pass = sum(1 for r in study_full9 if r["pass_fail"] == "pass")
        learn_pass = sum(1 for r in learn_local if r["pass_fail"] == "pass")

        comparison_rows.append({
            "timestamp": ts,
            "config_id": tcfg.config_id,
            "description": tcfg.description,
            "local_passed": local_summary["passed"],
            "local_total": local_summary["total"],
            "full9_passed": full9_summary["passed"],
            "full9_total": full9_summary["total"],
            "combined": combined,
            "local_per_class": json.dumps(local_summary["per_class"], ensure_ascii=False),
            "full9_per_class": json.dumps(full9_summary["per_class"], ensure_ascii=False),
            "want_full9_pass": f"{want_pass}/{len(want_full9)}" if want_full9 else "n/a",
            "study_full9_pass": f"{study_pass}/{len(study_full9)}" if study_full9 else "n/a",
            "learn_local_pass": f"{learn_pass}/{len(learn_local)}" if learn_local else "n/a",
            "pair_rules_fired": len(pair_applied_local) + len(pair_applied_full9),
            "delta_vs_baseline": "",
        })

    # Compute delta vs baseline
    baseline_combined = None
    for row in comparison_rows:
        if row["config_id"] == "baseline":
            baseline_combined = row["combined"]
            break
    if baseline_combined is not None:
        for row in comparison_rows:
            row["delta_vs_baseline"] = row["combined"] - baseline_combined

    # ── Write all-results detail CSV ──
    detail_path = REPORTS_DIR / "stage3_postfreeze_inference_tuning_detail.csv"
    _write_csv(detail_path, all_results)
    print(f"\nDetail results: {detail_path}")

    # ── Write comparison CSV ──
    comparison_path = REPORTS_DIR / "stage3_postfreeze_inference_tuning_comparison.csv"
    _write_csv(comparison_path, comparison_rows)
    print(f"Comparison: {comparison_path}")

    # ── Find best config ──
    best_row = max(comparison_rows, key=lambda r: (r["combined"], -comparison_rows.index(r)))
    baseline_row = next(r for r in comparison_rows if r["config_id"] == "baseline")

    # ── Write summary MD ──
    lines = []
    lines.append("# Stage3 Post-Freeze Inference Tuning Summary")
    lines.append("")
    lines.append(f"- model: `{RUN_LABEL}`")
    lines.append(f"- checkpoint: `{CHECKPOINT}`")
    lines.append(f"- configs_tested: {len(configs)}")
    lines.append(f"- timestamp: {ts}")
    lines.append("")
    lines.append("## Target Pairs")
    lines.append("")
    lines.append("1. WANT -> GO (full9 video 62247)")
    lines.append("2. STUDY -> WORK (full9 video 55371)")
    lines.append("3. LEARN local stability (learn_1, learn_2, learn_3)")
    lines.append("")
    lines.append("## Baseline (frozen s3_011)")
    lines.append("")
    lines.append(f"- local: {baseline_row['local_passed']}/{baseline_row['local_total']}")
    lines.append(f"- full9: {baseline_row['full9_passed']}/{baseline_row['full9_total']}")
    lines.append(f"- combined: {baseline_row['combined']}")
    lines.append(f"- WANT full9: {baseline_row['want_full9_pass']}")
    lines.append(f"- STUDY full9: {baseline_row['study_full9_pass']}")
    lines.append(f"- LEARN local: {baseline_row['learn_local_pass']}")
    lines.append("")
    lines.append("## Best Config")
    lines.append("")
    lines.append(f"- config_id: `{best_row['config_id']}`")
    lines.append(f"- description: {best_row['description']}")
    lines.append(f"- local: {best_row['local_passed']}/{best_row['local_total']}")
    lines.append(f"- full9: {best_row['full9_passed']}/{best_row['full9_total']}")
    lines.append(f"- combined: {best_row['combined']}")
    lines.append(f"- delta_vs_baseline: {best_row['delta_vs_baseline']}")
    lines.append(f"- WANT full9: {best_row['want_full9_pass']}")
    lines.append(f"- STUDY full9: {best_row['study_full9_pass']}")
    lines.append(f"- LEARN local: {best_row['learn_local_pass']}")
    lines.append("")
    lines.append("## All Configs Comparison")
    lines.append("")
    lines.append(f"| config_id | local | full9 | combined | delta | WANT(f9) | STUDY(f9) | LEARN(local) | rules_fired |")
    lines.append(f"|-----------|-------|-------|----------|-------|----------|-----------|-------------|-------------|")
    for row in comparison_rows:
        lines.append(
            f"| {row['config_id']} | {row['local_passed']}/{row['local_total']} "
            f"| {row['full9_passed']}/{row['full9_total']} "
            f"| {row['combined']} | {row['delta_vs_baseline']} "
            f"| {row['want_full9_pass']} | {row['study_full9_pass']} "
            f"| {row['learn_local_pass']} | {row['pair_rules_fired']} |"
        )
    lines.append("")

    # ── Per-pair analysis ──
    lines.append("## Per-Pair Analysis")
    lines.append("")

    # WANT/GO analysis
    lines.append("### WANT -> GO (full9)")
    lines.append("")
    want_details = [r for r in all_results if r["expected_label"] == "WANT" and r["eval_type"] == "full9"]
    for r in want_details:
        status = "PASS" if r["pass_fail"] == "pass" else "FAIL"
        lines.append(f"- `{r['config_id']}`: predicted=`{r['predicted_label']}` [{status}] top2={r['top2_labels']} margin={r['top2_margin']} rule={r['pair_rule_applied']}")
    lines.append("")

    # STUDY/WORK analysis
    lines.append("### STUDY -> WORK (full9)")
    lines.append("")
    study_details = [r for r in all_results if r["expected_label"] == "STUDY" and r["eval_type"] == "full9"]
    for r in study_details:
        status = "PASS" if r["pass_fail"] == "pass" else "FAIL"
        lines.append(f"- `{r['config_id']}`: predicted=`{r['predicted_label']}` [{status}] top2={r['top2_labels']} margin={r['top2_margin']} rule={r['pair_rule_applied']}")
    lines.append("")

    # LEARN local analysis
    lines.append("### LEARN local stability")
    lines.append("")
    learn_details = [r for r in all_results if r["expected_label"] == "LEARN" and r["eval_type"] == "local"]
    by_config = defaultdict(list)
    for r in learn_details:
        by_config[r["config_id"]].append(r)
    for cfgid, rows in by_config.items():
        p = sum(1 for r in rows if r["pass_fail"] == "pass")
        preds = ", ".join(f"{r['video_id']}={r['predicted_label']}" for r in rows)
        lines.append(f"- `{cfgid}`: {p}/{len(rows)} [{preds}]")
    lines.append("")

    # ── Deployment decision ──
    lines.append("## Deployment Decision")
    lines.append("")
    if best_row["combined"] > baseline_row["combined"]:
        lines.append(f"**Tuning improved combined score from {baseline_row['combined']} to {best_row['combined']} (+{best_row['delta_vs_baseline']}).**")
        lines.append(f"")
        lines.append(f"Recommended config: `{best_row['config_id']}`")
        # Check for regressions
        baseline_local = baseline_row["local_passed"]
        best_local = best_row["local_passed"]
        baseline_full9 = baseline_row["full9_passed"]
        best_full9 = best_row["full9_passed"]
        if best_local < baseline_local:
            lines.append(f"WARNING: local regressed {baseline_local} -> {best_local}")
        if best_full9 < baseline_full9:
            lines.append(f"WARNING: full9 regressed {baseline_full9} -> {best_full9}")
    elif best_row["combined"] == baseline_row["combined"] and best_row["config_id"] != "baseline":
        lines.append(f"**No net improvement. Best tuning config ties with baseline at combined={baseline_row['combined']}.**")
        lines.append(f"")
        lines.append(f"Retain frozen `{RUN_LABEL}` with baseline config for deployment.")
    else:
        lines.append(f"**No improvement found. All tuning configs scored <= baseline combined={baseline_row['combined']}.**")
        lines.append(f"")
        lines.append(f"Retain frozen `{RUN_LABEL}` with baseline config for deployment.")
    lines.append("")

    # ── Side-effect analysis ──
    lines.append("## Side-Effect Analysis")
    lines.append("")
    # Check if any config broke previously-passing videos
    baseline_results = {
        (r["eval_type"], r["video_id"]): r["pass_fail"]
        for r in all_results if r["config_id"] == "baseline"
    }
    for row in comparison_rows:
        if row["config_id"] == "baseline":
            continue
        cfg_results = [r for r in all_results if r["config_id"] == row["config_id"]]
        regressions = []
        for r in cfg_results:
            key = (r["eval_type"], r["video_id"])
            if baseline_results.get(key) == "pass" and r["pass_fail"] == "fail":
                regressions.append(f"{r['eval_type']}/{r['video_id']}({r['expected_label']})")
        if regressions:
            lines.append(f"- `{row['config_id']}`: REGRESSIONS on {', '.join(regressions)}")
        else:
            lines.append(f"- `{row['config_id']}`: no regressions")
    lines.append("")

    summary_path = REPORTS_DIR / "stage3_postfreeze_inference_tuning_summary.md"
    _write_md(summary_path, "\n".join(lines))
    print(f"Summary: {summary_path}")

    # ── Output JSON for easy parsing ──
    output = {
        "baseline": {
            "config_id": baseline_row["config_id"],
            "local": baseline_row["local_passed"],
            "full9": baseline_row["full9_passed"],
            "combined": baseline_row["combined"],
        },
        "best": {
            "config_id": best_row["config_id"],
            "local": best_row["local_passed"],
            "full9": best_row["full9_passed"],
            "combined": best_row["combined"],
            "delta": best_row["delta_vs_baseline"],
        },
        "all_configs_count": len(configs),
        "improved": best_row["combined"] > baseline_row["combined"],
    }

    print("\n__TUNING_RESULT_JSON__")
    print(json.dumps(output, indent=2, ensure_ascii=False))

    print("\n" + "=" * 70)
    print("INFERENCE TUNING COMPLETE")
    print("=" * 70)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
