from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import torch

from landmarks.core19_extractor import open_models
from inference.core9_video_inference import extract_video_landmarks, load_model_from_run, run_live_simulation_from_landmarks
from project_paths import resolve_legacy_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a deployable Stage 3 stack config against a manifest")
    parser.add_argument("--stack-config", required=True)
    parser.add_argument("--manifest-path", default="")
    parser.add_argument("--results-path", default="")
    parser.add_argument("--summary-path", default="")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    return parser.parse_args()


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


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


def _resolve_device(device_name: str) -> torch.device:
    if device_name == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if device_name == "auto" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _parse_int(value: str) -> int | None:
    text = str(value).strip()
    if not text:
        return None
    return int(text)


def main() -> int:
    args = parse_args()
    stack_cfg_path = resolve_legacy_path(args.stack_config)
    stack_cfg = json.loads(stack_cfg_path.read_text(encoding="utf-8"))
    manifest_path = resolve_legacy_path(args.manifest_path or stack_cfg.get("default_manifest_path", ""))
    if not manifest_path.exists():
        raise FileNotFoundError(f"manifest not found: {manifest_path}")

    stack_id = stack_cfg["stack_id"]
    manifest_stem = manifest_path.stem
    results_path = resolve_legacy_path(args.results_path) if args.results_path else ROOT / "reports" / f"{stack_id}_{manifest_stem}_results.csv"
    summary_path = resolve_legacy_path(args.summary_path) if args.summary_path else ROOT / "reports" / f"{stack_id}_{manifest_stem}_summary.md"

    threshold = float(stack_cfg.get("threshold", 0.25))
    stability_ratio_min = float(stack_cfg.get("stability_ratio_min", 0.35))
    false_trigger_ratio_max = float(stack_cfg.get("false_trigger_ratio_max", 0.60))
    decision_mode = str(stack_cfg.get("decision_mode", "accepted_majority"))

    device = _resolve_device(args.device)
    stack_type = stack_cfg["stack_type"]

    if stack_type == "single":
        primary_run = stack_cfg["run_reference"]
    else:
        primary_run = stack_cfg["primary_run_reference"]
        secondary_run = stack_cfg["secondary_run_reference"]
        switch_from_label = stack_cfg["switch_from_label"]
        switch_to_label = stack_cfg["switch_to_label"]

    primary_model, primary_cfg = load_model_from_run(
        primary_run,
        device,
        threshold=threshold,
        stability_ratio_min=stability_ratio_min,
        false_trigger_ratio_max=false_trigger_ratio_max,
        decision_mode=decision_mode,
    )

    secondary_model = None
    secondary_cfg = None
    if stack_type == "ensemble":
        secondary_model, secondary_cfg = load_model_from_run(
            secondary_run,
            device,
            threshold=threshold,
            stability_ratio_min=stability_ratio_min,
            false_trigger_ratio_max=false_trigger_ratio_max,
            decision_mode=decision_mode,
        )

    manifest_rows = _read_csv(manifest_path)
    results: list[dict[str, Any]] = []
    by_label: dict[str, list[dict[str, Any]]] = defaultdict(list)

    pose_model, hands_model = open_models()
    try:
        for video_idx, row in enumerate(manifest_rows):
            clip_start = _parse_int(row.get("clip_start_frame", ""))
            clip_end = _parse_int(row.get("clip_end_frame", ""))
            timestamp_offset_ms = video_idx * 1_000_000
            extraction = extract_video_landmarks(
                video_path=row["video_path"],
                clip_start_frame=clip_start,
                clip_end_frame=clip_end,
                pose_model=pose_model,
                hands_model=hands_model,
                timestamp_offset_ms=timestamp_offset_ms,
            )

            if extraction["ok"]:
                primary_eval = run_live_simulation_from_landmarks(
                    model=primary_model,
                    device=device,
                    expected_label=row["expected_label"],
                    cfg=primary_cfg,
                    landmarks=extraction["landmarks"],
                    read_frames=extraction["read_frames"],
                )
            else:
                primary_eval = {
                    "predicted_label": "",
                    "pass_fail": "fail",
                    "failure_reason": extraction["failure_reason"],
                    "confidence_summary": "none",
                    "temporal_stability_summary": "none",
                }

            chosen_eval = primary_eval
            stack_action = "primary_only"
            checkpoint_used = primary_cfg.checkpoint_path
            secondary_predicted = ""

            if stack_type == "ensemble" and extraction["ok"] and primary_eval["predicted_label"] == switch_from_label and secondary_model is not None and secondary_cfg is not None:
                secondary_eval = run_live_simulation_from_landmarks(
                    model=secondary_model,
                    device=device,
                    expected_label=row["expected_label"],
                    cfg=secondary_cfg,
                    landmarks=extraction["landmarks"],
                    read_frames=extraction["read_frames"],
                )
                secondary_predicted = secondary_eval["predicted_label"]
                if secondary_predicted == switch_to_label:
                    chosen_eval = secondary_eval
                    stack_action = f"switch_{switch_from_label}_to_{switch_to_label}"
                    checkpoint_used = secondary_cfg.checkpoint_path
                else:
                    stack_action = f"kept_primary_after_secondary_{secondary_predicted or 'none'}"

            result_row = {
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "stack_id": stack_id,
                "stack_type": stack_type,
                "manifest_path": str(manifest_path),
                "video_id": row["video_id"],
                "video_path": row["video_path"],
                "source_split": row.get("source_split", ""),
                "expected_label": row["expected_label"],
                "primary_predicted_label": primary_eval["predicted_label"],
                "secondary_predicted_label": secondary_predicted,
                "predicted_label": chosen_eval["predicted_label"],
                "pass_fail": chosen_eval["pass_fail"],
                "failure_reason": chosen_eval["failure_reason"],
                "stack_action": stack_action,
                "checkpoint_used": checkpoint_used,
                "confidence_summary": chosen_eval["confidence_summary"],
                "temporal_stability_summary": chosen_eval["temporal_stability_summary"],
            }
            results.append(result_row)
            by_label[row["expected_label"]].append(result_row)
    finally:
        pose_model.close()
        hands_model.close()

    _write_csv(results_path, results)

    passed = [row for row in results if row["pass_fail"] == "pass"]
    failed = [row for row in results if row["pass_fail"] == "fail"]
    lines = [
        f"# {stack_id} Evaluation Summary",
        "",
        f"- timestamp: `{time.strftime('%Y-%m-%d %H:%M:%S')}`",
        f"- stack_config: `{stack_cfg_path}`",
        f"- manifest_path: `{manifest_path}`",
        f"- stack_type: `{stack_type}`",
        f"- threshold: `{threshold:.2f}`",
        f"- stability_ratio_min: `{stability_ratio_min:.2f}`",
        f"- false_trigger_ratio_max: `{false_trigger_ratio_max:.2f}`",
        f"- total_videos: `{len(results)}`",
        f"- passed: `{len(passed)}`",
        f"- failed: `{len(failed)}`",
        f"- pass_rate: `{(len(passed) / len(results)) if results else 0.0:.4f}`",
        "",
        "## Per Label",
        "",
    ]
    for label in sorted(by_label.keys()):
        entries = by_label[label]
        pass_count = sum(1 for row in entries if row["pass_fail"] == "pass")
        lines.append(f"- `{label}`: `{pass_count}/{len(entries)}`")

    lines += ["", "## Failed Videos", ""]
    if failed:
        for row in failed:
            lines.append(
                f"- `{row['video_id']}` expected=`{row['expected_label']}` predicted=`{row['predicted_label']}` action=`{row['stack_action']}` reason=`{row['failure_reason']}`"
            )
    else:
        lines.append("- none")

    _write_md(summary_path, lines)
    print(results_path)
    print(summary_path)
    print(json.dumps({"passed": len(passed), "failed": len(failed), "total": len(results)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())