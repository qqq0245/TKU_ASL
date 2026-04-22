"""
Batch evaluation: pre-extract landmarks once, evaluate multiple checkpoints quickly.
Avoids re-running expensive MediaPipe for each model.
"""
from __future__ import annotations

import csv
import json
import sys
import time
from collections import defaultdict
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
from inference.core9_video_inference import (
    extract_video_landmarks,
    load_model_from_run,
    run_live_simulation_from_landmarks,
)

REPORTS_DIR = ROOT / "reports"
ARTIFACTS_DIR = ROOT / "artifacts" / "core9_stage3"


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


def _parse_int(value: str) -> int | None:
    text = str(value).strip()
    if not text:
        return None
    return int(text)


def preextract_landmarks(manifest_path: Path) -> list[dict[str, Any]]:
    """Extract landmarks from all videos in manifest. Returns list of dicts with landmarks in memory."""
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


def load_stack_config(run_label: str) -> dict[str, Any]:
    """Load stack_config.json for a run, with defaults."""
    cfg_path = ARTIFACTS_DIR / run_label / "stack_config.json"
    defaults = {
        "threshold": 0.25,
        "stability_ratio_min": 0.35,
        "false_trigger_ratio_max": 0.60,
        "decision_mode": "accepted_majority",
    }
    if cfg_path.exists():
        with cfg_path.open("r", encoding="utf-8") as f:
            cfg = json.load(f)
        for k, v in defaults.items():
            if k not in cfg:
                cfg[k] = v
        return cfg
    return defaults


def evaluate_model(
    run_label: str,
    cached_landmarks: list[dict[str, Any]],
    device: torch.device,
) -> list[dict[str, Any]]:
    """Evaluate one model against pre-extracted landmarks."""
    scfg = load_stack_config(run_label)
    model, cfg = load_model_from_run(
        run_label, device,
        threshold=scfg["threshold"],
        stability_ratio_min=scfg["stability_ratio_min"],
        false_trigger_ratio_max=scfg["false_trigger_ratio_max"],
        decision_mode=scfg["decision_mode"],
    )

    results = []
    for item in cached_landmarks:
        vid_id = item["video_id"]
        if not item["ok"]:
            results.append({
                "video_id": vid_id,
                "expected_label": item["expected_label"],
                "predicted_label": "",
                "pass_fail": "fail",
                "failure_reason": item.get("failure_reason", "extraction_failed"),
                "confidence_summary": "",
                "temporal_stability_summary": "",
            })
            continue

        sim = run_live_simulation_from_landmarks(
            model=model,
            device=device,
            expected_label=item["expected_label"],
            cfg=cfg,
            landmarks=item["landmarks"],
            read_frames=item["read_frames"],
        )
        results.append({
            "video_id": vid_id,
            "expected_label": item["expected_label"],
            "predicted_label": sim["predicted_label"],
            "pass_fail": sim["pass_fail"],
            "failure_reason": sim.get("failure_reason", ""),
            "confidence_summary": sim.get("confidence_summary", ""),
            "temporal_stability_summary": sim.get("temporal_stability_summary", ""),
        })

    return results


def summarize(results: list[dict]) -> dict[str, Any]:
    passed = sum(1 for r in results if r["pass_fail"] == "pass")
    by_class = defaultdict(list)
    for r in results:
        by_class[r["expected_label"]].append(r["pass_fail"])
    per_class = {cls: f"{sum(1 for v in vals if v == 'pass')}/{len(vals)}" for cls, vals in sorted(by_class.items())}
    return {"passed": passed, "total": len(results), "per_class": per_class}


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Batch eval: pre-extract landmarks once, evaluate multiple models")
    parser.add_argument("--run-ids", required=True, help="Comma-separated run labels")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--skip-local", action="store_true", help="Skip local test videos")
    parser.add_argument("--skip-full9", action="store_true", help="Skip full9 eval videos")
    args = parser.parse_args()

    run_ids = [r.strip() for r in args.run_ids.split(",")]
    device = torch.device(args.device)
    ts = time.strftime("%Y-%m-%d %H:%M:%S")

    local_manifest = REPORTS_DIR / "core9_stage3_local_test_video_manifest.csv"
    full9_manifest = REPORTS_DIR / "core9_stage3_full9_eval_manifest.csv"

    # ── Pre-extract landmarks (expensive, done once) ──
    local_cache = None
    full9_cache = None

    print("=" * 60)
    print("Pre-extracting landmarks (one-time)")
    print("=" * 60)

    if not args.skip_local:
        local_cache = preextract_landmarks(local_manifest)
        ok_count = sum(1 for x in local_cache if x["ok"])
        print(f"  Local: {ok_count}/{len(local_cache)} videos extracted OK")

    if not args.skip_full9:
        full9_cache = preextract_landmarks(full9_manifest)
        ok_count = sum(1 for x in full9_cache if x["ok"])
        print(f"  Full9: {ok_count}/{len(full9_cache)} videos extracted OK")

    # ── Evaluate each model (fast) ──
    comparison_rows = []

    for run_id in run_ids:
        print(f"\n{'=' * 60}")
        print(f"Evaluating {run_id}")
        print(f"{'=' * 60}")

        local_summary = {"passed": 0, "total": 0, "per_class": {}}
        full9_summary = {"passed": 0, "total": 0, "per_class": {}}

        if local_cache is not None:
            print(f"  Local test...")
            local_results = evaluate_model(run_id, local_cache, device)
            local_summary = summarize(local_results)
            print(f"  -> {local_summary['passed']}/{local_summary['total']} pass, per_class={local_summary['per_class']}")
            _write_csv(
                REPORTS_DIR / f"{run_id}_local_test_results.csv",
                [{"timestamp": ts, "stack_id": run_id, **r} for r in local_results],
            )

        if full9_cache is not None:
            print(f"  Full9 eval...")
            full9_results = evaluate_model(run_id, full9_cache, device)
            full9_summary = summarize(full9_results)
            print(f"  -> {full9_summary['passed']}/{full9_summary['total']} pass, per_class={full9_summary['per_class']}")
            _write_csv(
                REPORTS_DIR / f"{run_id}_full9_eval_results.csv",
                [{"timestamp": ts, "stack_id": run_id, **r} for r in full9_results],
            )

        combined = local_summary["passed"] + full9_summary["passed"]
        comparison_rows.append({
            "run_id": run_id,
            "local_passed": local_summary["passed"],
            "local_total": local_summary["total"],
            "full9_passed": full9_summary["passed"],
            "full9_total": full9_summary["total"],
            "combined": combined,
            "local_per_class": json.dumps(local_summary["per_class"], ensure_ascii=False),
            "full9_per_class": json.dumps(full9_summary["per_class"], ensure_ascii=False),
        })

    # ── Write comparison CSV ──
    _write_csv(REPORTS_DIR / "stage3_batch_eval_results.csv", comparison_rows)

    print(f"\n{'=' * 60}")
    print("BATCH EVAL COMPLETE")
    print(f"{'=' * 60}")
    for row in comparison_rows:
        print(f"  {row['run_id']}: local={row['local_passed']}/{row['local_total']} full9={row['full9_passed']}/{row['full9_total']} combined={row['combined']}")

    # Output JSON for easy parsing
    print("\n__BATCH_RESULT_JSON__")
    print(json.dumps(comparison_rows, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
