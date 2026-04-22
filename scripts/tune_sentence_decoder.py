from __future__ import annotations

import argparse
import csv
import json
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "configs" / "final29_demo_config.json"
ROUTE_CONFIG_PATH = ROOT / "configs" / "final29_demo_route_config.json"
SELECTION_CSV = ROOT / "reports" / "self_recorded_eval" / "final_demo_video_selection.csv"
DEFAULT_OUTPUT_DIR = ROOT / "reports" / "sentence_decoder_tuning"


FIXED_VIDEOS = {
    "STUDENT GO SCHOOL": ROOT / "dataset" / "processed" / "final29" / "demo_inputs_v2" / "sentence1_STUDENT_GO_SCHOOL_v2_pause.mp4",
    "STUDENT STUDY BOOK": ROOT / "dataset" / "processed" / "final29" / "demo_inputs_v2" / "sentence2_STUDENT_STUDY_BOOK_v2_pause.mp4",
    "MOTHER DRINK WATER": ROOT / "dataset" / "processed" / "final29" / "demo_inputs_v2" / "sentence3_MOTHER_DRINK_WATER_v2_pause.mp4",
}


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def token_accuracy(expected: list[str], predicted: list[str]) -> float:
    if not expected:
        return 0.0
    n = max(len(expected), len(predicted), 1)
    hits = 0
    for i in range(min(len(expected), len(predicted))):
        if expected[i] == predicted[i]:
            hits += 1
    return hits / n


def uncertain_segments_count(
    window_rows: list[dict[str, str]],
    *,
    confidence_threshold: float,
    margin_threshold: float,
    template_ambiguity: bool,
) -> int:
    segments = 0
    current_token = ""
    current_uncertain = False
    for row in window_rows:
        token = str(row.get("top1_smooth", "")).strip()
        if not token or token == "BLANK":
            if current_token and current_uncertain:
                segments += 1
            current_token = ""
            current_uncertain = False
            continue
        conf = float(row.get("top1_conf_smooth", 0.0) or 0.0)
        margin = float(row.get("margin_smooth", 0.0) or 0.0)
        uncertain = conf < confidence_threshold or margin < margin_threshold or template_ambiguity
        if token != current_token:
            if current_token and current_uncertain:
                segments += 1
            current_token = token
            current_uncertain = uncertain
        else:
            current_uncertain = current_uncertain or uncertain
    if current_token and current_uncertain:
        segments += 1
    return segments


def build_eval_videos(include_backups: bool) -> list[dict[str, str]]:
    route_cfg = read_json(ROUTE_CONFIG_PATH)
    sentence_routes = {
        str(item.get("sentence_group", "")).strip(): item
        for item in route_cfg.get("sentence_routes", [])
    }
    rows: list[dict[str, str]] = []
    for sentence, path in FIXED_VIDEOS.items():
        if path.is_file():
            route = sentence_routes.get(sentence, {})
            rows.append(
                {
                    "dataset_group": "fixed_demo",
                    "sentence_group": sentence,
                    "video_path": str(path),
                    "model": str(route.get("primary_model", route_cfg.get("global_policy", {}).get("primary_model", "fusion"))).lower(),
                    "fallback_model": str(route.get("fallback_model", route_cfg.get("global_policy", {}).get("fallback_model", "rgb"))).lower(),
                }
            )

    if SELECTION_CSV.is_file():
        for row in read_csv(SELECTION_CSV):
            sentence = str(row.get("sentence_group", "")).strip()
            if not sentence:
                continue
            selected = Path(str(row.get("selected_video_path", "")).strip())
            backup = Path(str(row.get("backup_video_path", "")).strip())
            model = str(row.get("selected_model", "")).strip().lower() or sentence_routes.get(sentence, {}).get("primary_model", "fusion")
            fallback_model = sentence_routes.get(sentence, {}).get("fallback_model", "rgb")
            if selected.is_file():
                rows.append(
                    {
                        "dataset_group": "formal_selected",
                        "sentence_group": sentence,
                        "video_path": str(selected),
                        "model": str(model),
                        "fallback_model": str(fallback_model),
                    }
                )
            if include_backups and backup.is_file():
                rows.append(
                    {
                        "dataset_group": "formal_backup",
                        "sentence_group": sentence,
                        "video_path": str(backup),
                        "model": str(model),
                        "fallback_model": str(fallback_model),
                    }
                )
    return rows


def run_one(
    *,
    video_path: str,
    sentence_group: str,
    model: str,
    fallback_model: str,
    tuning: dict[str, object],
    run_dir: Path,
    tag: str,
) -> dict[str, object]:
    sequence_csv = run_dir / f"{tag}_sequence.csv"
    window_csv = run_dir / f"{tag}_window.csv"
    status_json = run_dir / f"{tag}_status.json"
    log_path = run_dir / f"{tag}.log"
    cmd = [
        sys.executable,
        "scripts/infer_sentence_demo.py",
        "--input",
        video_path,
        "--models",
        model,
        "--decode-mode",
        "constrained_demo",
        "--window-size",
        str(tuning["window_size"]),
        "--stride",
        str(tuning["stride"]),
        "--smoothing-window",
        str(tuning["smoothing_window"]),
        "--confidence-threshold",
        str(tuning["confidence_threshold"]),
        "--min-token-run",
        str(tuning["min_token_run"]),
        "--blank-gap-frames",
        str(tuning["blank_gap_frames"]),
        "--suppress-low-margin-predictions",
        str(tuning["low_margin_threshold"]),
        "--topk",
        str(tuning["topk"]),
        "--window-csv",
        str(window_csv),
        "--sequence-csv",
        str(sequence_csv),
        "--status-json",
        str(status_json),
        "--repeated-token-collapse",
        "--enable-fallback",
        "--fallback-model",
        fallback_model,
        "--fallback-confidence-threshold",
        str(tuning["fallback_confidence_threshold"]),
    ]
    started = time.perf_counter()
    with log_path.open("w", encoding="utf-8") as logf:
        completed = subprocess.run(cmd, stdout=logf, stderr=logf, text=True, check=False, cwd=ROOT)
    latency = time.perf_counter() - started
    expected = sentence_group.split()
    if completed.returncode != 0:
        return {
            "ok": False,
            "error": f"returncode_{completed.returncode}",
            "latency_sec": latency,
            "pred_tokens": [],
            "raw_model_confidence": 0.0,
            "final_decision_confidence": 0.0,
            "uncertain_segments_count": 99,
            "sequence_csv": str(sequence_csv),
            "window_csv": str(window_csv),
            "log_path": str(log_path),
            "token_accuracy": 0.0,
            "exact_match": 0,
        }

    seq_rows = read_csv(sequence_csv)
    win_rows = read_csv(window_csv)
    seq_row = seq_rows[0] if seq_rows else {}
    pred_tokens = [token for token in str(seq_row.get("pred_sequence", "")).split() if token.strip()]
    raw_conf = float(seq_row.get("raw_model_confidence", seq_row.get("avg_confidence", 0.0)) or 0.0)
    final_conf = float(seq_row.get("final_decision_confidence", raw_conf) or 0.0)
    template_match = float(seq_row.get("template_match", 0.0) or 0.0)
    template_margin = float(seq_row.get("template_margin", 0.0) or 0.0)
    uncertain_count = uncertain_segments_count(
        win_rows,
        confidence_threshold=0.60,
        margin_threshold=0.08,
        template_ambiguity=(final_conf < 0.75 or template_match < 1.0 or template_margin < 0.12),
    )
    return {
        "ok": True,
        "error": "",
        "latency_sec": latency,
        "pred_tokens": pred_tokens,
        "raw_model_confidence": raw_conf,
        "final_decision_confidence": final_conf,
        "uncertain_segments_count": uncertain_count,
        "sequence_csv": str(sequence_csv),
        "window_csv": str(window_csv),
        "log_path": str(log_path),
        "token_accuracy": token_accuracy(expected, pred_tokens),
        "exact_match": int(pred_tokens == expected),
    }


def safe_mean(values: list[float]) -> float:
    return statistics.fmean(values) if values else 0.0


def main() -> int:
    parser = argparse.ArgumentParser(description="Route-aware constrained demo tuning sweep for final29.")
    parser.add_argument("--include-backups", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    baseline_cfg = read_json(CONFIG_PATH)
    tunings = [
        {
            "config_id": "baseline",
            "description": "Current final29 demo config",
            **baseline_cfg,
        },
        {
            "config_id": "stride4_window42",
            "description": "Denser windows for slightly more stable constrained segmentation",
            **baseline_cfg,
            "window_size": 42,
            "stride": 4,
        },
        {
            "config_id": "smooth7_margin006",
            "description": "Heavier smoothing with slightly stronger low-margin suppression",
            **baseline_cfg,
            "smoothing_window": 7,
            "low_margin_threshold": 0.06,
            "blank_gap_frames": 8,
        },
        {
            "config_id": "conf024_margin005",
            "description": "Slightly more conservative confidence and margin thresholds",
            **baseline_cfg,
            "confidence_threshold": 0.24,
            "low_margin_threshold": 0.05,
            "blank_gap_frames": 8,
        },
    ]

    videos = build_eval_videos(include_backups=args.include_backups)
    detailed_rows: list[dict[str, object]] = []
    summary_rows: list[dict[str, object]] = []

    for tuning in tunings:
        config_id = str(tuning["config_id"])
        run_dir = args.output_dir / config_id
        run_dir.mkdir(parents=True, exist_ok=True)
        print(f"[TUNING] {config_id}", flush=True)
        config_rows: list[dict[str, object]] = []
        for idx, item in enumerate(videos):
            tag = f"{idx:03d}_{item['dataset_group'].lower()}_{item['sentence_group'].lower().replace(' ', '_')}"
            result = run_one(
                video_path=str(item["video_path"]),
                sentence_group=str(item["sentence_group"]),
                model=str(item["model"]),
                fallback_model=str(item["fallback_model"]),
                tuning=tuning,
                run_dir=run_dir,
                tag=tag,
            )
            row = {
                "config_id": config_id,
                "dataset_group": item["dataset_group"],
                "sentence_group": item["sentence_group"],
                "video_path": item["video_path"],
                "model": item["model"],
                "fallback_model": item["fallback_model"],
                "pred_tokens": " ".join(result["pred_tokens"]),
                "exact_match": result["exact_match"],
                "token_accuracy": round(float(result["token_accuracy"]), 6),
                "raw_model_confidence": round(float(result["raw_model_confidence"]), 6),
                "final_decision_confidence": round(float(result["final_decision_confidence"]), 6),
                "uncertain_segments_count": int(result["uncertain_segments_count"]),
                "latency_sec": round(float(result["latency_sec"]), 4),
                "ok": int(bool(result["ok"])),
                "error": result["error"],
                "sequence_csv": result["sequence_csv"],
                "window_csv": result["window_csv"],
                "log_path": result["log_path"],
            }
            config_rows.append(row)
            detailed_rows.append(row)

        by_group: dict[str, list[dict[str, object]]] = defaultdict(list)
        for row in config_rows:
            by_group[str(row["dataset_group"])].append(row)
        for group, rows in sorted(by_group.items()):
            summary_rows.append(
                {
                    "config_id": config_id,
                    "dataset_group": group,
                    "n": len(rows),
                    "exact_match": round(safe_mean([float(r["exact_match"]) for r in rows]), 6),
                    "token_accuracy": round(safe_mean([float(r["token_accuracy"]) for r in rows]), 6),
                    "raw_model_confidence": round(safe_mean([float(r["raw_model_confidence"]) for r in rows]), 6),
                    "final_decision_confidence": round(safe_mean([float(r["final_decision_confidence"]) for r in rows]), 6),
                    "uncertain_segments_count": round(safe_mean([float(r["uncertain_segments_count"]) for r in rows]), 6),
                    "latency_sec": round(safe_mean([float(r["latency_sec"]) for r in rows]), 6),
                }
            )

    detailed_csv = args.output_dir / "sentence_decoder_tuning_detail.csv"
    summary_csv = args.output_dir / "sentence_decoder_tuning_summary.csv"
    with detailed_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(detailed_rows[0].keys()))
        writer.writeheader()
        writer.writerows(detailed_rows)
    with summary_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    baseline_rows = [row for row in summary_rows if row["config_id"] == "baseline"]
    baseline_map = {str(row["dataset_group"]): row for row in baseline_rows}
    best_config = "baseline"
    best_score = (-1.0, -1.0, -999.0)
    for config_id in [str(t["config_id"]) for t in tunings]:
        cfg_rows = [row for row in summary_rows if row["config_id"] == config_id]
        fixed = next((r for r in cfg_rows if r["dataset_group"] == "fixed_demo"), None)
        formal = next((r for r in cfg_rows if r["dataset_group"] == "formal_selected"), None)
        score = (
            float(fixed["exact_match"] if fixed else 0.0) + float(formal["exact_match"] if formal else 0.0),
            -float((fixed["uncertain_segments_count"] if fixed else 99.0) + (formal["uncertain_segments_count"] if formal else 99.0)),
            float((fixed["final_decision_confidence"] if fixed else 0.0) + (formal["final_decision_confidence"] if formal else 0.0)),
        )
        if score > best_score:
            best_score = score
            best_config = config_id

    report_lines = [
        "# Sentence Decoder Tuning Report",
        "",
        f"- videos_evaluated: {len(videos)}",
        f"- configs_tested: {len(tunings)}",
        f"- include_backups: {'yes' if args.include_backups else 'no'}",
        f"- detail_csv: `{detailed_csv}`",
        f"- summary_csv: `{summary_csv}`",
        "",
        "## Configs",
        "",
    ]
    for tuning in tunings:
        report_lines.append(f"- `{tuning['config_id']}`: {tuning['description']}")
    report_lines.extend(["", "## Aggregated Results", ""])
    for row in summary_rows:
        report_lines.append(
            f"- {row['config_id']} | {row['dataset_group']}: exact={float(row['exact_match']):.3f}, token={float(row['token_accuracy']):.3f}, final={float(row['final_decision_confidence']):.3f}, uncertain={float(row['uncertain_segments_count']):.3f}, latency={float(row['latency_sec']):.3f}s"
        )
    report_lines.extend(["", "## Decision", ""])
    report_lines.append(f"- best_config_by_score: `{best_config}`")
    if best_config == "baseline":
        report_lines.append("- conclusion: no tested config beat the current baseline on combined fixed-demo + formal-selected route evaluation.")
    else:
        report_lines.append(f"- conclusion: `{best_config}` outperformed baseline on the selected score rule and should be reviewed for promotion.")
    report_lines.append("")
    report_lines.append("## Baseline Comparison")
    report_lines.append("")
    for row in summary_rows:
        if row["config_id"] == "baseline":
            continue
        baseline = baseline_map.get(str(row["dataset_group"]))
        if not baseline:
            continue
        report_lines.append(
            f"- {row['config_id']} | {row['dataset_group']}: Δexact={float(row['exact_match']) - float(baseline['exact_match']):+.3f}, Δfinal={float(row['final_decision_confidence']) - float(baseline['final_decision_confidence']):+.3f}, Δuncertain={float(row['uncertain_segments_count']) - float(baseline['uncertain_segments_count']):+.3f}"
        )
    report_path = args.output_dir / "sentence_decoder_tuning_report.md"
    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    print(f"BEST_CONFIG={best_config}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
