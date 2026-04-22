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

DEMO_VOCAB = {"STUDENT", "GO", "SCHOOL", "STUDY", "BOOK", "MOTHER", "DRINK", "WATER"}
DEMO_CONFIG_PATH = Path("configs/final29_demo_config.json")


def parse_expected_tokens(video_path: Path) -> list[str]:
    stem = video_path.stem.upper()
    tokens = [part for part in stem.replace("-", "_").split("_") if part]
    from_name = [token for token in tokens if token in DEMO_VOCAB]
    if from_name:
        return from_name
    parent = video_path.parent.name.upper()
    if parent in DEMO_VOCAB:
        return [parent]
    return []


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


def collect_eval_videos(manifest_path: Path, selection_csv: Path, include_backups: bool) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    fixed = [
        Path("dataset/processed/final29/demo_inputs_v2/sentence1_STUDENT_GO_SCHOOL_v2_pause.mp4"),
        Path("dataset/processed/final29/demo_inputs_v2/sentence2_STUDENT_STUDY_BOOK_v2_pause.mp4"),
        Path("dataset/processed/final29/demo_inputs_v2/sentence3_MOTHER_DRINK_WATER_v2_pause.mp4"),
    ]
    for path in fixed:
        if path.is_file():
            out.append(
                {
                    "dataset_group": "fixed_demo",
                    "video_path": str(path),
                    "sentence_group": "FIXED_DEMO",
                    "video_role": "fixed",
                }
            )

    sentence_self = [
        Path("dataset/processed/final29/demo_inputs/sentence1_STUDENT_GO_SCHOOL.mp4"),
        Path("dataset/processed/final29/demo_inputs/sentence2_STUDENT_STUDY_BOOK.mp4"),
        Path("dataset/processed/final29/demo_inputs/sentence3_MOTHER_DRINK_WATER.mp4"),
    ]
    for path in sentence_self:
        if path.is_file():
            out.append(
                {
                    "dataset_group": "self_sentence",
                    "video_path": str(path),
                    "sentence_group": "SELF_SENTENCE",
                    "video_role": "self_sentence",
                }
            )

    if selection_csv.is_file():
        with selection_csv.open(newline="", encoding="utf-8") as f:
            selected_rows = list(csv.DictReader(f))
        seen = {row["video_path"] for row in out}
        for row in selected_rows:
            sentence_group = str(row.get("sentence_group", "")).strip().upper()
            selected_video = str(row.get("selected_video_path", "")).strip()
            backup_video = str(row.get("backup_video_path", "")).strip()
            if sentence_group and selected_video:
                p = Path(selected_video)
                if p.is_file() and str(p) not in seen:
                    out.append(
                        {
                            "dataset_group": "formal_selected",
                            "video_path": str(p),
                            "sentence_group": sentence_group,
                            "video_role": "selected",
                        }
                    )
                    seen.add(str(p))
            if include_backups and sentence_group and backup_video:
                bp = Path(backup_video)
                if bp.is_file() and str(bp) not in seen:
                    out.append(
                        {
                            "dataset_group": "formal_backup",
                            "video_path": str(bp),
                            "sentence_group": sentence_group,
                            "video_role": "backup",
                        }
                    )
                    seen.add(str(bp))

    if manifest_path.is_file():
        with manifest_path.open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        seen = {row["video_path"] for row in out}
        for row in rows:
            gloss = str(row.get("gloss", "")).strip().upper()
            split = str(row.get("split", "")).strip()
            usable = str(row.get("usable", "")).strip().lower() in {"yes", "true", "1", "y"}
            video_path = str(row.get("file_path", "")).strip()
            if not usable or split != "test_self" or gloss not in DEMO_VOCAB or not video_path:
                continue
            p = Path(video_path)
            if not p.is_file():
                continue
            if str(p) in seen:
                continue
            out.append(
                {
                    "dataset_group": "self_single",
                    "video_path": str(p),
                    "sentence_group": gloss,
                    "video_role": "manifest_self_single",
                }
            )
            seen.add(str(p))
    return out


def load_demo_config() -> dict[str, object]:
    return json.loads(DEMO_CONFIG_PATH.read_text(encoding="utf-8"))


def run_one(
    *,
    video_path: Path,
    model_name: str,
    fusion_checkpoint: Path,
    run_dir: Path,
    tag: str,
    demo_cfg: dict[str, object],
) -> dict[str, object]:
    sequence_csv = run_dir / f"{tag}_sequence.csv"
    window_csv = run_dir / f"{tag}_window.csv"
    status_json = run_dir / f"{tag}_status.json"
    log_path = run_dir / f"{tag}.log"
    cmd = [
        sys.executable,
        "scripts/infer_sentence_demo.py",
        "--input",
        str(video_path),
        "--models",
        model_name,
        "--decode-mode",
        str(demo_cfg.get("decode_mode", "constrained_demo")),
        "--fusion-checkpoint",
        str(fusion_checkpoint),
        "--window-size",
        str(demo_cfg.get("window_size", 40)),
        "--stride",
        str(demo_cfg.get("stride", 6)),
        "--smoothing-window",
        str(demo_cfg.get("smoothing_window", 5)),
        "--confidence-threshold",
        str(demo_cfg.get("confidence_threshold", 0.2)),
        "--min-token-run",
        str(demo_cfg.get("min_token_run", 1)),
        "--blank-gap-frames",
        str(demo_cfg.get("blank_gap_frames", 6)),
        "--suppress-low-margin-predictions",
        str(demo_cfg.get("low_margin_threshold", 0.04)),
        "--topk",
        str(demo_cfg.get("topk", 5)),
        "--repeated-token-collapse",
        "--enable-fallback",
        "--fallback-model",
        str(demo_cfg.get("fallback_model", "rgb")),
        "--fallback-confidence-threshold",
        str(demo_cfg.get("fallback_confidence_threshold", 0.3)),
        "--window-csv",
        str(window_csv),
        "--sequence-csv",
        str(sequence_csv),
        "--status-json",
        str(status_json),
    ]
    start = time.perf_counter()
    with log_path.open("w", encoding="utf-8") as logf:
        proc = subprocess.run(cmd, stdout=logf, stderr=logf, text=True, check=False)
    latency = time.perf_counter() - start
    if proc.returncode != 0:
        return {
            "ok": False,
            "error": f"inference_failed_{proc.returncode}",
            "latency_sec": latency,
            "pred_tokens": [],
            "raw_conf": 0.0,
            "final_conf": 0.0,
            "uncertain_count": 0,
            "fallback_used": False,
            "sequence_csv": str(sequence_csv),
            "window_csv": str(window_csv),
            "log_path": str(log_path),
        }

    with sequence_csv.open(newline="", encoding="utf-8") as f:
        seq_rows = list(csv.DictReader(f))
    with window_csv.open(newline="", encoding="utf-8") as f:
        win_rows = list(csv.DictReader(f))
    row = seq_rows[0] if seq_rows else {}
    pred_tokens = [t for t in str(row.get("pred_sequence", "")).split() if t.strip()]
    raw_conf = float(row.get("raw_model_confidence", row.get("avg_confidence", 0.0)) or 0.0)
    final_conf = float(row.get("final_decision_confidence", raw_conf) or 0.0)
    template_match = float(row.get("template_match", 0.0) or 0.0)
    template_margin = float(row.get("template_margin", 0.0) or 0.0)
    fallback_used = str(row.get("used_fallback", "no")).strip().lower() == "yes"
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
        "raw_conf": raw_conf,
        "final_conf": final_conf,
        "uncertain_count": uncertain_count,
        "fallback_used": fallback_used,
        "sequence_csv": str(sequence_csv),
        "window_csv": str(window_csv),
        "log_path": str(log_path),
    }


def safe_mean(values: list[float]) -> float:
    return statistics.fmean(values) if values else 0.0


def main() -> int:
    parser = argparse.ArgumentParser(description="A/B demo mode evaluation: final29 fusion vs demo8 fusion.")
    parser.add_argument("--manifest", type=Path, default=Path("dataset/manifests/phase2/final29_manifest_phase2_latest.csv"))
    parser.add_argument("--final29-fusion-ckpt", type=Path, default=Path("checkpoints/final29/fusion/best.pt"))
    parser.add_argument("--demo8-fusion-ckpt", type=Path, default=Path("checkpoints/demo8/best.pt"))
    parser.add_argument(
        "--selection-csv",
        type=Path,
        default=Path("reports/self_recorded_eval/final_demo_video_selection.csv"),
    )
    parser.add_argument("--include-backups", action="store_true")
    parser.add_argument("--output-csv", type=Path, default=Path("reports/ab_demo_mode_metrics.csv"))
    parser.add_argument("--report-md", type=Path, default=Path("reports/ab_demo_mode_report.md"))
    parser.add_argument("--examples-md", type=Path, default=Path("reports/ab_demo_mode_examples.md"))
    parser.add_argument("--work-dir", type=Path, default=Path("reports/ab_runs"))
    args = parser.parse_args()

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    demo_cfg = load_demo_config()

    videos = collect_eval_videos(args.manifest, args.selection_csv, args.include_backups)
    rows: list[dict[str, object]] = []

    for idx, item in enumerate(videos):
        video = Path(item["video_path"])
        group = item["dataset_group"]
        sentence_group = item["sentence_group"]
        video_role = item["video_role"]
        expected = parse_expected_tokens(video)
        if group in {"formal_selected", "formal_backup"} and sentence_group and sentence_group != "FIXED_DEMO":
            expected = sentence_group.split()
        for model_key, ckpt in [("final29_fusion", args.final29_fusion_ckpt), ("demo8_fusion", args.demo8_fusion_ckpt)]:
            tag = f"{idx:03d}_{model_key}"
            result = run_one(
                video_path=video,
                model_name="fusion",
                fusion_checkpoint=ckpt,
                run_dir=args.work_dir,
                tag=tag,
                demo_cfg=demo_cfg,
            )
            pred = result["pred_tokens"]
            exact = int(bool(expected) and pred == expected)
            tok_acc = token_accuracy(expected, pred)
            rows.append(
                {
                    "dataset_group": group,
                    "sentence_group": sentence_group,
                    "video_role": video_role,
                    "video_path": str(video),
                    "expected_tokens": " ".join(expected),
                    "model_variant": model_key,
                    "pred_tokens": " ".join(pred),
                    "sentence_exact_match": exact,
                    "token_accuracy": tok_acc,
                    "raw_model_confidence": float(result["raw_conf"]),
                    "final_decision_confidence": float(result["final_conf"]),
                    "uncertain_segments_count": int(result["uncertain_count"]),
                    "fallback_count": int(bool(result["fallback_used"])),
                    "latency_sec": float(result["latency_sec"]),
                    "ok": int(bool(result["ok"])),
                    "error": str(result["error"]),
                    "sequence_csv": str(result["sequence_csv"]),
                    "window_csv": str(result["window_csv"]),
                    "log_path": str(result["log_path"]),
                }
            )

    fieldnames = [
        "dataset_group",
        "sentence_group",
        "video_role",
        "video_path",
        "expected_tokens",
        "model_variant",
        "pred_tokens",
        "sentence_exact_match",
        "token_accuracy",
        "raw_model_confidence",
        "final_decision_confidence",
        "uncertain_segments_count",
        "fallback_count",
        "latency_sec",
        "ok",
        "error",
        "sequence_csv",
        "window_csv",
        "log_path",
    ]
    with args.output_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    grouped: dict[tuple[str, str], list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        grouped[(str(row["dataset_group"]), str(row["model_variant"]))].append(row)

    summary_lines = [
        "# Demo Mode A/B Report",
        "",
        f"- Total videos evaluated: {len(videos)}",
        f"- Total model runs: {len(rows)}",
        "",
        "## Aggregated Metrics",
    ]
    summary_table_rows: list[dict[str, object]] = []
    for key in sorted(grouped.keys()):
        data = grouped[key]
        group, model_variant = key
        summary = {
            "dataset_group": group,
            "model_variant": model_variant,
            "n": len(data),
            "sentence_exact_match": safe_mean([float(x["sentence_exact_match"]) for x in data]),
            "token_accuracy": safe_mean([float(x["token_accuracy"]) for x in data]),
            "raw_model_confidence": safe_mean([float(x["raw_model_confidence"]) for x in data]),
            "final_decision_confidence": safe_mean([float(x["final_decision_confidence"]) for x in data]),
            "uncertain_segments_count": safe_mean([float(x["uncertain_segments_count"]) for x in data]),
            "fallback_count": sum(int(x["fallback_count"]) for x in data),
            "latency_sec": safe_mean([float(x["latency_sec"]) for x in data]),
        }
        summary_table_rows.append(summary)
        summary_lines.append(
            f"- {group} | {model_variant}: exact={summary['sentence_exact_match']:.3f}, token_acc={summary['token_accuracy']:.3f}, raw={summary['raw_model_confidence']:.3f}, final={summary['final_decision_confidence']:.3f}, uncertain={summary['uncertain_segments_count']:.3f}, fallback={summary['fallback_count']}, latency={summary['latency_sec']:.3f}s"
        )

    def pick(group: str, model: str, metric: str) -> float:
        for row in summary_table_rows:
            if row["dataset_group"] == group and row["model_variant"] == model:
                return float(row[metric])
        return 0.0

    formal_final29_exact = pick("formal_selected", "final29_fusion", "sentence_exact_match")
    formal_demo8_exact = pick("formal_selected", "demo8_fusion", "sentence_exact_match")
    formal_final29_conf = pick("formal_selected", "final29_fusion", "final_decision_confidence")
    formal_demo8_conf = pick("formal_selected", "demo8_fusion", "final_decision_confidence")
    formal_final29_uncertain = pick("formal_selected", "final29_fusion", "uncertain_segments_count")
    formal_demo8_uncertain = pick("formal_selected", "demo8_fusion", "uncertain_segments_count")
    final29_final_conf = safe_mean([float(r["final_decision_confidence"]) for r in rows if r["model_variant"] == "final29_fusion"])
    demo8_final_conf = safe_mean([float(r["final_decision_confidence"]) for r in rows if r["model_variant"] == "demo8_fusion"])
    final29_uncertain = safe_mean([float(r["uncertain_segments_count"]) for r in rows if r["model_variant"] == "final29_fusion"])
    demo8_uncertain = safe_mean([float(r["uncertain_segments_count"]) for r in rows if r["model_variant"] == "demo8_fusion"])
    recommend_demo8 = (
        formal_demo8_exact > formal_final29_exact + 0.05
        and formal_demo8_conf > formal_final29_conf + 0.03
        and formal_demo8_uncertain <= formal_final29_uncertain
    )
    ui_default = "demo8_fusion" if recommend_demo8 else "final29_fusion"

    summary_lines.extend(
        [
            "",
            "## Required Conclusions",
            f"- Formal self-recorded stability winner: {'demo8_fusion' if formal_demo8_exact > formal_final29_exact else 'final29_fusion'}",
            f"- Formal self-recorded exact match (final29 vs demo8): {formal_final29_exact:.3f} vs {formal_demo8_exact:.3f}",
            f"- Higher raw confidence: {'demo8_fusion' if safe_mean([float(r['raw_model_confidence']) for r in rows if r['model_variant']=='demo8_fusion']) > safe_mean([float(r['raw_model_confidence']) for r in rows if r['model_variant']=='final29_fusion']) else 'final29_fusion'}",
            f"- Higher final decision confidence: {'demo8_fusion' if demo8_final_conf > final29_final_conf else 'final29_fusion'}",
            f"- Fewer uncertain segments: {'demo8_fusion' if demo8_uncertain < final29_uncertain else 'final29_fusion'}",
            f"- Formal self-recorded confidence (final29 vs demo8): {formal_final29_conf:.3f} vs {formal_demo8_conf:.3f}",
            f"- Formal self-recorded uncertain segments (final29 vs demo8): {formal_final29_uncertain:.3f} vs {formal_demo8_uncertain:.3f}",
            f"- UI demo default recommendation: {ui_default}",
            f"- Switch default now: {'yes' if recommend_demo8 else 'no'}",
        ]
    )
    args.report_md.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")

    examples = ["# Demo Mode A/B Examples", ""]
    for row in rows:
        if row["expected_tokens"] and row["pred_tokens"] != row["expected_tokens"]:
            examples.append(
                f"- {row['model_variant']} | {row['dataset_group']} | {row['sentence_group']} | `{Path(str(row['video_path'])).name}` | expected=`{row['expected_tokens']}` | pred=`{row['pred_tokens']}` | final={float(row['final_decision_confidence']):.3f} | uncertain={row['uncertain_segments_count']}"
            )
    if len(examples) == 2:
        examples.append("- No mismatch examples found.")
    args.examples_md.write_text("\n".join(examples) + "\n", encoding="utf-8")

    print(f"UI_DEFAULT={ui_default}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
