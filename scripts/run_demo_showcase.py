from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path


def read_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def ensure_dirs(root: Path) -> dict[str, Path]:
    out = {
        "root": root,
        "json": root / "json",
        "csv": root / "csv",
        "text": root / "text",
    }
    for p in out.values():
        p.mkdir(parents=True, exist_ok=True)
    return out


def parse_expected_tokens(video_name: str) -> str:
    stem = Path(video_name).stem
    parts = stem.split("_")
    if len(parts) >= 4 and parts[0].lower().startswith("sentence"):
        return " ".join(parts[1:4])
    return ""


def route_slug(sentence_group: str) -> str:
    return sentence_group.lower().replace(" ", "_")


def run_infer(args_list: list[str], log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as logf:
        subprocess.run(args_list, stdout=logf, stderr=logf, check=True)


def load_sequences(path: Path, preferred_model: str) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    filtered = [r for r in rows if r.get("model") == preferred_model]
    filtered.sort(key=lambda r: r.get("expected_sequence", ""))
    return filtered


def load_all_sequences(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def append_csv_rows(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if path.exists() else "w"
    with path.open(mode, newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if mode == "w":
            writer.writeheader()
        writer.writerows(rows)


def build_route_jobs(input_path: Path, route_cfg: dict, config_default_model: str, config_decode_mode: str) -> list[dict]:
    if input_path.is_file():
        return [
            {
                "sentence_group": parse_expected_tokens(input_path.name) or input_path.stem,
                "input_path": input_path,
                "model": config_default_model,
                "fallback_model": str(route_cfg.get("global_policy", {}).get("fallback_model", "rgb")),
                "decode_mode": config_decode_mode,
            }
        ]

    video_map = {}
    for video in sorted([p for p in input_path.iterdir() if p.is_file()]):
        expected = parse_expected_tokens(video.name)
        if expected:
            video_map[expected] = video

    jobs = []
    global_policy = route_cfg.get("global_policy", {})
    for route in route_cfg.get("sentence_routes", []):
        sentence_group = str(route.get("sentence_group", "")).strip()
        target = video_map.get(sentence_group)
        if not sentence_group or target is None:
            continue
        jobs.append(
            {
                "sentence_group": sentence_group,
                "input_path": target,
                "model": str(route.get("primary_model") or global_policy.get("primary_model") or config_default_model).lower(),
                "fallback_model": str(route.get("fallback_model") or global_policy.get("fallback_model") or "rgb").lower(),
                "decode_mode": str(route.get("decode_mode") or global_policy.get("decode_mode") or config_decode_mode),
            }
        )
    return jobs


def main() -> int:
    parser = argparse.ArgumentParser(description="One-click showcase runner for final29 demo.")
    parser.add_argument("--config", type=Path, default=Path("configs/final29_demo_config.json"))
    parser.add_argument("--route-config", type=Path, default=Path("configs/final29_demo_route_config.json"))
    parser.add_argument("--model", choices=["fusion", "rgb"], default=None)
    parser.add_argument("--input", type=Path, default=None, help="single video or folder")
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--tag", type=str, default="")
    parser.add_argument("--also-run-contrast", action="store_true", help="also run comparison model")
    args = parser.parse_args()

    cfg = read_json(args.config)
    selected_model = args.model or str(cfg.get("default_model", "fusion")).lower()
    compare_model = "rgb" if selected_model == "fusion" else "fusion"
    input_path = Path(args.input or cfg.get("default_input", "dataset/processed/final29/demo_inputs_v2"))
    out_root = Path(args.output_root or cfg.get("showcase_output_root", "demo_outputs/final29_showcase"))
    paths = ensure_dirs(out_root)
    route_cfg = read_json(args.route_config) if args.route_config.exists() else {}
    route_mode = bool(route_cfg) and args.model is None and input_path.is_dir()

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    tag = args.tag.strip() or ts
    seq_prefix = "route" if route_mode else selected_model
    seq_csv = paths["csv"] / f"showcase_sequence_{seq_prefix}_{tag}.csv"
    win_csv = paths["csv"] / f"showcase_window_{seq_prefix}_{tag}.csv"
    status_json = paths["json"] / f"showcase_status_{seq_prefix}_{tag}.json"

    log_path = Path("reports/phase7/phase7c_showcase_run.log")
    jobs = (
        build_route_jobs(
            input_path,
            route_cfg,
            selected_model,
            str(cfg.get("decode_mode", "constrained_demo")),
        )
        if route_mode
        else [
            {
                "sentence_group": "ALL",
                "input_path": input_path,
                "model": selected_model,
                "fallback_model": str(cfg.get("fallback_model", "rgb")),
                "decode_mode": str(cfg.get("decode_mode", "constrained_demo")),
            }
        ]
    )

    all_seq_rows: list[dict] = []
    all_win_rows: list[dict] = []
    route_results: list[dict] = []
    for job in jobs:
        slug = route_slug(job["sentence_group"])
        job_seq_csv = paths["csv"] / f"showcase_sequence_{slug}_{tag}.csv"
        job_win_csv = paths["csv"] / f"showcase_window_{slug}_{tag}.csv"
        job_status_json = paths["json"] / f"showcase_status_{slug}_{tag}.json"
        cmd = [
            sys.executable,
            "scripts/infer_sentence_demo.py",
            "--input",
            str(job["input_path"]),
            "--models",
            str(job["model"]),
            "--decode-mode",
            str(job["decode_mode"]),
            "--window-size",
            str(cfg.get("window_size", 40)),
            "--stride",
            str(cfg.get("stride", 6)),
            "--smoothing-window",
            str(cfg.get("smoothing_window", 5)),
            "--confidence-threshold",
            str(cfg.get("confidence_threshold", 0.2)),
            "--min-token-run",
            str(cfg.get("min_token_run", 1)),
            "--blank-gap-frames",
            str(cfg.get("blank_gap_frames", 6)),
            "--suppress-low-margin-predictions",
            str(cfg.get("low_margin_threshold", 0.04)),
            "--topk",
            str(cfg.get("topk", 5)),
            "--window-csv",
            str(job_win_csv),
            "--sequence-csv",
            str(job_seq_csv),
            "--status-json",
            str(job_status_json),
        ]
        if cfg.get("repeated_token_collapse", True):
            cmd.append("--repeated-token-collapse")
        if cfg.get("fallback_enabled", True):
            cmd.extend(
                [
                    "--enable-fallback",
                    "--fallback-model",
                    str(job["fallback_model"]),
                    "--fallback-confidence-threshold",
                    str(cfg.get("fallback_confidence_threshold", 0.3)),
                ]
            )
        run_infer(cmd, log_path)
        seq_rows = load_all_sequences(job_seq_csv)
        win_rows = load_all_sequences(job_win_csv)
        all_seq_rows.extend(seq_rows)
        all_win_rows.extend(win_rows)
        route_results.append(
            {
                "sentence_group": job["sentence_group"],
                "input_path": str(job["input_path"]),
                "primary_model": job["model"],
                "fallback_model": job["fallback_model"],
                "decode_mode": job["decode_mode"],
                "sequence_csv": str(job_seq_csv),
                "window_csv": str(job_win_csv),
                "status_json": str(job_status_json),
            }
        )

    if all_seq_rows:
        append_csv_rows(seq_csv, all_seq_rows, list(all_seq_rows[0].keys()))
    if all_win_rows:
        append_csv_rows(win_csv, all_win_rows, list(all_win_rows[0].keys()))

    contrast_seq_csv = None
    contrast_win_csv = None
    contrast_status_json = None
    if args.also_run_contrast and not route_mode:
        contrast_seq_csv = paths["csv"] / f"showcase_sequence_{compare_model}_{tag}.csv"
        contrast_win_csv = paths["csv"] / f"showcase_window_{compare_model}_{tag}.csv"
        contrast_status_json = paths["json"] / f"showcase_status_{compare_model}_{tag}.json"
        cmd2 = cmd.copy()
        cmd2[cmd2.index("--models") + 1] = compare_model
        cmd2[cmd2.index("--window-csv") + 1] = str(contrast_win_csv)
        cmd2[cmd2.index("--sequence-csv") + 1] = str(contrast_seq_csv)
        cmd2[cmd2.index("--status-json") + 1] = str(contrast_status_json)
        run_infer(cmd2, log_path)
    elif args.also_run_contrast and route_mode:
        summary_note = paths["text"] / f"showcase_route_contrast_note_{tag}.txt"
        summary_note.write_text("Route mode already mixes per-sentence primary models; contrast run skipped.\n", encoding="utf-8")

    seq_rows = load_all_sequences(seq_csv)
    summary_lines = [
        f"showcase_tag={tag}",
        f"input={input_path}",
        f"default_model={selected_model}",
        f"route_mode={'yes' if route_mode else 'no'}",
        f"route_config={args.route_config if route_mode else 'not_used'}",
        f"decode_mode={cfg.get('decode_mode','constrained_demo')}",
        f"sequence_csv={seq_csv}",
        f"window_csv={win_csv}",
        "",
        "sentence_outputs:",
    ]
    for r in seq_rows:
        summary_lines.append(
            f"- {r.get('expected_sequence','')} [{r.get('model','')}] -> {r.get('pred_sequence','')}"
        )

    if contrast_seq_csv is not None and contrast_seq_csv.exists():
        c_rows = load_sequences(contrast_seq_csv, compare_model)
        summary_lines.append("")
        summary_lines.append(f"contrast_model={compare_model}")
        for r in c_rows:
            summary_lines.append(f"- {r.get('expected_sequence','')} -> {r.get('pred_sequence','')}")

    summary_txt = paths["text"] / "showcase_summary.txt"
    summary_txt.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")

    result_json = {
        "tag": tag,
        "input": str(input_path),
        "default_model": selected_model,
        "route_mode": route_mode,
        "route_config": str(args.route_config) if route_mode else "",
        "decode_mode": cfg.get("decode_mode", "constrained_demo"),
        "sequence_csv": str(seq_csv),
        "window_csv": str(win_csv),
        "summary_txt": str(summary_txt),
        "outputs": [{k: v for k, v in r.items()} for r in seq_rows],
        "route_results": route_results,
    }
    if contrast_seq_csv is not None and contrast_seq_csv.exists():
        result_json["contrast_model"] = compare_model
        result_json["contrast_sequence_csv"] = str(contrast_seq_csv)
    (paths["json"] / "showcase_result.json").write_text(json.dumps(result_json, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
