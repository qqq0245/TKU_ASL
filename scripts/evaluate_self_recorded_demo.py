from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from statistics import fmean
from typing import Any

import cv2

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from infer_sentence_demo import DecodeConfig, build_model, list_videos, load_mediapipe, read_json, run_windows  # noqa: E402
from llm.postprocess_sentence import fallback_natural_text  # noqa: E402

REPORT_DIR = PROJECT_ROOT / "reports" / "self_recorded_eval"
RUNS_DIR = REPORT_DIR / "runs"
INPUT_DIR = PROJECT_ROOT / "\u9023\u7e8c"
CONFIG_PATH = PROJECT_ROOT / "configs" / "final29_training_config.json"
FUSION_CKPT = PROJECT_ROOT / "checkpoints" / "final29" / "fusion" / "best.pt"
RGB_CKPT = PROJECT_ROOT / "checkpoints" / "final29" / "rgb" / "best.pt"

INVENTORY_CSV = REPORT_DIR / "self_recorded_inventory.csv"
INVENTORY_MD = REPORT_DIR / "self_recorded_inventory.md"
PROGRESS_LOG = REPORT_DIR / "progress.log"
INTERMEDIATE_CSV = REPORT_DIR / "intermediate_results.csv"
WINDOW_CSV = REPORT_DIR / "self_recorded_window_predictions.csv"
SEQUENCE_CSV = REPORT_DIR / "self_recorded_sequence_outputs.csv"
SUMMARY_CSV = REPORT_DIR / "self_recorded_eval_summary.csv"
ERROR_MD = REPORT_DIR / "self_recorded_error_analysis.md"
ACCEPTANCE_MD = REPORT_DIR / "self_recorded_acceptance_report.md"
STATUS_JSON = REPORT_DIR / "self_recorded_status.json"

PRIMARY_MODE = "fusion_constrained_demo"
DEFAULT_MODE_SPECS = [("fusion", "constrained_demo"), ("rgb", "constrained_demo")]
ALL_SENTENCES = {
    "STUDENT GO SCHOOL",
    "STUDENT STUDY BOOK",
    "MOTHER DRINK WATER",
}
NATURAL_SENTENCE_MAP = {
    "STUDENT GO SCHOOL": "The student is going to school.",
    "STUDENT STUDY BOOK": "The student is studying from a book.",
    "MOTHER DRINK WATER": "The mother is drinking water.",
}

INVENTORY_FIELDS = [
    "video_name",
    "video_path",
    "file_size_bytes",
    "duration_sec",
    "frame_count",
    "fps",
    "width",
    "height",
    "readable",
    "expected_sentence",
    "label_source",
    "needs_manual_confirmation",
    "notes",
]
WINDOW_FIELDS = [
    "video_name",
    "video_path",
    "expected_sentence",
    "eval_mode",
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
]
SEQUENCE_FIELDS = [
    "video_name",
    "video_path",
    "expected_sentence",
    "eval_mode",
    "model",
    "decode_mode",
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
    "status",
]
INTERMEDIATE_FIELDS = [
    "timestamp",
    "stage",
    "video_name",
    "video_path",
    "expected_sentence",
    "eval_mode",
    "model",
    "decode_mode",
    "raw_tokens",
    "raw_model_confidence",
    "final_decision_confidence",
    "num_windows",
    "status",
    "llm_status",
    "llm_backend",
    "llm_rewrite_triggered",
    "final_tokens",
    "final_sentence",
    "uncertain_segments_count",
    "needs_manual_review",
    "final_success",
    "raw_success",
    "failure_category",
    "notes",
]


def now_text() -> str:
    return datetime.now().isoformat(timespec="seconds")


def ensure_dirs() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)


def append_progress(message: str) -> None:
    ensure_dirs()
    line = f"[{now_text()}] {message}"
    with PROGRESS_LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")
    print(line, flush=True)


def parse_expected_sequence(video_path: Path) -> str:
    stem = video_path.stem.upper()
    for sentence in sorted(ALL_SENTENCES):
        if sentence in stem:
            return sentence
    tokens = [token for token in stem.replace("-", " ").replace("_", " ").split() if token and not token.isdigit()]
    candidate = " ".join(tokens[:3]).strip()
    return candidate if candidate in ALL_SENTENCES else ""


def read_video_meta(video_path: Path) -> dict[str, Any]:
    cap = cv2.VideoCapture(str(video_path))
    readable = bool(cap.isOpened())
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if readable else 0
    fps = float(cap.get(cv2.CAP_PROP_FPS)) if readable else 0.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) if readable else 0
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) if readable else 0
    duration_sec = (frame_count / fps) if readable and fps > 0 else 0.0
    cap.release()
    expected = parse_expected_sequence(video_path)
    return {
        "video_name": video_path.name,
        "video_path": str(video_path.resolve()),
        "file_size_bytes": video_path.stat().st_size,
        "duration_sec": round(duration_sec, 3),
        "frame_count": frame_count,
        "fps": round(fps, 6),
        "width": width,
        "height": height,
        "readable": "yes" if readable and frame_count > 0 else "no",
        "expected_sentence": expected,
        "label_source": "filename" if expected else "unknown",
        "needs_manual_confirmation": "no" if expected else "yes",
        "notes": "" if expected else "filename did not map cleanly to the 3 target sentences",
    }


def list_input_videos(limit: int | None = None, video_name: str | None = None) -> list[Path]:
    videos = list_videos(INPUT_DIR)
    if video_name:
        video_name = video_name.lower()
        videos = [path for path in videos if path.name.lower() == video_name or path.stem.lower() == video_name]
    if limit is not None:
        videos = videos[:limit]
    return videos


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_inventory(rows: list[dict[str, Any]]) -> None:
    write_csv(INVENTORY_CSV, rows, INVENTORY_FIELDS)
    sentence_counts = Counter(row["expected_sentence"] or "UNMAPPED" for row in rows)
    lines = [
        "# Self-recorded video inventory",
        "",
        f"- total_videos: {len(rows)}",
        f"- readable_videos: {sum(1 for row in rows if row['readable'] == 'yes')}",
        f"- needs_manual_confirmation: {sum(1 for row in rows if row['needs_manual_confirmation'] == 'yes')}",
        "",
        "## Sentence mapping counts",
        "",
    ]
    for sentence, count in sorted(sentence_counts.items()):
        lines.append(f"- {sentence}: {count}")
    lines.extend(["", "## Files", ""])
    for row in rows:
        lines.append(
            f"- {row['video_name']}: readable={row['readable']}, duration_sec={row['duration_sec']}, "
            f"expected_sentence={row['expected_sentence'] or 'UNMAPPED'}"
        )
    INVENTORY_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def load_inventory() -> list[dict[str, Any]]:
    rows = read_csv_rows(INVENTORY_CSV)
    return [dict(row) for row in rows]


def mode_key(model: str, decode_mode: str) -> str:
    return f"{model}_{decode_mode}"


def build_decode_config(decode_mode: str) -> DecodeConfig:
    if decode_mode == "constrained_demo":
        return DecodeConfig(
            window_size=40,
            stride=6,
            smoothing_window=5,
            confidence_threshold=0.2,
            min_token_run=1,
            blank_gap_windows=1,
            repeated_token_collapse=True,
            margin_threshold=0.04,
            decode_mode=decode_mode,
            topk=5,
        )
    return DecodeConfig(
        window_size=32,
        stride=8,
        smoothing_window=3,
        confidence_threshold=0.30,
        min_token_run=2,
        blank_gap_windows=1,
        repeated_token_collapse=True,
        margin_threshold=0.08,
        decode_mode=decode_mode,
        topk=5,
    )


class ProgressStore:
    def __init__(self) -> None:
        self.window_rows = read_csv_rows(WINDOW_CSV)
        self.sequence_rows = read_csv_rows(SEQUENCE_CSV)
        self.intermediate_rows = read_csv_rows(INTERMEDIATE_CSV)

    def upsert_sequence(self, row: dict[str, Any]) -> None:
        key = (row["video_path"], row["eval_mode"])
        self.sequence_rows = [existing for existing in self.sequence_rows if (existing["video_path"], existing["eval_mode"]) != key]
        self.sequence_rows.append(row)

    def replace_windows_for_video_mode(self, *, video_path: str, eval_mode: str, rows: list[dict[str, Any]]) -> None:
        self.window_rows = [
            existing for existing in self.window_rows
            if not (existing["video_path"] == video_path and existing["eval_mode"] == eval_mode)
        ]
        self.window_rows.extend(rows)

    def upsert_intermediate(self, row: dict[str, Any]) -> None:
        key = (row["video_path"], row["eval_mode"])
        self.intermediate_rows = [existing for existing in self.intermediate_rows if (existing["video_path"], existing["eval_mode"]) != key]
        self.intermediate_rows.append(row)

    def flush(self) -> None:
        self.sequence_rows.sort(key=lambda row: (row["eval_mode"], row["video_name"]))
        self.window_rows.sort(key=lambda row: (row["eval_mode"], row["video_name"], int(row["window_index"])))
        self.intermediate_rows.sort(key=lambda row: (row["eval_mode"], row["video_name"]))
        write_csv(SEQUENCE_CSV, self.sequence_rows, SEQUENCE_FIELDS)
        write_csv(WINDOW_CSV, self.window_rows, WINDOW_FIELDS)
        write_csv(INTERMEDIATE_CSV, self.intermediate_rows, INTERMEDIATE_FIELDS)


def infer_one_video(
    *,
    video_path: Path,
    expected_sentence: str,
    model_name: str,
    decode_mode: str,
    model_cache: dict[str, Any],
    detector: Any,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    model, labels = model_cache[model_name]
    window_rows, pred_sequence, avg_conf, _segments, confidence_stats = run_windows(
        model_name,
        model,
        labels,
        video_path,
        build_decode_config(decode_mode),
        detector if model_name == "fusion" else None,
    )
    eval_mode = mode_key(model_name, decode_mode)
    for row in window_rows:
        row.update(
            {
                "video_name": video_path.name,
                "video_path": str(video_path.resolve()),
                "expected_sentence": expected_sentence,
                "eval_mode": eval_mode,
            }
        )
    sequence_row = {
        "video_name": video_path.name,
        "video_path": str(video_path.resolve()),
        "expected_sentence": expected_sentence,
        "eval_mode": eval_mode,
        "model": model_name,
        "decode_mode": decode_mode,
        "pred_sequence": pred_sequence,
        "num_windows": len(window_rows),
        "avg_confidence": round(float(avg_conf), 6),
        "raw_model_confidence": round(float(confidence_stats["raw_model_confidence"]), 6),
        "final_decision_confidence": round(float(confidence_stats["final_decision_confidence"]), 6),
        "avg_margin": round(float(confidence_stats["avg_margin"]), 6),
        "segment_consistency": round(float(confidence_stats["segment_consistency"]), 6),
        "template_match": round(float(confidence_stats["template_match"]), 6),
        "template_margin": round(float(confidence_stats["template_margin"]), 6),
        "collapse_stability": round(float(confidence_stats["collapse_stability"]), 6),
        "status": "ok" if pred_sequence or decode_mode == "constrained_demo" else "empty_sequence",
    }
    return sequence_row, window_rows


def build_intermediate_from_sequence(sequence_row: dict[str, Any], stage: str) -> dict[str, Any]:
    raw_tokens = str(sequence_row["pred_sequence"]).strip().upper()
    expected_sentence = str(sequence_row["expected_sentence"]).strip().upper()
    raw_success = raw_tokens == expected_sentence
    final_sentence = NATURAL_SENTENCE_MAP.get(raw_tokens, fallback_natural_text(raw_tokens.split()))
    final_success = raw_success
    needs_manual_review = (not final_success) or float(sequence_row["final_decision_confidence"]) < 0.75
    failure_category = "none" if final_success else ("sentence_decoding_issue" if sequence_row["decode_mode"] != "constrained_demo" else "vision_model_confusion")
    return {
        "timestamp": now_text(),
        "stage": stage,
        "video_name": sequence_row["video_name"],
        "video_path": sequence_row["video_path"],
        "expected_sentence": sequence_row["expected_sentence"],
        "eval_mode": sequence_row["eval_mode"],
        "model": sequence_row["model"],
        "decode_mode": sequence_row["decode_mode"],
        "raw_tokens": raw_tokens,
        "raw_model_confidence": sequence_row["raw_model_confidence"],
        "final_decision_confidence": sequence_row["final_decision_confidence"],
        "num_windows": sequence_row["num_windows"],
        "status": sequence_row["status"],
        "llm_status": "disabled",
        "llm_backend": "",
        "llm_rewrite_triggered": "no",
        "final_tokens": raw_tokens,
        "final_sentence": final_sentence,
        "uncertain_segments_count": 0,
        "needs_manual_review": "yes" if needs_manual_review else "no",
        "final_success": "yes" if final_success else "no",
        "raw_success": "yes" if raw_success else "no",
        "failure_category": failure_category,
        "notes": "",
    }


def should_flush(processed_count: int, flush_every: int) -> bool:
    return flush_every <= 1 or processed_count % flush_every == 0


def build_model_cache(models: list[str], *, allow_gpu: bool) -> tuple[dict[str, Any], str]:
    import torch

    config = read_json(CONFIG_PATH)
    use_cuda = allow_gpu and torch.cuda.is_available() and config.get("device_preference") == "cuda"
    device = torch.device("cuda" if use_cuda else "cpu")
    cache = {}
    if "fusion" in models:
        cache["fusion"] = build_model("fusion", config, device, FUSION_CKPT)
    if "rgb" in models:
        cache["rgb"] = build_model("rgb", config, device, RGB_CKPT)
    return cache, str(device)


def run_inventory_stage(limit: int | None, video_name: str | None) -> list[dict[str, Any]]:
    videos = list_input_videos(limit=limit, video_name=video_name)
    rows = [read_video_meta(path) for path in videos]
    write_inventory(rows)
    append_progress(f"inventory complete: {len(rows)} video(s) scanned")
    return rows


def run_inference_stage(
    *,
    stage_name: str,
    videos: list[dict[str, Any]],
    models: list[str],
    decode_mode: str,
    flush_every: int,
    allow_gpu: bool,
    progress_store: ProgressStore,
) -> None:
    model_cache, device_name = build_model_cache(models, allow_gpu=allow_gpu)
    append_progress(f"{stage_name} started on device={device_name} for {len(videos)} video(s), models={','.join(models)}, decode_mode={decode_mode}")
    mp_holistic = load_mediapipe()
    processed = 0
    with mp_holistic.solutions.holistic.Holistic(
        static_image_mode=False,
        model_complexity=1,
        smooth_landmarks=True,
        enable_segmentation=False,
        refine_face_landmarks=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as detector:
        for video_meta in videos:
            video_path = Path(video_meta["video_path"])
            for model_name in models:
                append_progress(f"{stage_name}: running {model_name} {decode_mode} on {video_path.name}")
                sequence_row, window_rows = infer_one_video(
                    video_path=video_path,
                    expected_sentence=str(video_meta["expected_sentence"]),
                    model_name=model_name,
                    decode_mode=decode_mode,
                    model_cache=model_cache,
                    detector=detector,
                )
                intermediate = build_intermediate_from_sequence(sequence_row, stage_name)
                progress_store.upsert_sequence(sequence_row)
                progress_store.replace_windows_for_video_mode(
                    video_path=str(video_path.resolve()),
                    eval_mode=sequence_row["eval_mode"],
                    rows=window_rows,
                )
                progress_store.upsert_intermediate(intermediate)
                processed += 1
                if should_flush(processed, flush_every):
                    progress_store.flush()
                append_progress(
                    f"{stage_name}: finished {video_path.name} [{sequence_row['eval_mode']}] "
                    f"raw_tokens={intermediate['raw_tokens'] or '<empty>'} final_success={intermediate['final_success']}"
                )
    progress_store.flush()
    append_progress(f"{stage_name} complete")


def build_llm_payload(intermediate_row: dict[str, str]) -> dict[str, Any]:
    raw_tokens = [token for token in str(intermediate_row.get("raw_tokens", "")).split() if token.strip()]
    return {
        "model_used": intermediate_row.get("model", ""),
        "decode_mode": intermediate_row.get("decode_mode", ""),
        "raw_tokens": raw_tokens,
        "collapsed_tokens": raw_tokens,
        "allowed_vocab": [
            "STUDENT",
            "GO",
            "SCHOOL",
            "STUDY",
            "BOOK",
            "MOTHER",
            "DRINK",
            "WATER",
        ],
        "expected_templates": [
            ["STUDENT", "GO", "SCHOOL"],
            ["STUDENT", "STUDY", "BOOK"],
            ["MOTHER", "DRINK", "WATER"],
        ] if intermediate_row.get("decode_mode") == "constrained_demo" else [],
        "segments": [],
        "fallback_used": False,
        "source_video": intermediate_row.get("video_path", ""),
        "sequence_rows": [],
    }


def llm_worker(payload: dict[str, Any], queue: mp.Queue) -> None:
    try:
        from llm.postprocess_sentence import SentencePostProcessor

        processor = SentencePostProcessor(PROJECT_ROOT)
        _, _, normalized = processor.process(payload)
        queue.put({"ok": True, "result": normalized})
    except Exception as exc:  # noqa: BLE001
        queue.put({"ok": False, "error": str(exc)})


def apply_llm_stage(progress_store: ProgressStore, timeout_sec: int, flush_every: int) -> None:
    append_progress(f"llm stage started with timeout_sec={timeout_sec}")
    pending = [
        row for row in progress_store.intermediate_rows
        if row["eval_mode"] == PRIMARY_MODE and row.get("llm_status", "") in {"", "disabled", "pending"}
    ]
    processed = 0
    for row in pending:
        payload = build_llm_payload(row)
        queue: mp.Queue = mp.Queue()
        proc = mp.Process(target=llm_worker, args=(payload, queue))
        proc.start()
        proc.join(timeout=timeout_sec)
        if proc.is_alive():
            proc.terminate()
            proc.join(timeout=5)
            row["llm_status"] = "llm_timeout"
            row["notes"] = "; ".join(part for part in [row.get("notes", ""), "llm_timeout"] if part)
            append_progress(f"llm stage: timeout on {row['video_name']}")
        else:
            message = queue.get() if not queue.empty() else {"ok": False, "error": "llm_no_response"}
            if message.get("ok"):
                result = message["result"]
                final_tokens = [str(token).strip().upper() for token in result.get("final_tokens", []) if str(token).strip()]
                final_token_text = " ".join(final_tokens)
                row["llm_status"] = "ok"
                row["llm_backend"] = str(result.get("llm_model", ""))
                row["llm_rewrite_triggered"] = "yes" if final_token_text != row.get("raw_tokens", "") else "no"
                row["final_tokens"] = final_token_text or row.get("raw_tokens", "")
                row["final_sentence"] = str(result.get("natural_text", "")).strip() or NATURAL_SENTENCE_MAP.get(final_token_text, row.get("final_sentence", ""))
                uncertain_segments = result.get("uncertain_segments", [])
                row["uncertain_segments_count"] = str(len(uncertain_segments) if isinstance(uncertain_segments, list) else 0)
                row["final_success"] = "yes" if row["final_tokens"] == str(row["expected_sentence"]).upper() else "no"
                row["needs_manual_review"] = "yes" if (row["final_success"] != "yes" or int(row["uncertain_segments_count"]) > 0) else row["needs_manual_review"]
                row["failure_category"] = "none" if row["final_success"] == "yes" else row["failure_category"]
                append_progress(f"llm stage: processed {row['video_name']} status=ok")
            else:
                row["llm_status"] = "llm_error"
                error_text = str(message.get("error", "unknown_error"))
                row["notes"] = "; ".join(part for part in [row.get("notes", ""), f"llm_error:{error_text}"] if part)
                append_progress(f"llm stage: error on {row['video_name']} -> {error_text}")
        processed += 1
        if should_flush(processed, flush_every):
            progress_store.flush()
    progress_store.flush()
    append_progress("llm stage complete")


def safe_mean(values: list[float]) -> float:
    return fmean(values) if values else 0.0


def build_reports(progress_store: ProgressStore) -> None:
    rows = progress_store.intermediate_rows
    write_csv(SUMMARY_CSV, rows, INTERMEDIATE_FIELDS)

    primary_rows = [row for row in rows if row["eval_mode"] == PRIMARY_MODE]
    success_rows = [row for row in primary_rows if row["final_success"] == "yes"]
    sentence_groups: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in primary_rows:
        sentence_groups[row["expected_sentence"]].append(row)

    sentence_stats = {}
    for sentence, grouped in sentence_groups.items():
        sentence_stats[sentence] = {
            "success": sum(1 for row in grouped if row["final_success"] == "yes"),
            "total": len(grouped),
            "avg_conf": round(safe_mean([float(row["final_decision_confidence"]) for row in grouped]), 4),
        }

    most_stable_sentence = ""
    if sentence_stats:
        most_stable_sentence = max(sentence_stats.items(), key=lambda item: (item[1]["success"], item[1]["avg_conf"]))[0]

    failure_counter = Counter(row["failure_category"] for row in primary_rows if row["failure_category"] != "none")
    llm_problem = any(row.get("llm_status") in {"llm_timeout", "llm_error"} for row in primary_rows)

    if failure_counter.get("vision_model_confusion", 0) > 0:
        main_problem = "vision model confusion on self-recorded videos"
        next_fix = "model"
    elif failure_counter.get("sentence_decoding_issue", 0) > 0:
        main_problem = "sentence decoding instability"
        next_fix = "decoder"
    elif llm_problem:
        main_problem = "LLM timeout / postprocess fragility"
        next_fix = "llm rerank"
    else:
        main_problem = "no blocking issue in the primary smoke/batch path"
        next_fix = "none"

    error_lines = [
        "# Self-recorded error analysis",
        "",
        f"- primary_mode: {PRIMARY_MODE}",
        f"- primary_successes: {len(success_rows)} / {len(primary_rows)}",
        f"- most_stable_sentence: {most_stable_sentence or 'n/a'}",
        f"- main_problem: {main_problem}",
        f"- next_fix: {next_fix}",
        "",
        "## Per-sentence",
        "",
    ]
    for sentence, stats in sorted(sentence_stats.items()):
        error_lines.append(f"- {sentence}: {stats['success']} / {stats['total']} success, avg_conf={stats['avg_conf']}")
    error_lines.extend(["", "## Failure categories", ""])
    if failure_counter:
        for key, count in failure_counter.most_common():
            error_lines.append(f"- {key}: {count}")
    else:
        error_lines.append("- none")
    ERROR_MD.write_text("\n".join(error_lines) + "\n", encoding="utf-8")

    demo_ok = [row["video_name"] for row in primary_rows if row["final_success"] == "yes" and row["needs_manual_review"] == "no"]
    acceptance_lines = [
        "# Self-recorded acceptance report",
        "",
        f"- primary_mode: {PRIMARY_MODE}",
        f"- success_count: {len(success_rows)} / {len(primary_rows)}",
        f"- most_stable_sentence: {most_stable_sentence or 'n/a'}",
        f"- demo_ready_videos: {', '.join(demo_ok) if demo_ok else 'none'}",
        f"- meeting_requirement_3_successful_self_recorded_videos: {'yes' if len(success_rows) >= 3 else 'no'}",
        f"- main_problem: {main_problem}",
        f"- next_fix: {next_fix}",
    ]
    ACCEPTANCE_MD.write_text("\n".join(acceptance_lines) + "\n", encoding="utf-8")

    status = {
        "generated_at": now_text(),
        "primary_mode": PRIMARY_MODE,
        "success_count": len(success_rows),
        "total_primary_videos": len(primary_rows),
        "most_stable_sentence": most_stable_sentence,
        "main_problem": main_problem,
        "next_fix": next_fix,
        "llm_issue_present": llm_problem,
    }
    STATUS_JSON.write_text(json.dumps(status, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def select_inventory_rows(limit: int | None, video_name: str | None) -> list[dict[str, Any]]:
    if not INVENTORY_CSV.is_file():
        run_inventory_stage(limit=None, video_name=None)
    rows = load_inventory()
    if video_name:
        lowered = video_name.lower()
        rows = [row for row in rows if row["video_name"].lower() == lowered or Path(row["video_path"]).stem.lower() == lowered]
    if limit is not None:
        rows = rows[:limit]
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Staged self-recorded demo evaluation runner.")
    parser.add_argument("--stage", choices=["inventory", "smoke", "batch", "compare", "llm", "full"], default="full")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--video", type=str, default=None)
    parser.add_argument("--disable-llm", action="store_true")
    parser.add_argument("--models", type=str, default="fusion,rgb")
    parser.add_argument("--timeout-sec", type=int, default=20)
    parser.add_argument("--flush-every", type=int, default=1)
    parser.add_argument("--cpu-only", action="store_true")
    return parser.parse_args()


def main() -> int:
    ensure_dirs()
    args = parse_args()
    progress_store = ProgressStore()
    requested_models = [token.strip().lower() for token in args.models.split(",") if token.strip()]
    allow_gpu = not args.cpu_only

    if args.stage == "inventory":
        run_inventory_stage(limit=args.limit, video_name=args.video)
        return 0

    if args.stage in {"smoke", "full"}:
        run_inventory_stage(limit=None, video_name=None)
        smoke_rows = select_inventory_rows(limit=1 if args.limit is None else min(args.limit, 1), video_name=args.video)
        if not smoke_rows:
            append_progress("smoke stage: no matching video found")
            return 1
        run_inference_stage(
            stage_name="smoke",
            videos=smoke_rows,
            models=["fusion"],
            decode_mode="constrained_demo",
            flush_every=args.flush_every,
            allow_gpu=allow_gpu,
            progress_store=progress_store,
        )
        build_reports(progress_store)
        if args.stage == "smoke":
            return 0

    if args.stage in {"batch", "full"}:
        run_inventory_stage(limit=None, video_name=None)
        batch_rows = select_inventory_rows(limit=args.limit, video_name=args.video)
        run_inference_stage(
            stage_name="batch",
            videos=batch_rows,
            models=["fusion"],
            decode_mode="constrained_demo",
            flush_every=args.flush_every,
            allow_gpu=allow_gpu,
            progress_store=progress_store,
        )
        build_reports(progress_store)
        if args.stage == "batch":
            return 0

    if args.stage in {"compare", "full"} and "rgb" in requested_models:
        compare_rows = select_inventory_rows(limit=args.limit, video_name=args.video)
        run_inference_stage(
            stage_name="compare",
            videos=compare_rows,
            models=["rgb"],
            decode_mode="constrained_demo",
            flush_every=args.flush_every,
            allow_gpu=allow_gpu,
            progress_store=progress_store,
        )
        build_reports(progress_store)
        if args.stage == "compare":
            return 0

    if args.stage in {"llm", "full"} and not args.disable_llm:
        apply_llm_stage(progress_store, timeout_sec=args.timeout_sec, flush_every=args.flush_every)
        build_reports(progress_store)

    build_reports(progress_store)
    append_progress("run complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
