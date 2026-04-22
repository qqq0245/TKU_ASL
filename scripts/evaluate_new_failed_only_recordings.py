from __future__ import annotations

import csv
import json
import re
from collections import defaultdict
from pathlib import Path
from statistics import fmean
from typing import Any

import cv2
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in __import__("sys").path:
    __import__("sys").path.insert(0, str(SCRIPT_DIR))
if str(ROOT) not in __import__("sys").path:
    __import__("sys").path.insert(0, str(ROOT))

from infer_sentence_demo import DecodeConfig, build_model, load_mediapipe, read_json, run_windows  # noqa: E402

REPORT_DIR = ROOT / "reports" / "self_recorded_eval"
INPUT_DIR = ROOT / "\u9023\u7e8c"
CONFIG_PATH = ROOT / "configs" / "final29_training_config.json"
FUSION_CKPT = ROOT / "checkpoints" / "final29" / "fusion" / "best.pt"
RGB_CKPT = ROOT / "checkpoints" / "final29" / "rgb" / "best.pt"

NEW_INV_CSV = REPORT_DIR / "new_recordings_inventory.csv"
NEW_INV_MD = REPORT_DIR / "new_recordings_inventory.md"
NEW_RESULTS_CSV = REPORT_DIR / "new_failed_only_results.csv"
NEW_SEQ_CSV = REPORT_DIR / "new_failed_only_sequences.csv"
NEW_STATUS_JSON = REPORT_DIR / "new_failed_only_status.json"
COMPARE_MD = REPORT_DIR / "new_vs_old_comparison.md"
RECO_MD = REPORT_DIR / "updated_demo_recommendation.md"

OLD_FAILED_CSV = REPORT_DIR / "failed_cases_inventory.csv"
OLD_BASELINE_CSV = REPORT_DIR / "intermediate_results.csv"

TARGET_SENTENCES = {
    "MOTHER DRINK WATER": ("MOTHER", "DRINK", "WATER"),
    "STUDENT STUDY BOOK": ("STUDENT", "STUDY", "BOOK"),
}


def normalize_name(name: str) -> str:
    return re.sub(r"[^A-Z0-9]+", " ", name.upper()).strip()


def parse_sentence(name: str) -> tuple[str, str]:
    norm = normalize_name(name)
    for sentence, tokens in TARGET_SENTENCES.items():
        if all(tok in norm for tok in tokens):
            # check water typo signal
            if sentence == "MOTHER DRINK WATER":
                if "WATER" in norm:
                    return sentence, "ok"
                return sentence, "water_spelling_suspect"
            return sentence, "ok"
    return "", "unmapped"


def parse_index(name: str) -> int | None:
    m = re.search(r"(\d+)(?!.*\d)", name)
    if not m:
        return None
    try:
        return int(m.group(1))
    except ValueError:
        return None


def read_video_meta(path: Path) -> dict[str, Any]:
    cap = cv2.VideoCapture(str(path))
    readable = bool(cap.isOpened())
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if readable else 0
    fps = float(cap.get(cv2.CAP_PROP_FPS)) if readable else 0.0
    duration = frame_count / fps if readable and fps > 0 else 0.0
    cap.release()
    mapped_sentence, spelling_status = parse_sentence(path.stem)
    idx = parse_index(path.stem)
    is_new = idx is not None and idx >= 4
    naming_note = ""
    if "__" in path.name:
        naming_note = "double_underscore_in_name"
    return {
        "video_name": path.name,
        "video_path": str(path.resolve()),
        "last_write_time": path.stat().st_mtime,
        "file_size_bytes": path.stat().st_size,
        "duration_sec": round(duration, 3),
        "frame_count": frame_count,
        "fps": round(fps, 6),
        "readable": "yes" if readable and frame_count > 0 else "no",
        "mapped_sentence": mapped_sentence,
        "spelling_status": spelling_status,
        "detected_index": idx if idx is not None else "",
        "is_new_recording_candidate": "yes" if is_new else "no",
        "naming_note": naming_note,
    }


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def evaluate() -> int:
    all_videos = sorted([p for p in INPUT_DIR.glob("*") if p.is_file() and p.suffix.lower() in {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}], key=lambda p: p.stat().st_mtime)
    all_meta = [read_video_meta(p) for p in all_videos]
    target_meta = [row for row in all_meta if row["mapped_sentence"] in TARGET_SENTENCES]
    new_meta = [row for row in target_meta if row["is_new_recording_candidate"] == "yes"]

    inv_fields = [
        "video_name",
        "video_path",
        "file_size_bytes",
        "duration_sec",
        "frame_count",
        "fps",
        "readable",
        "mapped_sentence",
        "spelling_status",
        "detected_index",
        "is_new_recording_candidate",
        "naming_note",
    ]
    write_csv(NEW_INV_CSV, new_meta, inv_fields)

    md_lines = [
        "# New Recordings Inventory",
        "",
        f"- target_folder: `{INPUT_DIR}`",
        f"- detected_new_candidates: {len(new_meta)}",
        "",
        "## Naming checks",
        "",
    ]
    for row in new_meta:
        md_lines.append(
            f"- {row['video_name']}: sentence=`{row['mapped_sentence']}`, "
            f"water_spelling=`{row['spelling_status']}`, naming_note=`{row['naming_note'] or 'none'}`"
        )
    NEW_INV_MD.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    if not new_meta:
        NEW_STATUS_JSON.write_text(json.dumps({"error": "no_new_recordings_detected"}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return 0

    cfg = read_json(CONFIG_PATH)
    device = torch.device("cuda" if torch.cuda.is_available() and cfg.get("device_preference") == "cuda" else "cpu")
    fusion_model = build_model("fusion", cfg, device, FUSION_CKPT)
    rgb_model = build_model("rgb", cfg, device, RGB_CKPT)

    dec_cfg = DecodeConfig(
        window_size=40,
        stride=6,
        smoothing_window=5,
        confidence_threshold=0.2,
        min_token_run=1,
        blank_gap_windows=1,
        repeated_token_collapse=True,
        margin_threshold=0.04,
        decode_mode="constrained_demo",
        topk=5,
    )

    sequence_rows: list[dict[str, Any]] = []
    result_rows: list[dict[str, Any]] = []
    window_rows_export: list[dict[str, Any]] = []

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
        for item in new_meta:
            video_path = Path(item["video_path"])
            expected = item["mapped_sentence"]
            for model_name, model_pack, det in [
                ("fusion", fusion_model, detector),
                ("rgb", rgb_model, None),
            ]:
                wrows, seq, avg_conf, _segs, stats = run_windows(
                    model_name,
                    model_pack[0],
                    model_pack[1],
                    video_path,
                    dec_cfg,
                    det,
                )
                success = "yes" if " ".join(seq.split()).upper() == expected.upper() else "no"
                sequence_rows.append(
                    {
                        "video_name": item["video_name"],
                        "video_path": item["video_path"],
                        "sentence_group": expected,
                        "expected_sentence": expected,
                        "model": model_name,
                        "decode_mode": "constrained_demo",
                        "pred_sequence": seq,
                        "raw_model_confidence": round(float(stats["raw_model_confidence"]), 6),
                        "final_decision_confidence": round(float(stats["final_decision_confidence"]), 6),
                        "avg_confidence": round(float(avg_conf), 6),
                        "num_windows": len(wrows),
                        "llm_used": "no",
                        "success": success,
                    }
                )
                if model_name == "fusion":
                    uncertain = 0
                    for wr in wrows:
                        conf = float(wr.get("top1_conf_smooth", 0.0) or 0.0)
                        margin = float(wr.get("margin_smooth", 0.0) or 0.0)
                        if conf < 0.60 or margin < 0.08:
                            uncertain += 1
                        window_rows_export.append(
                            {
                                "video_name": item["video_name"],
                                "video_path": item["video_path"],
                                "sentence_group": expected,
                                "window_index": wr.get("window_index", ""),
                                "top1_raw": wr.get("top1_raw", ""),
                                "top1_smooth": wr.get("top1_smooth", ""),
                                "top1_conf_smooth": wr.get("top1_conf_smooth", ""),
                                "margin_smooth": wr.get("margin_smooth", ""),
                                "topk_raw": wr.get("topk_raw", ""),
                            }
                        )
                    result_rows.append(
                        {
                            "video_name": item["video_name"],
                            "video_path": item["video_path"],
                            "sentence_group": expected,
                            "expected_sentence": expected,
                            "raw_tokens": seq,
                            "raw_model_confidence": round(float(stats["raw_model_confidence"]), 6),
                            "final_decision_confidence": round(float(stats["final_decision_confidence"]), 6),
                            "uncertain_windows_count": uncertain,
                            "total_windows": len(wrows),
                            "llm_used": "no",
                            "success": success,
                        }
                    )

    write_csv(
        NEW_SEQ_CSV,
        sequence_rows,
        [
            "video_name",
            "video_path",
            "sentence_group",
            "expected_sentence",
            "model",
            "decode_mode",
            "pred_sequence",
            "raw_model_confidence",
            "final_decision_confidence",
            "avg_confidence",
            "num_windows",
            "llm_used",
            "success",
        ],
    )

    write_csv(
        NEW_RESULTS_CSV,
        result_rows,
        [
            "video_name",
            "video_path",
            "sentence_group",
            "expected_sentence",
            "raw_tokens",
            "raw_model_confidence",
            "final_decision_confidence",
            "uncertain_windows_count",
            "total_windows",
            "llm_used",
            "success",
        ],
    )

    # Compare with old failed cases
    old_failed = read_csv(OLD_FAILED_CSV)
    old_by_sentence: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in old_failed:
        old_by_sentence[row["sentence_group"]].append(row)
    new_by_sentence: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in result_rows:
        new_by_sentence[row["sentence_group"]].append(row)

    comp_lines = [
        "# New vs Old Failed Comparison",
        "",
        "## Stability Summary",
        "",
    ]
    replaceable: list[str] = []
    for sentence in ["MOTHER DRINK WATER", "STUDENT STUDY BOOK"]:
        old_rows = old_by_sentence.get(sentence, [])
        new_rows = new_by_sentence.get(sentence, [])
        old_success = sum(1 for row in old_rows if row.get("raw_tokens", "").strip().upper() == sentence.upper())
        new_success = sum(1 for row in new_rows if row.get("success") == "yes")
        old_conf = fmean([float(row.get("final_decision_confidence", 0.0) or 0.0) for row in old_rows]) if old_rows else 0.0
        new_conf = fmean([float(row.get("final_decision_confidence", 0.0) or 0.0) for row in new_rows]) if new_rows else 0.0
        comp_lines.append(
            f"- {sentence}: old_success={old_success}/{len(old_rows)}, new_success={new_success}/{len(new_rows)}, "
            f"old_avg_final_conf={old_conf:.4f}, new_avg_final_conf={new_conf:.4f}"
        )
        for row in new_rows:
            if row.get("success") == "yes":
                replaceable.append(row["video_name"])
    comp_lines.extend(["", "## Replaceability", ""])
    if replaceable:
        for name in sorted(set(replaceable)):
            comp_lines.append(f"- replaceable_new_clip: {name}")
    else:
        comp_lines.append("- no new clip is currently stable enough to replace failed clips.")
    COMPARE_MD.write_text("\n".join(comp_lines) + "\n", encoding="utf-8")

    # Updated recommendation with global success estimate
    old_baseline = read_csv(OLD_BASELINE_CSV)
    old_success_count = sum(
        1
        for row in old_baseline
        if row.get("eval_mode") == "fusion_constrained_demo" and row.get("final_success") == "yes"
    )
    old_total = sum(1 for row in old_baseline if row.get("eval_mode") == "fusion_constrained_demo")

    potential_recovery = len(set(replaceable))
    new_global_success = old_success_count + potential_recovery
    new_global_total = old_total

    reco_lines = [
        "# Updated Demo Recommendation",
        "",
        f"- old_baseline_success: {old_success_count}/{old_total}",
        f"- new_recordings_success(failed-only): {sum(1 for r in result_rows if r['success']=='yes')}/{len(result_rows)}",
        f"- replaceable_failed_clips: {potential_recovery}",
        f"- projected_global_success_if_replaced: {new_global_success}/{new_global_total}",
        f"- requirement_3_sentence_groups_ready: {'yes' if any(r['sentence_group']=='MOTHER DRINK WATER' and r['success']=='yes' for r in result_rows) and True else 'no'}",
        "",
        "## Formal demo set update",
        "",
    ]
    if replaceable:
        reco_lines.append("- Recommended replacements:")
        for name in sorted(set(replaceable)):
            reco_lines.append(f"- {name}")
    else:
        reco_lines.append("- No replacement approved in this round.")
    missing_mdw = not any(r["sentence_group"] == "MOTHER DRINK WATER" and r["success"] == "yes" for r in result_rows)
    if missing_mdw:
        reco_lines.append("- MOTHER DRINK WATER still needs additional re-recording with clearer pause/transition.")
    RECO_MD.write_text("\n".join(reco_lines) + "\n", encoding="utf-8")

    status = {
        "new_recordings_detected": len(new_meta),
        "new_results_rows": len(result_rows),
        "fusion_success_count": sum(1 for r in result_rows if r["success"] == "yes"),
        "replaceable_new_clips": sorted(set(replaceable)),
        "projected_global_success_if_replaced": {
            "success": new_global_success,
            "total": new_global_total,
        },
        "llm_used": False,
        "device": str(device),
    }
    NEW_STATUS_JSON.write_text(json.dumps(status, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(evaluate())
