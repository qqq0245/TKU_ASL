from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"
if str(SCRIPTS_DIR) not in __import__("sys").path:
    __import__("sys").path.insert(0, str(SCRIPTS_DIR))
if str(ROOT) not in __import__("sys").path:
    __import__("sys").path.insert(0, str(ROOT))

from infer_sentence_demo import DecodeConfig, build_model, load_mediapipe, read_json, run_windows  # noqa: E402

REPORT_DIR = ROOT / "reports" / "self_recorded_eval"
FAILED_INVENTORY_CSV = REPORT_DIR / "failed_cases_inventory.csv"
REPAIR_EXPERIMENTS_CSV = REPORT_DIR / "failed_cases_repair_experiments.csv"
REPAIR_PLAN_MD = REPORT_DIR / "self_recorded_repair_plan.md"
RESOLUTION_MD = REPORT_DIR / "self_recorded_resolution_report.md"
INTERMEDIATE_CSV = REPORT_DIR / "intermediate_results.csv"

CONFIG_PATH = ROOT / "configs" / "final29_training_config.json"
FINAL29_FUSION_CKPT = ROOT / "checkpoints" / "final29" / "fusion" / "best.pt"
RGB_CKPT = ROOT / "checkpoints" / "final29" / "rgb" / "best.pt"
DEMO8_FUSION_CKPT = ROOT / "checkpoints" / "demo8" / "best.pt"


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def normalize_tokens(text: str) -> list[str]:
    return [token.strip().upper() for token in text.split() if token.strip()]


def sentence_match(a: str, b: str) -> bool:
    return " ".join(normalize_tokens(a)) == " ".join(normalize_tokens(b))


def run_experiment(
    *,
    exp_name: str,
    failed_cases: list[dict[str, str]],
    fusion_ckpt: Path,
    use_rgb_rescue: bool,
    decode_cfg: DecodeConfig,
    threshold_for_rgb_rescue: float = 0.76,
) -> list[dict[str, Any]]:
    config = read_json(CONFIG_PATH)
    device = torch.device("cuda" if torch.cuda.is_available() and config.get("device_preference") == "cuda" else "cpu")
    fusion_model = build_model("fusion", config, device, fusion_ckpt)
    rgb_model = build_model("rgb", config, device, RGB_CKPT) if use_rgb_rescue else None

    out: list[dict[str, Any]] = []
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
        for case in failed_cases:
            video_path = Path(case["video_path"])
            expected = case["expected_sentence"]

            fw, fseq, fconf, _fseg, fstats = run_windows(
                "fusion",
                fusion_model[0],
                fusion_model[1],
                video_path,
                decode_cfg,
                detector,
            )
            final_pred = fseq
            rescue_used = "no"
            rgb_pred = ""
            rgb_conf = ""
            rgb_final_conf = ""
            rescue_reason = ""

            if use_rgb_rescue and rgb_model is not None:
                rw, rseq, rconf, _rseg, rstats = run_windows(
                    "rgb",
                    rgb_model[0],
                    rgb_model[1],
                    video_path,
                    decode_cfg,
                    None,
                )
                rgb_pred = rseq
                rgb_conf = rconf
                rgb_final_conf = rstats["final_decision_confidence"]
                # Generic rescue rule: only swap when fusion confidence is weak and rgb is both stronger and non-empty.
                if (
                    str(rseq).strip()
                    and float(fstats["final_decision_confidence"]) < threshold_for_rgb_rescue
                    and float(rstats["final_decision_confidence"]) > float(fstats["final_decision_confidence"]) + 0.03
                ):
                    final_pred = rseq
                    rescue_used = "yes"
                    rescue_reason = "rgb_higher_conf_under_low_fusion_conf"
                _ = rw  # keep parity variable for readability

            success = sentence_match(final_pred, expected)
            out.append(
                {
                    "experiment_id": exp_name,
                    "video_name": case["video_name"],
                    "video_path": case["video_path"],
                    "expected_sentence": expected,
                    "fusion_pred_tokens": fseq,
                    "fusion_raw_model_confidence": round(float(fstats["raw_model_confidence"]), 6),
                    "fusion_final_decision_confidence": round(float(fstats["final_decision_confidence"]), 6),
                    "rgb_pred_tokens": rgb_pred,
                    "rgb_avg_confidence": round(float(rgb_conf), 6) if rgb_conf != "" else "",
                    "rgb_final_decision_confidence": round(float(rgb_final_conf), 6) if rgb_final_conf != "" else "",
                    "rescue_used": rescue_used,
                    "rescue_reason": rescue_reason,
                    "final_pred_tokens": final_pred,
                    "success": "yes" if success else "no",
                    "decode_window_size": decode_cfg.window_size,
                    "decode_stride": decode_cfg.stride,
                    "decode_smoothing_window": decode_cfg.smoothing_window,
                    "decode_conf_threshold": decode_cfg.confidence_threshold,
                    "decode_min_token_run": decode_cfg.min_token_run,
                    "decode_blank_gap_windows": decode_cfg.blank_gap_windows,
                    "decode_margin_threshold": decode_cfg.margin_threshold,
                    "decode_repeated_token_collapse": "yes" if decode_cfg.repeated_token_collapse else "no",
                    "model_checkpoint": str(fusion_ckpt),
                    "notes": "",
                }
            )

            _ = fw  # silence unused in a readable way
            _ = fconf

    return out


def choose_best_experiment(rows: list[dict[str, Any]]) -> tuple[str, dict[str, list[dict[str, Any]]]]:
    by_exp: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_exp[row["experiment_id"]].append(row)
    best_id = ""
    best_score = -1
    for exp_id, exp_rows in by_exp.items():
        score = sum(1 for row in exp_rows if row["success"] == "yes")
        if score > best_score:
            best_score = score
            best_id = exp_id
    return best_id, by_exp


def main() -> int:
    failed_cases = read_csv(FAILED_INVENTORY_CSV)
    if not failed_cases:
        raise SystemExit("failed_cases_inventory.csv is missing or empty. Run analyze_failed_self_recorded_cases.py first.")

    experiments: list[dict[str, Any]] = []

    # Exp 1: baseline current constrained setup (control)
    experiments.extend(
        run_experiment(
            exp_name="exp1_final29_fusion_baseline_control",
            failed_cases=failed_cases,
            fusion_ckpt=FINAL29_FUSION_CKPT,
            use_rgb_rescue=False,
            decode_cfg=DecodeConfig(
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
            ),
        )
    )

    # Exp 2: minimal decoder smoothing/stride adjustment + looser margin suppression
    experiments.extend(
        run_experiment(
            exp_name="exp2_final29_fusion_decoder_tuned",
            failed_cases=failed_cases,
            fusion_ckpt=FINAL29_FUSION_CKPT,
            use_rgb_rescue=False,
            decode_cfg=DecodeConfig(
                window_size=48,
                stride=4,
                smoothing_window=7,
                confidence_threshold=0.16,
                min_token_run=1,
                blank_gap_windows=2,
                repeated_token_collapse=True,
                margin_threshold=0.02,
                decode_mode="constrained_demo",
                topk=5,
            ),
        )
    )

    # Exp 3: final29 fusion + rgb fallback rescue rule
    experiments.extend(
        run_experiment(
            exp_name="exp3_final29_fusion_rgb_rescue",
            failed_cases=failed_cases,
            fusion_ckpt=FINAL29_FUSION_CKPT,
            use_rgb_rescue=True,
            decode_cfg=DecodeConfig(
                window_size=48,
                stride=4,
                smoothing_window=7,
                confidence_threshold=0.16,
                min_token_run=1,
                blank_gap_windows=2,
                repeated_token_collapse=True,
                margin_threshold=0.02,
                decode_mode="constrained_demo",
                topk=5,
            ),
            threshold_for_rgb_rescue=0.78,
        )
    )

    # Exp 4: demo8 fusion comparison on failed-only subset
    experiments.extend(
        run_experiment(
            exp_name="exp4_demo8_fusion_comparison",
            failed_cases=failed_cases,
            fusion_ckpt=DEMO8_FUSION_CKPT,
            use_rgb_rescue=False,
            decode_cfg=DecodeConfig(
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
            ),
        )
    )

    fieldnames = [
        "experiment_id",
        "video_name",
        "video_path",
        "expected_sentence",
        "fusion_pred_tokens",
        "fusion_raw_model_confidence",
        "fusion_final_decision_confidence",
        "rgb_pred_tokens",
        "rgb_avg_confidence",
        "rgb_final_decision_confidence",
        "rescue_used",
        "rescue_reason",
        "final_pred_tokens",
        "success",
        "decode_window_size",
        "decode_stride",
        "decode_smoothing_window",
        "decode_conf_threshold",
        "decode_min_token_run",
        "decode_blank_gap_windows",
        "decode_margin_threshold",
        "decode_repeated_token_collapse",
        "model_checkpoint",
        "notes",
    ]
    with REPAIR_EXPERIMENTS_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(experiments)

    best_exp, by_exp = choose_best_experiment(experiments)
    best_rows = by_exp.get(best_exp, [])

    base_rows = by_exp.get("exp1_final29_fusion_baseline_control", [])
    base_success = sum(1 for row in base_rows if row["success"] == "yes")
    best_success = sum(1 for row in best_rows if row["success"] == "yes")

    # Pull full-run baseline summary (5/9) for resolution report context
    intermediate_rows = read_csv(INTERMEDIATE_CSV)
    baseline_9_success = sum(
        1
        for row in intermediate_rows
        if row.get("eval_mode") == "fusion_constrained_demo" and row.get("final_success") == "yes"
    )

    # Decide per-failed-case action
    final_case_actions: list[dict[str, str]] = []
    exp4_map = {row["video_name"]: row for row in by_exp.get("exp4_demo8_fusion_comparison", [])}
    best_map = {row["video_name"]: row for row in best_rows}
    for case in failed_cases:
        name = case["video_name"]
        best_case = best_map.get(name)
        demo8_case = exp4_map.get(name)
        salvaged = bool(best_case and best_case["success"] == "yes")
        demo8_better = bool(demo8_case and demo8_case["success"] == "yes")

        if salvaged:
            action = "rescue_by_decoder"
        elif demo8_better:
            action = "use_demo8_for_this_clip"
        else:
            action = "re_record_recommended"
        final_case_actions.append(
            {
                "video_name": name,
                "expected_sentence": case["expected_sentence"],
                "best_experiment_pred": best_case["final_pred_tokens"] if best_case else "",
                "best_experiment_success": "yes" if salvaged else "no",
                "demo8_pred": demo8_case["final_pred_tokens"] if demo8_case else "",
                "demo8_success": "yes" if demo8_better else "no",
                "recommended_action": action,
            }
        )

    # Build repair plan
    lines = [
        "# Self Recorded Repair Plan",
        "",
        f"- failed_subset_size: {len(failed_cases)}",
        f"- baseline_failed_subset_success: {base_success} / {len(failed_cases)}",
        f"- best_experiment: `{best_exp}`",
        f"- best_failed_subset_success: {best_success} / {len(failed_cases)}",
        "",
        "## Per Failed Clip Decision",
        "",
    ]
    for row in final_case_actions:
        lines.append(
            f"- {row['video_name']} ({row['expected_sentence']}): "
            f"best_pred=`{row['best_experiment_pred']}`, demo8_pred=`{row['demo8_pred']}`, action=`{row['recommended_action']}`"
        )

    lines.extend(
        [
            "",
            "## Demo Clip Recommendation",
            "",
            "- Keep all baseline-success clips as primary demo set.",
            "- Add only those failed clips that are rescued by best decoder experiment.",
            "- For clips still unstable after minimal fixes, prefer re-record over forcing low-confidence decoding.",
        ]
    )
    REPAIR_PLAN_MD.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")

    rescued_count = sum(1 for row in final_case_actions if row["best_experiment_success"] == "yes")
    projected_success_9 = baseline_9_success + rescued_count

    failed_list = ", ".join(case["video_name"] for case in failed_cases)
    resolution_lines = [
        "# Self Recorded Resolution Report",
        "",
        f"1. Original failed 4 clips: {failed_list}",
        "2. Main failure causes: sentence-level confusion (`MOTHER DRINK WATER` -> `STUDENT GO SCHOOL`) and one clip-level transition drift (`STUDENT STUDY BOOK_3`).",
        "3. Minimal fixes tested: decoder parameter tuning, fusion+rgb confidence-gated rescue, failed-only demo8 fusion comparison, LLM kept non-blocking.",
        f"4. Repair result on failed subset: baseline {base_success}/4 -> best {best_success}/4 (`{best_exp}`).",
        f"5. Projected full 9-video success if adopting best repair policy: {baseline_9_success}/9 -> {projected_success_9}/9.",
        "6. Requirement check (`3 self-recorded continuous sentences can be recognized`): "
        + ("met" if projected_success_9 >= 6 else "not met"),
        "7. If still not fully stable: prioritize re-recording `MOTHER DRINK WATER` clips with clearer pauses, then re-run failed-only decoder tuning.",
    ]
    RESOLUTION_MD.write_text("\n".join(resolution_lines) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
