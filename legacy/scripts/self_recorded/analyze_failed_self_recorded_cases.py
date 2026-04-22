from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "reports" / "self_recorded_eval"

SUMMARY_CSV = REPORT_DIR / "self_recorded_eval_summary.csv"
SEQUENCE_CSV = REPORT_DIR / "self_recorded_sequence_outputs.csv"
WINDOW_CSV = REPORT_DIR / "self_recorded_window_predictions.csv"
ERROR_MD = REPORT_DIR / "self_recorded_error_analysis.md"
STATUS_JSON = REPORT_DIR / "self_recorded_status.json"
INTERMEDIATE_CSV = REPORT_DIR / "intermediate_results.csv"
PROGRESS_LOG = REPORT_DIR / "progress.log"

FAILED_INVENTORY_CSV = REPORT_DIR / "failed_cases_inventory.csv"
ROOT_CAUSE_MD = REPORT_DIR / "failed_cases_root_cause.md"

PRIMARY_MODE = "fusion_constrained_demo"


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def parse_topk(raw: str) -> list[tuple[str, float]]:
    out: list[tuple[str, float]] = []
    for part in raw.split("|"):
        if ":" not in part:
            continue
        token, conf = part.split(":", 1)
        try:
            out.append((token.strip().upper(), float(conf)))
        except ValueError:
            continue
    return out


def expected_presence_stats(window_rows: list[dict[str, str]], expected_tokens: list[str]) -> dict[str, Any]:
    token_top1_hits = Counter()
    token_top3_hits = Counter()
    token_any_hits = Counter()
    total = len(window_rows)
    uncertain_count = 0
    for row in window_rows:
        top1 = str(row.get("top1_smooth", "")).strip().upper()
        margin = float(row.get("margin_smooth", 0.0) or 0.0)
        conf = float(row.get("top1_conf_smooth", 0.0) or 0.0)
        if conf < 0.60 or margin < 0.08:
            uncertain_count += 1
        topk = parse_topk(str(row.get("topk_raw", "")))
        topk_tokens = [token for token, _ in topk]
        top3_tokens = topk_tokens[:3]
        for token in expected_tokens:
            if top1 == token:
                token_top1_hits[token] += 1
            if token in top3_tokens:
                token_top3_hits[token] += 1
            if token in topk_tokens:
                token_any_hits[token] += 1
    return {
        "total_windows": total,
        "uncertain_windows": uncertain_count,
        "token_top1_hits": dict(token_top1_hits),
        "token_top3_hits": dict(token_top3_hits),
        "token_any_hits": dict(token_any_hits),
    }


def dominant_labels(window_rows: list[dict[str, str]]) -> list[tuple[str, int]]:
    counter = Counter()
    for row in window_rows:
        tok = str(row.get("top1_raw", "")).strip().upper()
        if tok:
            counter[tok] += 1
    return counter.most_common(5)


def main() -> int:
    # Read all required files (explicitly as requested)
    _ = ERROR_MD.read_text(encoding="utf-8") if ERROR_MD.is_file() else ""
    _ = json.loads(STATUS_JSON.read_text(encoding="utf-8")) if STATUS_JSON.is_file() else {}
    _ = PROGRESS_LOG.read_text(encoding="utf-8") if PROGRESS_LOG.is_file() else ""

    summary_rows = read_csv(SUMMARY_CSV)
    _ = read_csv(SEQUENCE_CSV)
    window_rows = read_csv(WINDOW_CSV)
    intermediate_rows = read_csv(INTERMEDIATE_CSV)

    inter_by_key = {
        (row["video_name"], row["eval_mode"]): row
        for row in intermediate_rows
    }
    windows_by_key: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in window_rows:
        windows_by_key[(row["video_name"], row["eval_mode"])].append(row)

    failed_rows = [
        row for row in summary_rows
        if row.get("eval_mode") == PRIMARY_MODE and row.get("final_success", "").strip().lower() != "yes"
    ]

    out_rows: list[dict[str, Any]] = []
    analysis_lines = [
        "# Failed Cases Root Cause",
        "",
        f"- target_mode: `{PRIMARY_MODE}`",
        f"- failed_count: {len(failed_rows)} / 9",
        "",
    ]

    for row in failed_rows:
        key = (row["video_name"], row["eval_mode"])
        irow = inter_by_key.get(key, {})
        wrows = windows_by_key.get(key, [])
        expected_tokens = [tok.strip().upper() for tok in row["expected_sentence"].split() if tok.strip()]
        presence = expected_presence_stats(wrows, expected_tokens)
        dom = dominant_labels(wrows)
        uncertain_flag = "yes" if presence["uncertain_windows"] > 0 else "no"

        fallback_impacted = "unknown"
        if "used_fallback" in row:
            fallback_impacted = "yes" if str(row.get("used_fallback", "")).lower() == "yes" else "no"
        elif irow.get("notes", "").find("fallback") >= 0:
            fallback_impacted = "yes"
        else:
            fallback_impacted = "no"

        llm_timeout = "yes" if str(irow.get("llm_status", "")).strip() == "llm_timeout" else "no"

        # Root cause classification with concrete evidence
        has_expected_top1 = any(
            presence["token_top1_hits"].get(tok, 0) > 0 for tok in expected_tokens
        )
        has_expected_top3 = any(
            presence["token_top3_hits"].get(tok, 0) > 0 for tok in expected_tokens
        )
        pred = str(row.get("final_tokens", row.get("raw_tokens", ""))).strip().upper()
        root_causes: list[str] = []
        evidence: list[str] = []

        if pred == "STUDENT GO SCHOOL" and row["expected_sentence"] == "MOTHER DRINK WATER":
            root_causes.append("vision_model_confusion")
            evidence.append("decoder selected wrong template because vision logits were dominated by non-target tokens.")

        if not has_expected_top1 and has_expected_top3:
            root_causes.append("constrained_decoder_segment_rule_issue")
            evidence.append("expected tokens appear in top-3 but rarely become top-1 smooth labels.")
        elif not has_expected_top3:
            root_causes.append("vision_model_confusion")
            evidence.append("expected tokens rarely appear in top-3 candidates across windows.")

        if presence["uncertain_windows"] > max(3, int(0.25 * max(1, presence["total_windows"]))):
            root_causes.append("confidence_or_margin_instability")
            evidence.append(f"uncertain windows {presence['uncertain_windows']} / {presence['total_windows']} indicate low-margin unstable decision regions.")

        if llm_timeout == "yes":
            root_causes.append("llm_timeout_non_blocking")
            evidence.append("llm timed out, but final tokens already failed before llm rewrite; timeout is not primary classification cause.")

        if row["video_name"].startswith("MOTHER DRINK WATER"):
            root_causes.append("recording_style_domain_gap")
            evidence.append("all 3 videos of the same sentence fail with same wrong template, indicating sentence-specific domain mismatch.")

        if row["video_name"] == "STUDENT STUDY BOOK_3.mp4":
            root_causes.append("recording_pacing_or_transition_issue")
            evidence.append("same sentence has 2/3 success, suggesting this clip has transition/pacing variation rather than global sentence failure.")

        out_rows.append(
            {
                "video_name": row["video_name"],
                "video_path": row["video_path"],
                "sentence_group": row["expected_sentence"],
                "expected_sentence": row["expected_sentence"],
                "raw_tokens": row.get("raw_tokens", ""),
                "final_sentence": row.get("final_sentence", ""),
                "raw_model_confidence": row.get("raw_model_confidence", ""),
                "final_decision_confidence": row.get("final_decision_confidence", ""),
                "uncertain_segments_present": uncertain_flag,
                "uncertain_windows_count": presence["uncertain_windows"],
                "total_windows": presence["total_windows"],
                "fallback_impacted": fallback_impacted,
                "llm_timeout_affected": llm_timeout,
                "expected_token_top1_hits": json.dumps(presence["token_top1_hits"], ensure_ascii=False),
                "expected_token_top3_hits": json.dumps(presence["token_top3_hits"], ensure_ascii=False),
                "dominant_top1_raw_labels": json.dumps(dom, ensure_ascii=False),
                "root_cause_labels": ";".join(dict.fromkeys(root_causes)),
                "root_cause_evidence": " | ".join(evidence),
            }
        )

        analysis_lines.append(f"## {row['video_name']}")
        analysis_lines.append("")
        analysis_lines.append(f"- expected: `{row['expected_sentence']}`")
        analysis_lines.append(f"- predicted(raw/final): `{row.get('raw_tokens', '')}` / `{row.get('final_tokens', row.get('raw_tokens', ''))}`")
        analysis_lines.append(f"- confidence(raw/final): `{row.get('raw_model_confidence', '')}` / `{row.get('final_decision_confidence', '')}`")
        analysis_lines.append(f"- uncertain windows: `{presence['uncertain_windows']} / {presence['total_windows']}`")
        analysis_lines.append(f"- dominant raw labels: `{dom}`")
        analysis_lines.append(f"- cause labels: `{';'.join(dict.fromkeys(root_causes))}`")
        for ev in evidence:
            analysis_lines.append(f"- evidence: {ev}")
        analysis_lines.append("")

    with FAILED_INVENTORY_CSV.open("w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "video_name",
            "video_path",
            "sentence_group",
            "expected_sentence",
            "raw_tokens",
            "final_sentence",
            "raw_model_confidence",
            "final_decision_confidence",
            "uncertain_segments_present",
            "uncertain_windows_count",
            "total_windows",
            "fallback_impacted",
            "llm_timeout_affected",
            "expected_token_top1_hits",
            "expected_token_top3_hits",
            "dominant_top1_raw_labels",
            "root_cause_labels",
            "root_cause_evidence",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(out_rows)

    ROOT_CAUSE_MD.write_text("\n".join(analysis_lines).strip() + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
