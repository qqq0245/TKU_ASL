from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
ARTIFACTS = ROOT / "artifacts" / "core9_stage3"

BASELINE_RUN = "s3_011"
PAIR_RUNS = ["s3_016", "s3_017", "s3_018", "s3_019"]
ALL_RUNS = [BASELINE_RUN] + PAIR_RUNS

TARGET_PAIRS = [
    ("LEARN", "WORK"),
    ("WANT", "GO"),
    ("STUDY", "WORK"),
]


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def pass_count(rows: list[dict[str, str]]) -> tuple[int, int]:
    if not rows:
        return 0, 0
    passed = sum(1 for r in rows if r.get("pass_fail") == "pass")
    return passed, len(rows)


def run_result_path(run_id: str) -> Path:
    return ARTIFACTS / f"stage3_run_{run_id}" / "run_result.json"


def metrics_path(run_id: str) -> Path:
    return REPORTS / f"stage3_run_{run_id}_metrics.csv"


def confusion_raw_path(run_id: str) -> Path:
    return REPORTS / f"stage3_run_{run_id}_confusion_matrix_raw.csv"


def legacy_local_eval_path(run_id: str) -> Path:
    return REPORTS / f"stage3_run_{run_id}_local_test_results.csv"


def legacy_full9_eval_path(run_id: str) -> Path:
    return REPORTS / f"stage3_run_{run_id}_full9_eval_results.csv"


def manifest_local_eval_path(run_id: str) -> Path:
    return REPORTS / f"stage3_run_{run_id}_core9_stage3_local_test_video_manifest_results.csv"


def manifest_full9_eval_path(run_id: str) -> Path:
    return REPORTS / f"stage3_run_{run_id}_core9_stage3_full9_eval_manifest_results.csv"


def find_eval_rows(run_id: str) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    local_rows = read_csv(manifest_local_eval_path(run_id))
    full9_rows = read_csv(manifest_full9_eval_path(run_id))
    if not local_rows:
        local_rows = read_csv(legacy_local_eval_path(run_id))
    if not full9_rows:
        full9_rows = read_csv(legacy_full9_eval_path(run_id))
    return local_rows, full9_rows


def parse_run_result(run_id: str) -> dict[str, Any] | None:
    path = run_result_path(run_id)
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def parse_metrics_last_row(run_id: str) -> dict[str, str] | None:
    rows = read_csv(metrics_path(run_id))
    return rows[-1] if rows else None


def parse_confusion_pairs(run_id: str) -> dict[str, int]:
    rows = read_csv(confusion_raw_path(run_id))
    if not rows:
        return {}

    matrix: dict[tuple[str, str], int] = {}
    labels: list[str] = []
    for row in rows:
        true_label = row.get("true_label", "")
        if true_label:
            labels.append(true_label)
            for pred_label, value in row.items():
                if pred_label == "true_label":
                    continue
                if pred_label:
                    try:
                        matrix[(true_label, pred_label)] = int(float(value or 0))
                    except ValueError:
                        matrix[(true_label, pred_label)] = 0

    out: dict[str, int] = {}
    for a, b in TARGET_PAIRS:
        out[f"{a}_as_{b}"] = matrix.get((a, b), 0)
        out[f"{b}_as_{a}"] = matrix.get((b, a), 0)
    return out


def build_summary_row(run_id: str) -> dict[str, Any]:
    result = parse_run_result(run_id)
    local_rows, full9_rows = find_eval_rows(run_id)
    local_passed, local_total = pass_count(local_rows)
    full9_passed, full9_total = pass_count(full9_rows)

    if result is not None:
        mean_val_macro_f1 = result.get("mean_val_macro_f1")
        aggregated_macro_f1 = result.get("aggregated_macro_f1")
        aggregated_accuracy = result.get("aggregated_accuracy")
    else:
        last_metrics = parse_metrics_last_row(run_id)
        if last_metrics is not None:
            mean_val_macro_f1 = None
            aggregated_macro_f1 = last_metrics.get("val_macro_f1")
            aggregated_accuracy = last_metrics.get("val_accuracy")
        else:
            mean_val_macro_f1 = None
            aggregated_macro_f1 = None
            aggregated_accuracy = None

    pair_conf = parse_confusion_pairs(run_id)

    return {
        "run_id": run_id,
        "has_run_result": "yes" if result is not None else "no",
        "mean_val_macro_f1": mean_val_macro_f1,
        "aggregated_macro_f1": aggregated_macro_f1,
        "aggregated_accuracy": aggregated_accuracy,
        "local_passed": local_passed,
        "local_total": local_total,
        "full9_passed": full9_passed,
        "full9_total": full9_total,
        "combined_score": local_passed + full9_passed,
        "LEARN_as_WORK": pair_conf.get("LEARN_as_WORK", ""),
        "WORK_as_LEARN": pair_conf.get("WORK_as_LEARN", ""),
        "WANT_as_GO": pair_conf.get("WANT_as_GO", ""),
        "GO_as_WANT": pair_conf.get("GO_as_WANT", ""),
        "STUDY_as_WORK": pair_conf.get("STUDY_as_WORK", ""),
        "WORK_as_STUDY": pair_conf.get("WORK_as_STUDY", ""),
    }


def fmt_float(value: Any) -> str:
    if value is None or value == "":
        return "n/a"
    try:
        return f"{float(value):.4f}"
    except (TypeError, ValueError):
        return str(value)


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_md(rows: list[dict[str, Any]], path: Path) -> None:
    lines = [
        "# Stage3 Pair-Specific Convergence Comparison",
        "",
        "- baseline_run: `s3_011`",
        "- candidate_runs: `s3_016`, `s3_017`, `s3_018`, `s3_019`",
        "- target_pairs: `LEARN/WORK`, `WANT/GO`, `STUDY/WORK`",
        "",
        "## Run Summary",
        "",
        "| run_id | run_result | mean_val_macro_f1 | agg_macro_f1 | agg_acc | local | full9 | combined |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]

    for r in rows:
        local = f"{r['local_passed']}/{r['local_total']}" if r["local_total"] else "n/a"
        full9 = f"{r['full9_passed']}/{r['full9_total']}" if r["full9_total"] else "n/a"
        lines.append(
            "| "
            + f"{r['run_id']} | {r['has_run_result']} | {fmt_float(r['mean_val_macro_f1'])} | "
            + f"{fmt_float(r['aggregated_macro_f1'])} | {fmt_float(r['aggregated_accuracy'])} | "
            + f"{local} | {full9} | {r['combined_score']} |"
        )

    lines += [
        "",
        "## Target Pair Confusion (Val Raw CM)",
        "",
        "| run_id | LEARN->WORK | WORK->LEARN | WANT->GO | GO->WANT | STUDY->WORK | WORK->STUDY |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]

    for r in rows:
        lines.append(
            "| "
            + f"{r['run_id']} | {r['LEARN_as_WORK']} | {r['WORK_as_LEARN']} | {r['WANT_as_GO']} | "
            + f"{r['GO_as_WANT']} | {r['STUDY_as_WORK']} | {r['WORK_as_STUDY']} |"
        )

    available = [r for r in rows if r["run_id"] in PAIR_RUNS and r["has_run_result"] == "yes" and r["full9_total"] > 0]
    lines += ["", "## Current Best Candidate", ""]
    if not available:
        lines.append("- no completed pair run with eval artifacts yet")
    else:
        best = max(available, key=lambda x: (x["combined_score"], x["full9_passed"]))
        lines.append(
            "- best_by_combined_score: "
            + f"`{best['run_id']}` with combined `{best['combined_score']}` "
            + f"(local `{best['local_passed']}/{best['local_total']}`, full9 `{best['full9_passed']}/{best['full9_total']}`)"
        )

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    rows = [build_summary_row(r) for r in ALL_RUNS]

    csv_out = REPORTS / "stage3_pair_convergence_comparison.csv"
    md_out = REPORTS / "stage3_pair_convergence_comparison.md"
    write_csv(rows, csv_out)
    write_md(rows, md_out)

    print(csv_out)
    print(md_out)


if __name__ == "__main__":
    main()
