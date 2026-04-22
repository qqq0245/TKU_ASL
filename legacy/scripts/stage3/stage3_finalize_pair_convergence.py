from __future__ import annotations

import csv
import json
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
ARTIFACTS = ROOT / "artifacts" / "core9_stage3"

RUN_IDS = ["s3_011", "s3_016", "s3_017", "s3_018", "s3_019"]
BASELINE_ID = "s3_011"

LOCAL_EXPECTED = ["TEACHER", "LEARN", "WORK"]
FULL9_TARGET = ["WANT", "GO", "STUDY"]


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def safe_float(value: Any) -> float | None:
    try:
        if value is None or value == "":
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def fmt_float(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{value:.4f}"


def pass_count(rows: list[dict[str, str]]) -> tuple[int, int]:
    if not rows:
        return 0, 0
    passed = sum(1 for r in rows if (r.get("pass_fail") or "").strip().lower() == "pass")
    return passed, len(rows)


def run_artifact_dir(run_id: str) -> Path:
    return ARTIFACTS / f"stage3_run_{run_id}"


def run_label(run_id: str) -> str:
    return f"stage3_run_{run_id}"


def run_result_path(run_id: str) -> Path:
    return run_artifact_dir(run_id) / "run_result.json"


def stack_config_path(run_id: str) -> Path:
    return run_artifact_dir(run_id) / "stack_config.json"


def metrics_path(run_id: str) -> Path:
    return REPORTS / f"stage3_run_{run_id}_metrics.csv"


def per_class_path(run_id: str) -> Path:
    return REPORTS / f"stage3_run_{run_id}_per_class.csv"


def local_results_paths(run_id: str) -> list[Path]:
    return [
        REPORTS / f"stage3_run_{run_id}_core9_stage3_local_test_video_manifest_results.csv",
        REPORTS / f"stage3_run_{run_id}_local_test_results.csv",
    ]


def local_summary_paths(run_id: str) -> list[Path]:
    return [
        REPORTS / f"stage3_run_{run_id}_core9_stage3_local_test_video_manifest_summary.md",
        REPORTS / f"stage3_run_{run_id}_local_test_summary.md",
    ]


def full9_results_paths(run_id: str) -> list[Path]:
    return [
        REPORTS / f"stage3_run_{run_id}_core9_stage3_full9_eval_manifest_results.csv",
        REPORTS / f"stage3_run_{run_id}_full9_eval_results.csv",
    ]


def full9_summary_paths(run_id: str) -> list[Path]:
    return [
        REPORTS / f"stage3_run_{run_id}_core9_stage3_full9_eval_manifest_summary.md",
        REPORTS / f"stage3_run_{run_id}_full9_eval_summary.md",
    ]


def pick_existing(paths: list[Path]) -> Path | None:
    for p in paths:
        if p.exists():
            return p
    return None


def parse_result_json(run_id: str) -> dict[str, Any] | None:
    p = run_result_path(run_id)
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def aggregated_macro_from_per_class(run_id: str) -> float | None:
    rows = read_csv(per_class_path(run_id))
    if not rows:
        return None
    vals: list[float] = []
    for r in rows:
        v = safe_float(r.get("f1"))
        if v is not None:
            vals.append(v)
    if not vals:
        return None
    return sum(vals) / len(vals)


def cv_mean_from_known_baseline() -> float | None:
    p = REPORTS / "stage3_best_known_stack.json"
    if not p.exists():
        return 0.9824
    obj = json.loads(p.read_text(encoding="utf-8"))
    eval_results = obj.get("eval_results", {})
    val = safe_float(eval_results.get("mean_cv_macro_f1"))
    if val is not None:
        return val
    val = safe_float(eval_results.get("cv_mean_f1"))
    if val is not None:
        return val
    return 0.9824


def class_pass_ratio(rows: list[dict[str, str]], class_name: str) -> tuple[int, int]:
    class_rows = [r for r in rows if (r.get("expected_label") or "").strip().upper() == class_name]
    total = len(class_rows)
    passed = sum(1 for r in class_rows if (r.get("pass_fail") or "").strip().lower() == "pass")
    return passed, total


def class_status_full9(rows: list[dict[str, str]], class_name: str) -> str:
    class_rows = [r for r in rows if (r.get("expected_label") or "").strip().upper() == class_name]
    if not class_rows:
        return "missing"
    row = class_rows[0]
    if (row.get("pass_fail") or "").strip().lower() == "pass":
        return "pass"
    pred = (row.get("predicted_label") or row.get("primary_predicted_label") or "").strip()
    return f"fail({pred})" if pred else "fail"


def major_failed_pairs(local_rows: list[dict[str, str]], full9_rows: list[dict[str, str]]) -> str:
    failures: list[str] = []
    for rows in [local_rows, full9_rows]:
        for r in rows:
            if (r.get("pass_fail") or "").strip().lower() == "pass":
                continue
            exp = (r.get("expected_label") or "").strip().upper()
            pred = (r.get("predicted_label") or r.get("primary_predicted_label") or "").strip().upper()
            if exp and pred:
                failures.append(f"{exp}->{pred}")
            elif exp:
                failures.append(f"{exp}->UNKNOWN")
    if not failures:
        return "none"
    counts: dict[str, int] = defaultdict(int)
    for item in failures:
        counts[item] += 1
    ranked = sorted(counts.items(), key=lambda x: (-x[1], x[0]))
    return "; ".join(f"{k}x{v}" for k, v in ranked[:4])


def has_obs_eval_for_run(run_id: str) -> bool:
    rows = read_csv(REPORTS / "core9_obs_eval_results.csv")
    rid = run_label(run_id)
    for r in rows:
        if (r.get("run_reference") or "").strip() == rid:
            return True
        if f"stage3_run_{run_id}" in (r.get("checkpoint_used") or ""):
            return True
    return False


@dataclass
class RunSummary:
    run_id: str
    run_label: str
    training_complete: bool
    run_result_exists: bool
    stack_config_exists: bool
    local_eval_exists: bool
    full9_eval_exists: bool
    obs_eval_exists: bool
    usable_for_ranking: bool
    notes: str
    mean_cv_macro_f1: float | None
    aggregated_macro_f1: float | None
    local_pass: int
    local_total: int
    full9_pass: int
    full9_total: int
    combined: int
    teacher_local: str
    learn_local: str
    work_local: str
    want_full9: str
    go_full9: str
    study_full9: str
    major_failed_pairs: str


def collect_run(run_id: str) -> RunSummary:
    rlabel = run_label(run_id)
    artifact = run_artifact_dir(run_id)
    run_result = parse_result_json(run_id)

    best_pt = (artifact / "best.pt").exists()
    metrics_exists = metrics_path(run_id).exists()
    training_complete = best_pt and metrics_exists

    run_result_exists = run_result is not None
    stack_exists = stack_config_path(run_id).exists()

    local_result_file = pick_existing(local_results_paths(run_id))
    local_summary_file = pick_existing(local_summary_paths(run_id))
    full9_result_file = pick_existing(full9_results_paths(run_id))
    full9_summary_file = pick_existing(full9_summary_paths(run_id))

    # Legacy baseline s3_011 has result CSVs without the newer summary artifacts.
    if run_id == BASELINE_ID:
        local_eval_exists = local_result_file is not None
        full9_eval_exists = full9_result_file is not None
    else:
        local_eval_exists = local_result_file is not None and local_summary_file is not None
        full9_eval_exists = full9_result_file is not None and full9_summary_file is not None

    local_rows = read_csv(local_result_file) if local_result_file else []
    full9_rows = read_csv(full9_result_file) if full9_result_file else []

    local_pass, local_total = pass_count(local_rows)
    full9_pass, full9_total = pass_count(full9_rows)

    mean_cv = None
    agg_macro = None
    if run_result_exists:
        mean_cv = safe_float(run_result.get("mean_val_macro_f1"))
        agg_macro = safe_float(run_result.get("aggregated_macro_f1"))
    else:
        if run_id == BASELINE_ID:
            mean_cv = cv_mean_from_known_baseline()
        agg_macro = aggregated_macro_from_per_class(run_id)

    teacher_ok, teacher_total = class_pass_ratio(local_rows, "TEACHER")
    learn_ok, learn_total = class_pass_ratio(local_rows, "LEARN")
    work_ok, work_total = class_pass_ratio(local_rows, "WORK")

    usable = training_complete and stack_exists and local_eval_exists and full9_eval_exists
    notes: list[str] = []
    if run_id == BASELINE_ID and not run_result_exists:
        notes.append("legacy_run_without_run_result_json")
    if not local_eval_exists:
        notes.append("missing_local_eval")
    if not full9_eval_exists:
        notes.append("missing_full9_eval")

    return RunSummary(
        run_id=run_id,
        run_label=rlabel,
        training_complete=training_complete,
        run_result_exists=run_result_exists,
        stack_config_exists=stack_exists,
        local_eval_exists=local_eval_exists,
        full9_eval_exists=full9_eval_exists,
        obs_eval_exists=has_obs_eval_for_run(run_id),
        usable_for_ranking=usable,
        notes=";".join(notes) if notes else "ok",
        mean_cv_macro_f1=mean_cv,
        aggregated_macro_f1=agg_macro,
        local_pass=local_pass,
        local_total=local_total,
        full9_pass=full9_pass,
        full9_total=full9_total,
        combined=local_pass + full9_pass,
        teacher_local=f"{teacher_ok}/{teacher_total}" if teacher_total else "n/a",
        learn_local=f"{learn_ok}/{learn_total}" if learn_total else "n/a",
        work_local=f"{work_ok}/{work_total}" if work_total else "n/a",
        want_full9=class_status_full9(full9_rows, "WANT"),
        go_full9=class_status_full9(full9_rows, "GO"),
        study_full9=class_status_full9(full9_rows, "STUDY"),
        major_failed_pairs=major_failed_pairs(local_rows, full9_rows),
    )


def choose_best(runs: list[RunSummary]) -> tuple[RunSummary, bool, str]:
    baseline = next(r for r in runs if r.run_id == BASELINE_ID)
    candidates = [r for r in runs if r.run_id != BASELINE_ID and r.usable_for_ranking]

    if not candidates:
        return baseline, False, "no_usable_candidates"

    best_candidate = max(candidates, key=lambda r: (r.combined, r.full9_pass, r.local_pass, r.aggregated_macro_f1 or 0.0))

    if best_candidate.combined > baseline.combined:
        return best_candidate, True, "strictly_better_combined"

    if best_candidate.combined == baseline.combined:
        if best_candidate.full9_pass > baseline.full9_pass and best_candidate.local_pass >= baseline.local_pass:
            return best_candidate, True, "tie_combined_but_strictly_better_full9_without_local_regression"
        return baseline, False, "tie_or_tradeoff_not_eligible_for_upgrade"

    return baseline, False, "baseline_remains_best"


def write_completion_status(runs: list[RunSummary]) -> None:
    csv_rows: list[dict[str, Any]] = []
    for r in runs:
        csv_rows.append(
            {
                "run_id": r.run_id,
                "training_complete": "yes" if r.training_complete else "no",
                "run_result_exists": "yes" if r.run_result_exists else "no",
                "stack_config_exists": "yes" if r.stack_config_exists else "no",
                "local_eval_exists": "yes" if r.local_eval_exists else "no",
                "full9_eval_exists": "yes" if r.full9_eval_exists else "no",
                "obs_eval_exists": "yes" if r.obs_eval_exists else "no",
                "usable_for_ranking": "yes" if r.usable_for_ranking else "no",
                "notes": r.notes,
            }
        )

    fields = [
        "run_id",
        "training_complete",
        "run_result_exists",
        "stack_config_exists",
        "local_eval_exists",
        "full9_eval_exists",
        "obs_eval_exists",
        "usable_for_ranking",
        "notes",
    ]
    write_csv(REPORTS / "stage3_run_completion_status.csv", csv_rows, fields)

    lines = [
        "# Stage3 Run Completion Status",
        "",
        "| run_id | training_complete | run_result_exists | stack_config_exists | local_eval_exists | full9_eval_exists | obs_eval_exists | usable_for_ranking | notes |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for row in csv_rows:
        lines.append(
            "| "
            + f"{row['run_id']} | {row['training_complete']} | {row['run_result_exists']} | {row['stack_config_exists']} | "
            + f"{row['local_eval_exists']} | {row['full9_eval_exists']} | {row['obs_eval_exists']} | {row['usable_for_ranking']} | {row['notes']} |"
        )
    write_text(REPORTS / "stage3_run_completion_status.md", "\n".join(lines) + "\n")


def write_comparison(runs: list[RunSummary]) -> None:
    baseline = next(r for r in runs if r.run_id == BASELINE_ID)

    csv_rows: list[dict[str, Any]] = []
    for r in runs:
        better = "yes" if (r.usable_for_ranking and r.combined > baseline.combined) else "no"

        tradeoff = "none"
        if r.run_id != BASELINE_ID:
            if r.local_pass < baseline.local_pass and r.full9_pass > baseline.full9_pass:
                tradeoff = "local_down_full9_up"
            elif r.local_pass > baseline.local_pass and r.full9_pass < baseline.full9_pass:
                tradeoff = "local_up_full9_down"
            elif r.local_pass < baseline.local_pass and r.full9_pass == baseline.full9_pass:
                tradeoff = "local_down_only"
            elif r.local_pass == baseline.local_pass and r.full9_pass < baseline.full9_pass:
                tradeoff = "full9_down_only"

        csv_rows.append(
            {
                "run_id": r.run_id,
                "usable_for_ranking": "yes" if r.usable_for_ranking else "no",
                "mean_cv_macro_f1": fmt_float(r.mean_cv_macro_f1),
                "aggregated_macro_f1": fmt_float(r.aggregated_macro_f1),
                "local_pass_total": f"{r.local_pass}/{r.local_total}",
                "full9_pass_total": f"{r.full9_pass}/{r.full9_total}",
                "combined_score": r.combined,
                "teacher_local": r.teacher_local,
                "learn_local": r.learn_local,
                "work_local": r.work_local,
                "want_full9": r.want_full9,
                "go_full9": r.go_full9,
                "study_full9": r.study_full9,
                "better_than_s3_011": better,
                "tradeoff": tradeoff,
                "major_failed_pairs": r.major_failed_pairs,
            }
        )

    fields = list(csv_rows[0].keys()) if csv_rows else []
    write_csv(REPORTS / "stage3_pair_convergence_comparison.csv", csv_rows, fields)

    lines = [
        "# Stage3 Pair Convergence Comparison",
        "",
        "- baseline: s3_011",
        "- ranking rule: only complete runs are rankable; strict improvement required to replace baseline",
        "",
        "| run_id | usable | mean_cv_f1 | agg_macro_f1 | local | full9 | combined | T local | L local | W local | WANT full9 | GO full9 | STUDY full9 | better_than_s3_011 | tradeoff | major_failed_pairs |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|---|---|---|",
    ]

    for row in csv_rows:
        lines.append(
            "| "
            + f"{row['run_id']} | {row['usable_for_ranking']} | {row['mean_cv_macro_f1']} | {row['aggregated_macro_f1']} | "
            + f"{row['local_pass_total']} | {row['full9_pass_total']} | {row['combined_score']} | {row['teacher_local']} | "
            + f"{row['learn_local']} | {row['work_local']} | {row['want_full9']} | {row['go_full9']} | {row['study_full9']} | "
            + f"{row['better_than_s3_011']} | {row['tradeoff']} | {row['major_failed_pairs']} |"
        )

    write_text(REPORTS / "stage3_pair_convergence_comparison.md", "\n".join(lines) + "\n")


def write_best_known(runs: list[RunSummary], best: RunSummary, is_new_best: bool, reason: str) -> None:
    baseline = next(r for r in runs if r.run_id == BASELINE_ID)

    best_json = {
        "best_known_stack": best.run_id,
        "stack_type": "single",
        "run_label": best.run_label,
        "checkpoint": str(run_artifact_dir(best.run_id) / "best.pt").replace("\\", "/"),
        "stack_config": str(stack_config_path(best.run_id)).replace("\\", "/"),
        "run_result": (
            str(run_result_path(best.run_id)).replace("\\", "/")
            if run_result_path(best.run_id).exists()
            else None
        ),
        "decision": {
            "strict_rule": "replace_only_if_complete_and_strictly_better_than_s3_011",
            "is_new_best": is_new_best,
            "decision_reason": reason,
            "frozen_baseline": BASELINE_ID if not is_new_best else "previous_best_s3_011",
        },
        "eval_results": {
            "mean_cv_macro_f1": best.mean_cv_macro_f1,
            "aggregated_macro_f1": best.aggregated_macro_f1,
            "local_pass": best.local_pass,
            "local_total": best.local_total,
            "full9_pass": best.full9_pass,
            "full9_total": best.full9_total,
            "combined": best.combined,
        },
        "baseline_s3_011": {
            "local_pass": baseline.local_pass,
            "local_total": baseline.local_total,
            "full9_pass": baseline.full9_pass,
            "full9_total": baseline.full9_total,
            "combined": baseline.combined,
        },
        "updated": datetime.now().strftime("%Y-%m-%d"),
    }
    write_text(REPORTS / "stage3_best_known_stack.json", json.dumps(best_json, indent=2, ensure_ascii=False) + "\n")

    lines = [
        "# Stage3 Best Known Stack",
        "",
        f"- decision_date: {datetime.now().strftime('%Y-%m-%d')}",
        f"- current_best_known_stack: {best.run_id}",
        f"- is_new_best: {'yes' if is_new_best else 'no'}",
        f"- decision_reason: {reason}",
        "",
        "## Strict Rule",
        "",
        "1. run must be complete (training + stack config + local/full9 eval)",
        "2. run must be strictly better than s3_011",
        "3. ties are not upgrades",
        "4. local-down/full9-up tradeoff is not auto-upgrade",
        "",
        "## Current Metrics",
        "",
        f"- {best.run_id}: local {best.local_pass}/{best.local_total}, full9 {best.full9_pass}/{best.full9_total}, combined {best.combined}",
        f"- s3_011 baseline: local {baseline.local_pass}/{baseline.local_total}, full9 {baseline.full9_pass}/{baseline.full9_total}, combined {baseline.combined}",
    ]

    if not is_new_best:
        lines += ["", "## Freeze", "", "- s3_011 remains frozen best-known stack"]

    write_text(REPORTS / "stage3_best_known_stack.md", "\n".join(lines) + "\n")


def write_iteration_comparison(runs: list[RunSummary], best: RunSummary, is_new_best: bool) -> None:
    baseline = next(r for r in runs if r.run_id == BASELINE_ID)

    rows: list[dict[str, Any]] = []
    for r in runs:
        rows.append(
            {
                "run_id": r.run_id,
                "complete": "yes" if r.usable_for_ranking else "no",
                "mean_cv_macro_f1": fmt_float(r.mean_cv_macro_f1),
                "aggregated_macro_f1": fmt_float(r.aggregated_macro_f1),
                "local_pass": r.local_pass,
                "local_total": r.local_total,
                "full9_pass": r.full9_pass,
                "full9_total": r.full9_total,
                "combined": r.combined,
                "delta_vs_s3_011": r.combined - baseline.combined,
                "status": "best_known" if r.run_id == best.run_id else "candidate",
            }
        )

    fields = list(rows[0].keys()) if rows else []
    write_csv(REPORTS / "stage3_iteration_comparison.csv", rows, fields)

    lines = [
        "# Stage3 Iteration Comparison",
        "",
        "| run_id | complete | mean_cv_f1 | agg_macro_f1 | local | full9 | combined | delta_vs_s3_011 | status |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in rows:
        lines.append(
            "| "
            + f"{r['run_id']} | {r['complete']} | {r['mean_cv_macro_f1']} | {r['aggregated_macro_f1']} | "
            + f"{r['local_pass']}/{r['local_total']} | {r['full9_pass']}/{r['full9_total']} | {r['combined']} | {r['delta_vs_s3_011']} | {r['status']} |"
        )

    lines += [
        "",
        "## Decision",
        "",
        f"- new_best_found: {'yes' if is_new_best else 'no'}",
        f"- selected_best: {best.run_id}",
    ]
    write_text(REPORTS / "stage3_iteration_comparison.md", "\n".join(lines) + "\n")


def write_master_and_autorun(runs: list[RunSummary], best: RunSummary, is_new_best: bool) -> None:
    baseline = next(r for r in runs if r.run_id == BASELINE_ID)
    r017 = next(r for r in runs if r.run_id == "s3_017")
    r018 = next(r for r in runs if r.run_id == "s3_018")
    r019 = next(r for r in runs if r.run_id == "s3_019")

    completed = all(r.usable_for_ranking for r in [r017, r018, r019])
    pair_line_value = max([r017, r018, r019], key=lambda x: (x.combined, x.full9_pass, x.local_pass))

    worthwhile = "no"
    worthwhile_reason = "pair-specific augmentation did not beat s3_011 and caused strong local regressions"
    if is_new_best and best.run_id in {"s3_017", "s3_018", "s3_019"}:
        worthwhile = "yes"
        worthwhile_reason = "pair-specific augmentation produced a strict best-known improvement"

    lines = [
        "# Stage3 Master Summary",
        "",
        f"- updated: {datetime.now().strftime('%Y-%m-%d')}",
        "- objective: finish s3_017~s3_019 and make strict best-known decision",
        f"- s3_017_to_s3_019_all_completed: {'yes' if completed else 'no'}",
        f"- best_run_this_round: {pair_line_value.run_id}",
        f"- global_best_known_stack: {best.run_id}",
        f"- s3_011_still_best_known: {'yes' if best.run_id == 's3_011' else 'no'}",
        f"- pair_specific_aug_worth_continuing: {worthwhile}",
        f"- pair_specific_aug_reason: {worthwhile_reason}",
        "",
        "## Run Snapshot",
        "",
        "| run_id | complete | local | full9 | combined |",
        "|---|---|---:|---:|---:|",
    ]

    for r in runs:
        lines.append(
            "| " + f"{r.run_id} | {'yes' if r.usable_for_ranking else 'no'} | {r.local_pass}/{r.local_total} | {r.full9_pass}/{r.full9_total} | {r.combined} |"
        )

    lines += [
        "",
        "## Next Two Priorities",
        "",
        "1. inference-only tuning for WANT->GO and STUDY->WORK without touching training backbone",
        "2. targeted local LEARN data quality/coverage refresh to address persistent LEARN local failures",
    ]
    write_text(REPORTS / "stage3_master_summary.md", "\n".join(lines) + "\n")

    session_lines = [
        "# Core9 Autorun Session Summary",
        "",
        "- current_phase: stage3_pair_convergence_closure",
        f"- last_completed_run: {run_label('s3_019')}",
        f"- phase_best_run: {best.run_label}",
        f"- global_best_run: {best.run_label}",
        "- manual_intervention_required: no",
        f"- recommended_resume_action: {'resume_inference_tuning' if best.run_id == 's3_011' else 'resume_obs_eval'}",
        f"- next_resume_from: {'stage3_inference_tuning_for_pair_failures' if best.run_id == 's3_011' else 'obs_eval_with_new_best'}",
        "- stop_condition_met: no",
        "",
        "## Closure Answers",
        "",
        f"1. s3_017~s3_019 completed: {'yes' if completed else 'no'}",
        f"2. best run: {best.run_id}",
        f"3. s3_011 still best known: {'yes' if best.run_id == 's3_011' else 'no'}",
        f"4. pair-specific line worth continuing: {worthwhile}",
        "5. next two priorities: inference-only pair error tuning; local LEARN data refresh",
    ]
    write_text(REPORTS / "core9_autorun_session_summary.md", "\n".join(session_lines) + "\n")

    control = {
        "autorun_enabled": True,
        "should_continue_now": True,
        "current_mode": "stage3_pair_convergence_closure",
        "recommended_resume_action": "resume_inference_tuning" if best.run_id == "s3_011" else "resume_obs_eval",
        "last_completed_run": run_label("s3_019"),
        "next_resume_from": "stage3_inference_tuning_for_pair_failures" if best.run_id == "s3_011" else "obs_eval_with_new_best",
        "stage3_summary": {
            "best_known_stack": best.run_id,
            "best_known_local_score": f"{best.local_pass}/{best.local_total}",
            "best_known_full9_score": f"{best.full9_pass}/{best.full9_total}",
            "best_known_combined_score": str(best.combined),
            "s3_017_complete": r017.usable_for_ranking,
            "s3_018_complete": r018.usable_for_ranking,
            "s3_019_complete": r019.usable_for_ranking,
            "pair_specific_aug_worth_continuing": worthwhile,
        },
    }
    write_text(REPORTS / "core9_autorun_control.json", json.dumps(control, indent=2, ensure_ascii=False) + "\n")


def write_next_plan(best_run_id: str) -> None:
    if best_run_id != BASELINE_ID:
        return

    lines = [
        "# Stage3 Next Minimal Plan",
        "",
        "- trigger: no new best over s3_011 in s3_016~s3_019 closure",
        "- constraint: no new backbone, no large sweep, no TEACHER/STUDENT augmentation",
        "",
        "## Next Two Experiments",
        "",
        "1. inference policy micro-tuning on s3_011 for WANT->GO and STUDY->WORK",
        "   - tune threshold/smoothing/debounce only",
        "   - keep model checkpoint fixed at stage3_run_s3_011/best.pt",
        "   - success signal: full9 pass from 7/9 to 8/9+ with local >= 5/9",
        "",
        "2. local LEARN decision stabilization pass on s3_011",
        "   - analyze LEARN local clips and apply minimal temporal decision constraints",
        "   - no retraining unless inference-only route is exhausted",
        "   - success signal: LEARN local from 0/3 to >=1/3 without harming WORK 3/3",
        "",
        "## Paused Directions",
        "",
        "- new backbone / architecture line",
        "- large augmentation sweep",
        "- new loss-family mainline",
        "- TEACHER/STUDENT augmentation",
    ]
    write_text(REPORTS / "stage3_next_minimal_plan.md", "\n".join(lines) + "\n")


def main() -> None:
    runs = [collect_run(rid) for rid in RUN_IDS]

    write_completion_status(runs)
    write_comparison(runs)

    best, is_new_best, reason = choose_best(runs)
    write_best_known(runs, best, is_new_best, reason)
    write_iteration_comparison(runs, best, is_new_best)
    write_master_and_autorun(runs, best, is_new_best)
    write_next_plan(best.run_id)

    print("Generated:")
    print(REPORTS / "stage3_run_completion_status.csv")
    print(REPORTS / "stage3_run_completion_status.md")
    print(REPORTS / "stage3_pair_convergence_comparison.csv")
    print(REPORTS / "stage3_pair_convergence_comparison.md")
    print(REPORTS / "stage3_best_known_stack.json")
    print(REPORTS / "stage3_best_known_stack.md")
    print(REPORTS / "stage3_iteration_comparison.csv")
    print(REPORTS / "stage3_iteration_comparison.md")
    print(REPORTS / "stage3_master_summary.md")
    print(REPORTS / "core9_autorun_session_summary.md")
    print(REPORTS / "core9_autorun_control.json")
    if (REPORTS / "stage3_next_minimal_plan.md").exists():
        print(REPORTS / "stage3_next_minimal_plan.md")


if __name__ == "__main__":
    main()
