from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
REPORT_DIR = ROOT / "reports" / "legacy" / "core19"

OVERVIEW_CSV = REPORT_DIR / "core19_fullvideo_landmark_quality_overview.csv"
GLOSS_SUMMARY_CSV = REPORT_DIR / "core19_fullvideo_landmark_gloss_quality_summary.csv"
SUSPICIOUS_GLOSSES_CSV = REPORT_DIR / "core19_fullvideo_suspicious_glosses.csv"
SUSPICIOUS_SAMPLES_CSV = REPORT_DIR / "core19_fullvideo_suspicious_samples.csv"
QUALITY_REPORT_MD = REPORT_DIR / "core19_fullvideo_landmark_quality_report.md"

TRAIN_RESULT = ROOT / "outputs" / "landmarks" / "core19_round1_train_dev_fullvideo" / "manifests" / "core19_train_dev_fullvideo_result_manifest.csv"
VAL_RESULT = ROOT / "outputs" / "landmarks" / "core19_round1_val_fullvideo" / "manifests" / "core19_val_fullvideo_result_manifest.csv"
TEST_RESULT = ROOT / "outputs" / "landmarks" / "core19_round1_test_fullvideo" / "manifests" / "core19_test_fullvideo_result_manifest.csv"

OUT_GLOSS_TIERS = REPORT_DIR / "core19_sequence_readiness_gloss_tiers.csv"
OUT_SAMPLE_TIERS = REPORT_DIR / "core19_sequence_readiness_sample_tiers.csv"
OUT_READY_CANDIDATES = REPORT_DIR / "core19_sequence_ready_manifest_candidates.csv"
OUT_REPORT = REPORT_DIR / "core19_sequence_readiness_report.md"


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def f(row: dict[str, str], key: str) -> float:
    return float(row[key])


def i(row: dict[str, str], key: str) -> int:
    return int(row[key])


def build_result_lookup() -> dict[str, dict[str, str]]:
    rows = load_csv(TRAIN_RESULT) + load_csv(VAL_RESULT) + load_csv(TEST_RESULT)
    return {row["sample_id"]: row for row in rows}


def decide_gloss_tier(row: dict[str, str], suspicious_lookup: dict[str, dict[str, str]]) -> tuple[str, str, str, str]:
    gloss = row["gloss"]
    mean_missing_hand = f(row, "mean_missing_hand_ratio")
    mean_left = f(row, "mean_missing_left_hand_ratio")
    mean_right = f(row, "mean_missing_right_hand_ratio")
    single_hand = i(row, "single_hand_only_count")
    sample_count = i(row, "sample_count")
    suspicious = suspicious_lookup.get(gloss)

    key_risks: list[str] = []
    if suspicious:
        key_risks.append("listed_in_suspicious_glosses")
    if mean_missing_hand >= 0.97:
        key_risks.append("extreme_mean_missing_hand_ratio")
    elif mean_missing_hand >= 0.75:
        key_risks.append("high_mean_missing_hand_ratio")
    if max(mean_left, mean_right) >= 0.9:
        key_risks.append("one_side_often_missing")
    if single_hand > 0:
        key_risks.append(f"single_hand_only_count={single_hand}")
    if "split coverage incomplete" in row["note"]:
        key_risks.append("incomplete_split_coverage")

    evidence_summary = (
        f"samples={sample_count}; split_coverage={row['split_coverage']}; "
        f"mean_missing_hand={row['mean_missing_hand_ratio']}; "
        f"left={row['mean_missing_left_hand_ratio']}; right={row['mean_missing_right_hand_ratio']}; "
        f"single_hand_only={row['single_hand_only_count']}"
    )

    if mean_missing_hand >= 0.97 and (single_hand >= 2 or max(mean_left, mean_right) >= 0.95):
        tier = "holdout_gloss"
        action = "exclude from first sequence export; only reconsider after targeted manual QA"
    elif suspicious or row["risk_level"] in {"high", "medium"}:
        tier = "review_before_sequence"
        action = "manual spot-check before adding this gloss to sequence set"
    else:
        tier = "ready_for_sequence"
        action = "include in low-risk sequence planning"
    return tier, "; ".join(key_risks) if key_risks else "no major detector-side risk", evidence_summary, action


def decide_sample_tier(
    row: dict[str, str],
    result_lookup: dict[str, dict[str, str]],
    gloss_tier_lookup: dict[str, str],
    suspicious_sample_lookup: dict[str, dict[str, str]],
) -> tuple[str, str, str, str]:
    sample_id = row["sample_id"]
    gloss = row["gloss"]
    missing_hand = f(row, "missing_hand_ratio")
    missing_left = f(row, "missing_left_hand_ratio")
    missing_right = f(row, "missing_right_hand_ratio")
    nonempty = f(row, "landmark_nonempty_frame_ratio")
    tags = {tag for tag in row["note_tags"].split(";") if tag}
    suspicious = suspicious_sample_lookup.get(sample_id)
    gloss_tier = gloss_tier_lookup[gloss]

    key_metrics = (
        f"frames={row['frame_count_extracted']}; nonempty={row['landmark_nonempty_frame_ratio']}; "
        f"left_missing={row['missing_left_hand_ratio']}; right_missing={row['missing_right_hand_ratio']}; "
        f"any_missing={row['missing_hand_ratio']}"
    )

    key_risks: list[str] = []
    if gloss_tier == "holdout_gloss":
        key_risks.append("belongs_to_holdout_gloss")
    elif gloss_tier == "review_before_sequence":
        key_risks.append("belongs_to_review_gloss")
    if suspicious:
        key_risks.append("listed_in_suspicious_samples")
    if "single_hand_only" in tags:
        key_risks.append("single_hand_only")
    if "low_landmark_nonempty_ratio" in tags:
        key_risks.append("low_landmark_nonempty_ratio")
    if missing_hand >= 0.98:
        key_risks.append("extreme_missing_hand_ratio")
    elif missing_hand >= 0.85:
        key_risks.append("high_missing_hand_ratio")
    if max(missing_left, missing_right) >= 0.95:
        key_risks.append("one_side_nearly_always_missing")
    if nonempty < 0.98:
        key_risks.append("nonempty_ratio_below_0.98")

    if gloss_tier == "holdout_gloss" or missing_hand >= 0.98 or ("single_hand_only" in tags and missing_hand >= 0.95):
        tier = "holdout_sample"
        action = "exclude from first sequence candidate set"
    elif gloss_tier == "review_before_sequence" or suspicious or missing_hand >= 0.85 or "single_hand_only" in tags:
        tier = "review_before_sequence"
        action = "manual spot-check before sequence export"
    else:
        tier = "ready_for_sequence"
        action = "include in first sequence candidate set"
    return tier, key_metrics, "; ".join(key_risks) if key_risks else "no major detector-side risk", action


def main() -> int:
    overview_rows = load_csv(OVERVIEW_CSV)
    gloss_summary_rows = load_csv(GLOSS_SUMMARY_CSV)
    suspicious_gloss_rows = load_csv(SUSPICIOUS_GLOSSES_CSV)
    suspicious_sample_rows = load_csv(SUSPICIOUS_SAMPLES_CSV)
    result_lookup = build_result_lookup()

    suspicious_gloss_lookup = {row["gloss"]: row for row in suspicious_gloss_rows}
    suspicious_sample_lookup = {row["sample_id"]: row for row in suspicious_sample_rows}

    gloss_tier_rows: list[dict[str, str]] = []
    gloss_tier_lookup: dict[str, str] = {}
    for row in gloss_summary_rows:
        readiness_tier, key_risks, evidence_summary, recommended_action = decide_gloss_tier(row, suspicious_gloss_lookup)
        gloss_tier_lookup[row["gloss"]] = readiness_tier
        gloss_tier_rows.append(
            {
                "gloss": row["gloss"],
                "class_index_19": row["class_index_19"],
                "readiness_tier": readiness_tier,
                "key_risks": key_risks,
                "evidence_summary": evidence_summary,
                "recommended_action": recommended_action,
            }
        )

    sample_tier_rows: list[dict[str, str]] = []
    ready_candidate_rows: list[dict[str, str]] = []
    for row in overview_rows:
        readiness_tier, key_metrics, key_risks, recommended_action = decide_sample_tier(
            row,
            result_lookup,
            gloss_tier_lookup,
            suspicious_sample_lookup,
        )
        sample_tier_rows.append(
            {
                "sample_id": row["sample_id"],
                "gloss": row["gloss"],
                "experiment_split": row["experiment_split"],
                "readiness_tier": readiness_tier,
                "key_metrics": key_metrics,
                "key_risks": key_risks,
                "recommended_action": recommended_action,
            }
        )
        if readiness_tier == "ready_for_sequence":
            result_row = result_lookup[row["sample_id"]]
            ready_candidate_rows.append(
                {
                    "sample_id": row["sample_id"],
                    "gloss": row["gloss"],
                    "class_index_19": row["class_index_19"],
                    "experiment_split": row["experiment_split"],
                    "landmark_output_path": result_row["landmark_output_path"],
                    "frame_count_extracted": row["frame_count_extracted"],
                    "landmark_nonempty_frame_ratio": row["landmark_nonempty_frame_ratio"],
                    "missing_left_hand_ratio": row["missing_left_hand_ratio"],
                    "missing_right_hand_ratio": row["missing_right_hand_ratio"],
                    "missing_hand_ratio": row["missing_hand_ratio"],
                    "note_tags": row["note_tags"],
                }
            )

    write_csv(
        OUT_GLOSS_TIERS,
        ["gloss", "class_index_19", "readiness_tier", "key_risks", "evidence_summary", "recommended_action"],
        gloss_tier_rows,
    )
    write_csv(
        OUT_SAMPLE_TIERS,
        ["sample_id", "gloss", "experiment_split", "readiness_tier", "key_metrics", "key_risks", "recommended_action"],
        sample_tier_rows,
    )
    write_csv(
        OUT_READY_CANDIDATES,
        [
            "sample_id",
            "gloss",
            "class_index_19",
            "experiment_split",
            "landmark_output_path",
            "frame_count_extracted",
            "landmark_nonempty_frame_ratio",
            "missing_left_hand_ratio",
            "missing_right_hand_ratio",
            "missing_hand_ratio",
            "note_tags",
        ],
        ready_candidate_rows,
    )

    gloss_counts = Counter(row["readiness_tier"] for row in gloss_tier_rows)
    sample_counts = Counter(row["readiness_tier"] for row in sample_tier_rows)
    ready_glosses = [row["gloss"] for row in gloss_tier_rows if row["readiness_tier"] == "ready_for_sequence"]
    review_glosses = [row["gloss"] for row in gloss_tier_rows if row["readiness_tier"] == "review_before_sequence"]
    holdout_glosses = [row["gloss"] for row in gloss_tier_rows if row["readiness_tier"] == "holdout_gloss"]
    holdout_samples = [row["sample_id"] for row in sample_tier_rows if row["readiness_tier"] == "holdout_sample"]

    lines = [
        "# Core19 Sequence Readiness Report",
        "",
        "## Gloss-Level Tiers",
        "",
        f"- ready_for_sequence glosses: `{gloss_counts['ready_for_sequence']}`",
        f"- review_before_sequence glosses: `{gloss_counts['review_before_sequence']}`",
        f"- holdout_gloss glosses: `{gloss_counts['holdout_gloss']}`",
        "",
        "## Sample-Level Tiers",
        "",
        f"- ready_for_sequence samples: `{sample_counts['ready_for_sequence']}`",
        f"- review_before_sequence samples: `{sample_counts['review_before_sequence']}`",
        f"- holdout_sample samples: `{sample_counts['holdout_sample']}`",
        "",
        "## Glosses Ready For Sequence",
        "",
        f"- {', '.join(ready_glosses) if ready_glosses else 'none'}",
        "",
        "## Glosses Requiring Review First",
        "",
        f"- {', '.join(review_glosses) if review_glosses else 'none'}",
        "",
        "## Glosses On Hold",
        "",
        f"- {', '.join(holdout_glosses) if holdout_glosses else 'none'}",
        "",
        "## Holdout Samples",
        "",
        f"- count: `{len(holdout_samples)}`",
        "- these are dominated by extreme missing-hand ratios, repeated `single_hand_only`, or belonging to a holdout gloss.",
        "",
        "## Recommendation",
        "",
        f"- first sequence pass should start with `{len(ready_glosses)}` glosses and `{len(ready_candidate_rows)}` low-risk samples.",
        "- recommended workflow: start with the low-risk sequence set, then manually review the flagged glosses/samples before progressive expansion.",
        "- do not mix holdout glosses into the first sequence export.",
        "",
        "## Direct Answers",
        "",
        f"- core19 是否可以開始 sequence 規劃：`{'yes' if ready_candidate_rows else 'no'}`",
        f"- 若 yes，建議先用哪些 gloss：`{', '.join(ready_glosses) if ready_glosses else 'none'}`",
        f"- 哪些 gloss 應延後納入：`{', '.join(review_glosses + holdout_glosses) if (review_glosses or holdout_glosses) else 'none'}`",
        f"- 哪些 sample 應先排除：`{len(holdout_samples)} samples in {OUT_SAMPLE_TIERS.name}`",
        "",
        "## Rule Notes",
        "",
        "- gloss-level holdout is only used when detector-side risk is extreme across most samples.",
        "- sample-level holdout is triggered by extreme missing-hand ratios or by belonging to a holdout gloss.",
        "- review_before_sequence is the default bucket for suspicious-but-not-hopeless cases.",
    ]
    OUT_REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(OUT_GLOSS_TIERS)
    print(OUT_SAMPLE_TIERS)
    print(OUT_READY_CANDIDATES)
    print(OUT_REPORT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
