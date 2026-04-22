from __future__ import annotations

import csv
import statistics
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
REPORT_DIR = ROOT / "reports" / "legacy" / "core19"
TRAIN_RESULT = ROOT / "outputs" / "landmarks" / "core19_round1_train_dev_fullvideo" / "manifests" / "core19_train_dev_fullvideo_result_manifest.csv"
VAL_RESULT = ROOT / "outputs" / "landmarks" / "core19_round1_val_fullvideo" / "manifests" / "core19_val_fullvideo_result_manifest.csv"
TEST_RESULT = ROOT / "outputs" / "landmarks" / "core19_round1_test_fullvideo" / "manifests" / "core19_test_fullvideo_result_manifest.csv"
TRAIN_INPUT = REPORT_DIR / "core19_round1_train_dev_fullvideo_only_manifest.csv"
VAL_INPUT = REPORT_DIR / "core19_round1_val_fullvideo_only_manifest.csv"
TEST_INPUT = REPORT_DIR / "core19_round1_test_fullvideo_only_manifest.csv"

OUT_OVERVIEW = REPORT_DIR / "core19_fullvideo_landmark_quality_overview.csv"
OUT_GLOSS_SUMMARY = REPORT_DIR / "core19_fullvideo_landmark_gloss_quality_summary.csv"
OUT_SUSPICIOUS_GLOSSES = REPORT_DIR / "core19_fullvideo_suspicious_glosses.csv"
OUT_SUSPICIOUS_SAMPLES = REPORT_DIR / "core19_fullvideo_suspicious_samples.csv"
OUT_REPORT = REPORT_DIR / "core19_fullvideo_landmark_quality_report.md"


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def as_float(row: dict[str, str], key: str) -> float:
    return float(row[key])


def as_int(row: dict[str, str], key: str) -> int:
    return int(row[key])


def load_joined_rows() -> list[dict[str, str]]:
    result_rows = load_csv(TRAIN_RESULT) + load_csv(VAL_RESULT) + load_csv(TEST_RESULT)
    input_rows = load_csv(TRAIN_INPUT) + load_csv(VAL_INPUT) + load_csv(TEST_INPUT)
    input_lookup = {row["sample_id"]: row for row in input_rows}
    out: list[dict[str, str]] = []
    for row in result_rows:
        src = input_lookup.get(row["sample_id"], {})
        merged = dict(row)
        merged["source_group"] = src.get("source_group", "unavailable")
        merged["confidence_tier"] = src.get("confidence_tier", "unavailable")
        merged["source"] = src.get("source", "unavailable")
        out.append(merged)
    return out


def split_coverage(rows: list[dict[str, str]]) -> str:
    counts = Counter(row["experiment_split"] for row in rows)
    return ";".join(f"{split}:{counts[split]}" for split in ["train_dev", "val", "test"] if counts[split] > 0)


def note_tag_set(row: dict[str, str]) -> set[str]:
    return {tag for tag in row["note_tags"].split(";") if tag}


def mean(values: list[float]) -> float:
    return statistics.mean(values) if values else 0.0


def median(values: list[float]) -> float:
    return statistics.median(values) if values else 0.0


def gloss_risk(rows: list[dict[str, str]]) -> tuple[str, str]:
    mean_missing_hand = mean([as_float(r, "missing_hand_ratio") for r in rows])
    mean_missing_left = mean([as_float(r, "missing_left_hand_ratio") for r in rows])
    mean_missing_right = mean([as_float(r, "missing_right_hand_ratio") for r in rows])
    single_hand_only_count = sum(1 for r in rows if "single_hand_only" in note_tag_set(r))
    low_nonempty_count = sum(1 for r in rows if "low_landmark_nonempty_ratio" in note_tag_set(r))
    coverage_count = len({r["experiment_split"] for r in rows})
    reasons: list[str] = []
    if mean_missing_hand >= 0.85 or single_hand_only_count >= max(2, len(rows) * 0.5):
        risk = "high"
    elif mean_missing_hand >= 0.65 or max(mean_missing_left, mean_missing_right) >= 0.8 or coverage_count < 2:
        risk = "medium"
    else:
        risk = "low"

    if mean_missing_hand >= 0.85:
        reasons.append("very high mean_missing_hand_ratio")
    elif mean_missing_hand >= 0.65:
        reasons.append("elevated mean_missing_hand_ratio")
    if max(mean_missing_left, mean_missing_right) >= 0.9:
        reasons.append("one side often missing")
    if single_hand_only_count:
        reasons.append(f"single_hand_only={single_hand_only_count}")
    if low_nonempty_count:
        reasons.append(f"low_landmark_nonempty_ratio={low_nonempty_count}")
    if coverage_count < 3:
        reasons.append("split coverage incomplete")
    return risk, "; ".join(reasons) if reasons else "no major landmark risk"


def build_overview(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    for row in rows:
        out.append(
            {
                "sample_id": row["sample_id"],
                "gloss": row["gloss"],
                "class_index_19": row["class_index_19"],
                "experiment_split": row["experiment_split"],
                "source_group": row["source_group"],
                "frame_count_extracted": row["frame_count_extracted"],
                "decoded_frame_ratio": row["decoded_frame_ratio"],
                "landmark_nonempty_frame_ratio": row["landmark_nonempty_frame_ratio"],
                "missing_left_hand_ratio": row["missing_left_hand_ratio"],
                "missing_right_hand_ratio": row["missing_right_hand_ratio"],
                "missing_hand_ratio": row["missing_hand_ratio"],
                "note_tags": row["note_tags"],
            }
        )
    return out


def build_gloss_summary(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    grouped: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[(row["gloss"], row["class_index_19"])].append(row)

    out: list[dict[str, str]] = []
    for (gloss, class_index), items in sorted(grouped.items(), key=lambda item: int(item[0][1])):
        frame_counts = [as_int(r, "frame_count_extracted") for r in items]
        lefts = [as_float(r, "missing_left_hand_ratio") for r in items]
        rights = [as_float(r, "missing_right_hand_ratio") for r in items]
        hands = [as_float(r, "missing_hand_ratio") for r in items]
        risk_level, note = gloss_risk(items)
        out.append(
            {
                "gloss": gloss,
                "class_index_19": class_index,
                "sample_count": str(len(items)),
                "split_coverage": split_coverage(items),
                "mean_frame_count_extracted": f"{mean(frame_counts):.2f}",
                "median_frame_count_extracted": f"{median(frame_counts):.2f}",
                "mean_missing_left_hand_ratio": f"{mean(lefts):.4f}",
                "mean_missing_right_hand_ratio": f"{mean(rights):.4f}",
                "mean_missing_hand_ratio": f"{mean(hands):.4f}",
                "single_hand_only_count": str(sum(1 for r in items if "single_hand_only" in note_tag_set(r))),
                "low_landmark_nonempty_ratio_count": str(sum(1 for r in items if "low_landmark_nonempty_ratio" in note_tag_set(r))),
                "risk_level": risk_level,
                "note": note,
            }
        )
    return out


def build_suspicious_glosses(gloss_summary: list[dict[str, str]]) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    ranked = sorted(
        gloss_summary,
        key=lambda row: (
            {"high": 0, "medium": 1, "low": 2}[row["risk_level"]],
            -float(row["mean_missing_hand_ratio"]),
            -int(row["single_hand_only_count"]),
            row["gloss"],
        ),
    )
    for row in ranked:
        if row["risk_level"] == "low":
            continue
        reason_parts = []
        if float(row["mean_missing_hand_ratio"]) >= 0.85:
            reason_parts.append("very high missing hand ratio")
        elif float(row["mean_missing_hand_ratio"]) >= 0.65:
            reason_parts.append("high missing hand ratio")
        if int(row["single_hand_only_count"]) > 0:
            reason_parts.append("single_hand_only repeated")
        if "split coverage incomplete" in row["note"]:
            reason_parts.append("limited split coverage")
        reason = "; ".join(reason_parts) if reason_parts else row["risk_level"]
        suggested_action = "manual visual QA before sequence stage" if row["risk_level"] == "high" else "prioritize spot-check review"
        out.append(
            {
                "gloss": row["gloss"],
                "reason": reason,
                "evidence_summary": (
                    f"samples={row['sample_count']}; split_coverage={row['split_coverage']}; "
                    f"mean_missing_hand={row['mean_missing_hand_ratio']}; single_hand_only={row['single_hand_only_count']}"
                ),
                "suggested_action": suggested_action,
            }
        )
    return out


def build_suspicious_samples(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    suspicious: dict[str, dict[str, str]] = {}

    def add(row: dict[str, str], reason: str, suggested_action: str) -> None:
        key_metrics = (
            f"frames={row['frame_count_extracted']}; nonempty={row['landmark_nonempty_frame_ratio']}; "
            f"left_missing={row['missing_left_hand_ratio']}; right_missing={row['missing_right_hand_ratio']}; "
            f"any_missing={row['missing_hand_ratio']}; tags={row['note_tags'] or 'none'}"
        )
        existing = suspicious.get(row["sample_id"])
        if existing:
            if reason not in existing["reason"]:
                existing["reason"] += f"; {reason}"
            return
        suspicious[row["sample_id"]] = {
            "sample_id": row["sample_id"],
            "gloss": row["gloss"],
            "experiment_split": row["experiment_split"],
            "landmark_output_path": row["landmark_output_path"],
            "reason": reason,
            "key_metrics": key_metrics,
            "suggested_action": suggested_action,
        }

    top_missing = sorted(rows, key=lambda r: (-as_float(r, "missing_hand_ratio"), r["sample_id"]))[:15]
    for row in top_missing:
        add(row, "top_missing_hand_ratio", "manual replay; confirm hands are actually absent vs detector miss")

    for row in rows:
        tags = note_tag_set(row)
        if "single_hand_only" in tags:
            add(row, "single_hand_only", "manual replay; confirm one-handed sign vs detector missing one hand")
        if "low_landmark_nonempty_ratio" in tags:
            add(row, "low_landmark_nonempty_ratio", "manual replay; verify body/hand visibility and framing")

    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[row["gloss"]].append(row)
    for gloss, items in grouped.items():
        if len(items) < 3:
            continue
        values = [as_float(r, "missing_hand_ratio") for r in items]
        if max(values) - min(values) < 0.35:
            continue
        worst = max(items, key=lambda r: as_float(r, "missing_hand_ratio"))
        add(worst, "gloss_internal_quality_gap", "compare against cleaner sample from same gloss before sequence export")

    return sorted(
        suspicious.values(),
        key=lambda row: (
            0 if "top_missing_hand_ratio" in row["reason"] else 1,
            row["gloss"],
            row["sample_id"],
        ),
    )


def build_report(rows: list[dict[str, str]], gloss_summary: list[dict[str, str]], suspicious_glosses: list[dict[str, str]], suspicious_samples: list[dict[str, str]]) -> None:
    total = len(rows)
    mean_nonempty = mean([as_float(r, "landmark_nonempty_frame_ratio") for r in rows])
    mean_missing_hand = mean([as_float(r, "missing_hand_ratio") for r in rows])
    tag_counts = Counter(tag for row in rows for tag in note_tag_set(row))
    high_risk = [row for row in gloss_summary if row["risk_level"] == "high"]
    medium_risk = [row for row in gloss_summary if row["risk_level"] == "medium"]

    weak_gloss_lines = []
    for row in sorted(gloss_summary, key=lambda r: ({"high": 0, "medium": 1, "low": 2}[r["risk_level"]], -float(r["mean_missing_hand_ratio"]), r["gloss"]))[:6]:
        weak_gloss_lines.append(
            f"- {row['gloss']}: risk={row['risk_level']}; mean_missing_hand={row['mean_missing_hand_ratio']}; "
            f"left={row['mean_missing_left_hand_ratio']}; right={row['mean_missing_right_hand_ratio']}; note={row['note']}"
        )

    common_issue_lines = [
        f"- note tag counts: `{dict(sorted(tag_counts.items()))}`",
        "- most visible problems are detector-side hand absence, single-hand-only outputs, and side imbalance, not model-classification failures.",
    ]

    acceptable_risk_lines = [
        "- occasional `possible_handedness_swap` without severe missing-hand ratios is acceptable for sequence planning, but should stay flagged.",
        "- moderate one-side missing on inherently one-handed or body-anchored signs can be tolerated if the overall nonempty ratio stays high.",
    ]
    blocking_lines = [
        "- repeated `single_hand_only` on a gloss across multiple splits can distort sequence normalization and should be reviewed before final export.",
        "- very high `missing_hand_ratio` samples are likely detector-quality issues and can contaminate sequence statistics if left unchecked.",
        "- strong intra-gloss quality variance suggests some clips should be held out or manually verified before sequence packaging.",
    ]

    lines = [
        "# Core19 Fullvideo Landmark Quality Report",
        "",
        "## Overall Quality",
        "",
        f"- total fullvideo-only landmark samples reviewed: `{total}`",
        f"- mean landmark_nonempty_frame_ratio: `{mean_nonempty:.4f}`",
        f"- mean missing_hand_ratio: `{mean_missing_hand:.4f}`",
        f"- high-risk gloss count: `{len(high_risk)}`",
        f"- medium-risk gloss count: `{len(medium_risk)}`",
        "",
        "## Weakest Glosses",
        "",
    ]
    lines.extend(weak_gloss_lines if weak_gloss_lines else ["- none"])
    lines.extend(["", "## Most Common Problems", ""])
    lines.extend(common_issue_lines)
    lines.extend(["", "## Acceptable Risks", ""])
    lines.extend(acceptable_risk_lines)
    lines.extend(["", "## Issues Likely To Affect Sequence Stage", ""])
    lines.extend(blocking_lines)
    lines.extend(["", "## Suspicious Glosses To Review First", ""])
    if suspicious_glosses:
        for row in suspicious_glosses[:8]:
            lines.append(f"- {row['gloss']}: {row['reason']} | {row['evidence_summary']} | action={row['suggested_action']}")
    else:
        lines.append("- none")
    lines.extend(["", "## Suspicious Samples To Review First", ""])
    if suspicious_samples:
        for row in suspicious_samples[:12]:
            lines.append(f"- {row['sample_id']} ({row['gloss']}, {row['experiment_split']}): {row['reason']} | {row['key_metrics']}")
    else:
        lines.append("- none")
    lines.extend(
        [
            "",
            "## Direct Answers",
            "",
            f"- 目前 fullvideo-only landmark 品質是否足以進入 sequence 規劃：`{'yes, with targeted QA on suspicious glosses/samples first' if high_risk or suspicious_samples else 'yes'}`",
            f"- 是否需要先人工抽查部分可疑 gloss / 樣本：`{'yes' if suspicious_glosses or suspicious_samples else 'no'}`",
            f"- 哪些 gloss 應在 sequence 前先列為風險類別：`{', '.join(row['gloss'] for row in high_risk) if high_risk else 'none'}`",
        ]
    )
    OUT_REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    rows = load_joined_rows()
    overview_rows = build_overview(rows)
    gloss_summary = build_gloss_summary(rows)
    suspicious_glosses = build_suspicious_glosses(gloss_summary)
    suspicious_samples = build_suspicious_samples(rows)

    write_csv(
        OUT_OVERVIEW,
        [
            "sample_id",
            "gloss",
            "class_index_19",
            "experiment_split",
            "source_group",
            "frame_count_extracted",
            "decoded_frame_ratio",
            "landmark_nonempty_frame_ratio",
            "missing_left_hand_ratio",
            "missing_right_hand_ratio",
            "missing_hand_ratio",
            "note_tags",
        ],
        overview_rows,
    )
    write_csv(
        OUT_GLOSS_SUMMARY,
        [
            "gloss",
            "class_index_19",
            "sample_count",
            "split_coverage",
            "mean_frame_count_extracted",
            "median_frame_count_extracted",
            "mean_missing_left_hand_ratio",
            "mean_missing_right_hand_ratio",
            "mean_missing_hand_ratio",
            "single_hand_only_count",
            "low_landmark_nonempty_ratio_count",
            "risk_level",
            "note",
        ],
        gloss_summary,
    )
    write_csv(
        OUT_SUSPICIOUS_GLOSSES,
        ["gloss", "reason", "evidence_summary", "suggested_action"],
        suspicious_glosses,
    )
    write_csv(
        OUT_SUSPICIOUS_SAMPLES,
        ["sample_id", "gloss", "experiment_split", "landmark_output_path", "reason", "key_metrics", "suggested_action"],
        suspicious_samples,
    )
    build_report(rows, gloss_summary, suspicious_glosses, suspicious_samples)
    print(OUT_OVERVIEW)
    print(OUT_GLOSS_SUMMARY)
    print(OUT_SUSPICIOUS_GLOSSES)
    print(OUT_SUSPICIOUS_SAMPLES)
    print(OUT_REPORT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
