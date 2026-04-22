import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
INSTANCE_STATUS = ROOT / "datasets" / "wlasl" / "raw" / "final30" / "logs" / "wlasl_final30_instance_status.csv"
WLASL_REPORT_DIR = ROOT / "reports" / "legacy" / "wlasl"
REPORT_DIR = ROOT / "reports" / "legacy" / "borderline9"
RISK_STATS = WLASL_REPORT_DIR / "wlasl_final30_download_stats.csv"

SAMPLES_CSV = REPORT_DIR / "borderline_9_manual_review_samples.csv"
SHEET_CSV = REPORT_DIR / "borderline_9_manual_review_sheet.csv"
RISK_CSV = REPORT_DIR / "borderline_9_risk_summary.csv"
REC_MD = REPORT_DIR / "borderline_9_keep_backup_drop_recommendation.md"

BORDERLINE_GLOSSES = [
    "FATHER",
    "FRIEND",
    "EAT",
    "HELP",
    "HOME",
    "FOOD",
    "CAR",
    "PLEASE",
    "SORRY",
]

CONFUSION_HINTS = {
    "FATHER": "high",
    "FRIEND": "medium",
    "EAT": "high",
    "HELP": "medium",
    "HOME": "medium",
    "FOOD": "medium",
    "CAR": "medium",
    "PLEASE": "high",
    "SORRY": "high",
}

PROVISIONAL_DECISIONS = {
    "FATHER": ("backup", "valid_count only 9 and likely confusion with MOTHER; usable but not ideal for first showcase"),
    "FRIEND": ("backup", "valid_count only 9 and source diversity is moderate; safer as secondary vocabulary"),
    "EAT": ("backup", "valid_count only 9 and likely confusion with DRINK; keep as reserve, not main demo focus"),
    "HELP": ("backup", "valid_count only 9 and known failures are high; usable but stability risk remains"),
    "HOME": ("backup", "valid_count only 9 and known failures are high; can stay in vocabulary but not main showcase"),
    "FOOD": ("drop", "valid_count only 8; weaker than alternatives and not worth first-demo risk"),
    "CAR": ("drop", "valid_count only 8; weaker than CHAIR and other object words already available"),
    "PLEASE": ("drop", "valid_count only 8 and likely confusion with SORRY; high risk for first demo"),
    "SORRY": ("drop", "valid_count only 8 and likely confusion with PLEASE; high risk for first demo"),
}


def read_csv(path: Path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows, fieldnames):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def select_diverse_samples(rows, target=10):
    remaining = list(rows)
    selected = []
    seen_sources = set()
    seen_signers = set()
    seen_splits = set()

    while remaining and len(selected) < min(target, len(rows)):
        best = None
        best_score = None
        for row in remaining:
            score = (
                1 if row["source"] not in seen_sources else 0,
                1 if row["signer_id"] not in seen_signers else 0,
                1 if row["split"] not in seen_splits else 0,
                int(row["decoded_frames"] or "0"),
            )
            if best_score is None or score > best_score:
                best = row
                best_score = score
        selected.append(best)
        seen_sources.add(best["source"])
        seen_signers.add(best["signer_id"])
        seen_splits.add(best["split"])
        remaining.remove(best)

    return selected


def estimate_risk(valid_count, signer_diversity, source_diversity, known_failure_count, confusion_risk):
    if valid_count <= 8 or known_failure_count >= valid_count or confusion_risk == "high":
        if valid_count <= 8 or (confusion_risk == "high" and valid_count <= 9):
            return "high"
    if valid_count <= 9 or signer_diversity <= 6 or source_diversity <= 4:
        return "medium"
    return "low"


def main():
    instance_rows = read_csv(INSTANCE_STATUS)
    stat_rows = {row["requested_gloss"]: row for row in read_csv(RISK_STATS)}

    filtered = [
        row
        for row in instance_rows
        if row["requested_gloss"] in BORDERLINE_GLOSSES and row["validation_status"] == "valid"
    ]

    grouped = {}
    for row in filtered:
        grouped.setdefault(row["requested_gloss"], []).append(row)

    sample_rows = []
    sheet_rows = []
    risk_rows = []

    for gloss in BORDERLINE_GLOSSES:
        rows = grouped.get(gloss, [])
        selected = select_diverse_samples(rows, target=10)
        for row in selected:
            base = {
                "gloss": row["requested_gloss"],
                "video_id": row["video_id"],
                "instance_id": "unavailable",
                "signer_id": row["signer_id"],
                "split": row["split"],
                "source": row["source"],
                "url": row["url"],
                "local_path": row["clip_local_path"],
                "frame_start": row["frame_start"],
                "frame_end": row["frame_end"],
                "file_size_bytes": row["file_size_bytes"],
                "basic_status": row["validation_status"],
            }
            sample_rows.append(base)
            sheet = dict(base)
            sheet.update(
                {
                    "sign_correct": "",
                    "framing_ok": "",
                    "motion_complete": "",
                    "quality_ok": "",
                    "confusion_risk": "",
                    "reviewer_note": "",
                }
            )
            sheet_rows.append(sheet)

        stat = stat_rows[gloss]
        valid_count = int(stat["valid_count"])
        sampled_count = len(selected)
        signer_diversity = len({row["signer_id"] for row in rows})
        source_diversity = len({row["source"] for row in rows})
        known_failure_count = int(stat["missing_count"])
        confusion_risk = CONFUSION_HINTS[gloss]
        estimated_risk = estimate_risk(
            valid_count=valid_count,
            signer_diversity=signer_diversity,
            source_diversity=source_diversity,
            known_failure_count=known_failure_count,
            confusion_risk=confusion_risk,
        )
        risk_rows.append(
            {
                "gloss": gloss,
                "valid_sample_count": str(valid_count),
                "sampled_count": str(sampled_count),
                "signer_diversity": str(signer_diversity),
                "source_diversity": str(source_diversity),
                "known_failure_count": str(known_failure_count),
                "estimated_risk": estimated_risk,
                "auto_notes": auto_note(gloss, valid_count, signer_diversity, source_diversity, known_failure_count, confusion_risk),
            }
        )

    write_csv(
        SAMPLES_CSV,
        sample_rows,
        [
            "gloss",
            "video_id",
            "instance_id",
            "signer_id",
            "split",
            "source",
            "url",
            "local_path",
            "frame_start",
            "frame_end",
            "file_size_bytes",
            "basic_status",
        ],
    )
    write_csv(
        SHEET_CSV,
        sheet_rows,
        [
            "gloss",
            "video_id",
            "instance_id",
            "signer_id",
            "split",
            "source",
            "url",
            "local_path",
            "frame_start",
            "frame_end",
            "file_size_bytes",
            "basic_status",
            "sign_correct",
            "framing_ok",
            "motion_complete",
            "quality_ok",
            "confusion_risk",
            "reviewer_note",
        ],
    )
    write_csv(
        RISK_CSV,
        risk_rows,
        [
            "gloss",
            "valid_sample_count",
            "sampled_count",
            "signer_diversity",
            "source_diversity",
            "known_failure_count",
            "estimated_risk",
            "auto_notes",
        ],
    )

    REC_MD.write_text(render_recommendation_md(risk_rows), encoding="utf-8")
    print(SAMPLES_CSV)
    print(SHEET_CSV)
    print(RISK_CSV)
    print(REC_MD)


def auto_note(gloss, valid_count, signer_diversity, source_diversity, known_failure_count, confusion_risk):
    return (
        f"valid={valid_count}; signers={signer_diversity}; sources={source_diversity}; "
        f"known_failures={known_failure_count}; confusion_hint={confusion_risk}"
    )


def render_recommendation_md(risk_rows):
    lines = [
        "# Borderline 9 Keep / Backup / Drop Recommendation",
        "",
        "## Summary",
        "",
        "- This document is based on auto-available information only.",
        "- Manual fields in `borderline_9_manual_review_sheet.csv` are still blank and must be reviewed by a human.",
        "- Decisions below are provisional first-demo recommendations, not post-review final judgments.",
        "",
        "## Keep / Backup / Drop Rule",
        "",
        "- `keep`: valid sample pool is stable enough and expected confusion risk is acceptable for a first demo.",
        "- `backup`: usable, but sample count or known confusion risk is high enough that it should stay outside the main showcase list until manual review confirms quality.",
        "- `drop`: weak pool for a first demo, or confusion risk is high enough that it is not worth the stability cost in version one.",
        "",
        "## Provisional Recommendation",
        "",
        "| gloss | decision | reason |",
        "|---|---|---|",
    ]
    for gloss in BORDERLINE_GLOSSES:
        decision, reason = PROVISIONAL_DECISIONS[gloss]
        lines.append(f"| {gloss} | {decision} | {reason} |")

    lines.extend(
        [
            "",
            "## Auto Risk Snapshot",
            "",
            "| gloss | valid_sample_count | sampled_count | signer_diversity | source_diversity | known_failure_count | estimated_risk |",
            "|---|---:|---:|---:|---:|---:|---|",
        ]
    )
    for row in risk_rows:
        lines.append(
            f"| {row['gloss']} | {row['valid_sample_count']} | {row['sampled_count']} | "
            f"{row['signer_diversity']} | {row['source_diversity']} | {row['known_failure_count']} | {row['estimated_risk']} |"
        )

    lines.extend(
        [
            "",
            "## Suggested First-Demo Handling",
            "",
            "- Keep the stronger, already-stable 21 words as the main showcase set.",
            "- Treat `FATHER`, `FRIEND`, `EAT`, `HELP`, and `HOME` as `backup` pending manual review.",
            "- Treat `FOOD`, `CAR`, `PLEASE`, and `SORRY` as `drop` candidates for version one unless manual review is unexpectedly strong.",
        ]
    )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
