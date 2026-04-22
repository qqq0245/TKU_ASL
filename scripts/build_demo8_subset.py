from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from final29_train_common import parse_usable, read_json

DEMO8_LABELS = ["STUDENT", "GO", "SCHOOL", "STUDY", "BOOK", "MOTHER", "DRINK", "WATER"]


def main() -> int:
    cfg = read_json(Path("configs/demo8_training_config.json"))
    source_manifest = Path(cfg["base_manifest_path"])
    target_manifest = Path(cfg["manifest_path"])
    report_dir = Path(cfg["report_dir"])
    report_dir.mkdir(parents=True, exist_ok=True)
    target_manifest.parent.mkdir(parents=True, exist_ok=True)

    with source_manifest.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    filtered = [
        row
        for row in rows
        if parse_usable(row.get("usable", ""))
        and str(row.get("gloss", "")).strip().upper() in DEMO8_LABELS
    ]

    fieldnames = list(rows[0].keys()) if rows else []
    with target_manifest.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(filtered)

    gloss_counts = Counter(str(row.get("gloss", "")).strip().upper() for row in filtered)
    split_gloss_counts: dict[str, Counter[str]] = defaultdict(Counter)
    for row in filtered:
        split_gloss_counts[str(row.get("split", "")).strip()][str(row.get("gloss", "")).strip().upper()] += 1

    summary_csv = report_dir / "demo8_subset_summary.csv"
    with summary_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["split", "gloss", "count"])
        writer.writeheader()
        for split, counter in split_gloss_counts.items():
            for gloss in DEMO8_LABELS:
                writer.writerow({"split": split, "gloss": gloss, "count": int(counter.get(gloss, 0))})

    total_count = len(filtered)
    lines = [
        "# Demo8 Subset Report",
        "",
        f"- Source manifest: `{source_manifest}`",
        f"- Output manifest: `{target_manifest}`",
        f"- Total usable clips kept: {total_count}",
        "",
        "## Gloss Counts",
    ]
    for gloss in DEMO8_LABELS:
        lines.append(f"- {gloss}: {int(gloss_counts.get(gloss, 0))}")
    lines.extend(["", "## Split Counts"])
    for split in ["train", "val", "test", "test_self"]:
        counter = split_gloss_counts.get(split, Counter())
        total = sum(counter.values())
        lines.append(f"- {split}: {total}")
    (report_dir / "demo8_subset_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    status = {
        "phase": "demo8_subset",
        "manifest_path": str(target_manifest),
        "labels": DEMO8_LABELS,
        "total_clips": total_count,
        "gloss_counts": {gloss: int(gloss_counts.get(gloss, 0)) for gloss in DEMO8_LABELS},
    }
    (report_dir / "demo8_subset_status.json").write_text(json.dumps(status, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
