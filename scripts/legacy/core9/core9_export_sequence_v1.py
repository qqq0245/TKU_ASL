from __future__ import annotations

import csv
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from landmarks.core19_manifest_writer import write_csv
from sequences.core9_sequence_export import (
    OUTPUT_ROOT,
    READY_MANIFEST,
    SEQUENCE_MANIFEST_FIELDS,
    SequenceExportConfig,
    export_sample,
    load_ready_manifest,
)


MANIFEST_OUT = OUTPUT_ROOT / "manifests" / "core9_v1_sequence_manifest.csv"
CLASS_MAPPING_OUT = ROOT / "reports" / "core9_v1_class_mapping.csv"
SUMMARY_OUT = ROOT / "reports" / "core9_v1_sequence_export_summary.csv"
REPORT_OUT = ROOT / "reports" / "core9_v1_sequence_export_report.md"

CORE9_MAPPING = [
    ("TEACHER", 2, 0),
    ("STUDENT", 3, 1),
    ("FAMILY", 4, 2),
    ("WANT", 6, 3),
    ("GO", 7, 4),
    ("LEARN", 9, 5),
    ("STUDY", 10, 6),
    ("WORK", 11, 7),
    ("SCHOOL", 12, 8),
]


def main() -> int:
    rows = load_ready_manifest(READY_MANIFEST)
    cfg = SequenceExportConfig()
    manifest_rows = [export_sample(row, cfg) for row in rows]
    write_csv(MANIFEST_OUT, SEQUENCE_MANIFEST_FIELDS, manifest_rows)

    write_csv(
        CLASS_MAPPING_OUT,
        ["gloss", "class_index_19", "class_index_9"],
        [
            {
                "gloss": gloss,
                "class_index_19": str(class_index_19),
                "class_index_9": str(class_index_9),
            }
            for gloss, class_index_19, class_index_9 in CORE9_MAPPING
        ],
    )

    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in manifest_rows:
        grouped[row["gloss"]].append(row)
    summary_rows = []
    for gloss, class_index_19, class_index_9 in CORE9_MAPPING:
        items = grouped[gloss]
        split_counts = Counter(item["experiment_split"] for item in items)
        note_counts = Counter()
        for item in items:
            for tag in filter(None, item["sequence_note"].split(";")):
                note_counts[tag] += 1
        mean_original = statistics.mean(int(item["frame_count_original"]) for item in items)
        mean_used = statistics.mean(int(item["frame_count_used"]) for item in items)
        summary_rows.append(
            {
                "gloss": gloss,
                "class_index_19": str(class_index_19),
                "class_index_9": str(class_index_9),
                "sample_count": str(len(items)),
                "split_coverage": ";".join(
                    f"{split}:{split_counts[split]}"
                    for split in ["train_dev", "val", "test"]
                    if split_counts[split] > 0
                ),
                "mean_frame_count_original": f"{mean_original:.2f}",
                "mean_frame_count_used": f"{mean_used:.2f}",
                "sequence_note_breakdown": ";".join(f"{tag}:{note_counts[tag]}" for tag in sorted(note_counts)),
            }
        )
    write_csv(
        SUMMARY_OUT,
        [
            "gloss",
            "class_index_19",
            "class_index_9",
            "sample_count",
            "split_coverage",
            "mean_frame_count_original",
            "mean_frame_count_used",
            "sequence_note_breakdown",
        ],
        summary_rows,
    )

    total = len(manifest_rows)
    padded = sum(1 for row in manifest_rows if "short_sequence_padded" in row["sequence_note"].split(";"))
    subsampled = sum(1 for row in manifest_rows if "long_sequence_subsampled" in row["sequence_note"].split(";"))
    ready_splits = Counter(row["experiment_split"] for row in manifest_rows)
    lines = [
        "# Core9 v1 Sequence Export Report",
        "",
        "## Summary",
        "",
        f"- source manifest: `{READY_MANIFEST}`",
        f"- exported samples: `{total}`",
        f"- sequence length: `96`",
        f"- split coverage: `train_dev={ready_splits['train_dev']}, val={ready_splits['val']}, test={ready_splits['test']}`",
        f"- padded samples: `{padded}`",
        f"- subsampled samples: `{subsampled}`",
        "",
        "## Rules Applied",
        "",
        "- only core9 ready samples were exported.",
        "- output tensor shape fixed to `96 x 75 x 4`.",
        "- padding uses tail zero-padding with `sequence_frame_indices_used=-1` on padded positions.",
        "- no normalization was applied.",
        "",
        "## Outputs",
        "",
        f"- sequence manifest: `{MANIFEST_OUT}`",
        f"- class mapping: `{CLASS_MAPPING_OUT}`",
        f"- summary: `{SUMMARY_OUT}`",
    ]
    REPORT_OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(MANIFEST_OUT)
    print(CLASS_MAPPING_OUT)
    print(SUMMARY_OUT)
    print(REPORT_OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
