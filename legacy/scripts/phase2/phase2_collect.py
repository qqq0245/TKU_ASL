from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path

LOW_RESOURCE_DEFAULT = (
    "HELLO",
    "THANK-YOU",
    "CAR",
    "SORRY",
    "PLEASE",
    "EAT",
    "HELP",
    "FATHER",
    "FRIEND",
    "HOME",
)


@dataclass
class SourceInfo:
    source_name: str
    source_type: str
    priority: int
    collection_mode: str
    allowed_domains: list[str]
    reference_url: str
    license_or_usage_note: str
    default_output_dir: str
    notes: str


def load_sources(path: Path) -> list[SourceInfo]:
    with path.open(encoding="utf-8") as f:
        payload = json.load(f)
    sources = []
    for row in payload.get("sources", []):
        sources.append(
            SourceInfo(
                source_name=row["source_name"],
                source_type=row["source_type"],
                priority=int(row["priority"]),
                collection_mode=row["collection_mode"],
                allowed_domains=list(row.get("allowed_domains", [])),
                reference_url=row.get("reference_url", ""),
                license_or_usage_note=row.get("license_or_usage_note", ""),
                default_output_dir=row.get("default_output_dir", ""),
                notes=row.get("notes", ""),
            )
        )
    return sorted(sources, key=lambda x: x.priority)


def load_low_resource_glosses(path: Path) -> list[str]:
    if not path.exists():
        return list(LOW_RESOURCE_DEFAULT)
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    glosses = [r["gloss"] for r in rows if r.get("gloss")]
    return glosses or list(LOW_RESOURCE_DEFAULT)


def load_current_usable_counts(manifest_path: Path) -> dict[str, int]:
    counts: dict[str, int] = {}
    with manifest_path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("usable") == "yes":
                gloss = row.get("gloss", "").strip().upper()
                if gloss:
                    counts[gloss] = counts.get(gloss, 0) + 1
    return counts


def select_sources(gloss: str, sources: list[SourceInfo]) -> list[SourceInfo]:
    selected: list[SourceInfo] = []
    for src in sources:
        selected.append(src)
        if len(selected) >= 3:
            break
    return selected


def build_priority(gap15: int, gap20: int) -> str:
    if gap15 >= 8:
        return "urgent"
    if gap15 >= 6:
        return "high"
    if gap20 >= 8:
        return "medium"
    return "low"


def write_plan_csv(
    output_path: Path,
    glosses: list[str],
    current_counts: dict[str, int],
    sources: list[SourceInfo],
) -> list[dict[str, str]]:
    rows_out: list[dict[str, str]] = []
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "gloss",
        "current_usable",
        "target_15_gap",
        "target_20_gap",
        "recommended_sources",
        "recommended_collection_modes",
        "priority",
    ]
    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for gloss in glosses:
            current = int(current_counts.get(gloss, 0))
            gap15 = max(0, 15 - current)
            gap20 = max(0, 20 - current)
            recommended = select_sources(gloss, sources)
            recommended_sources = ";".join([s.source_name for s in recommended])
            recommended_modes = ";".join([s.collection_mode for s in recommended])
            priority = build_priority(gap15, gap20)
            row = {
                "gloss": gloss,
                "current_usable": str(current),
                "target_15_gap": str(gap15),
                "target_20_gap": str(gap20),
                "recommended_sources": recommended_sources,
                "recommended_collection_modes": recommended_modes,
                "priority": priority,
            }
            writer.writerow(row)
            rows_out.append(row)
    return rows_out


def write_plan_md(output_path: Path, plan_rows: list[dict[str, str]], sources: list[SourceInfo]) -> None:
    lines = [
        "# Phase 2 Collection Plan",
        "",
        "## Scope",
        "",
        "- Goal: supplement low-resource glosses to >=15 clips first, then toward 20 clips.",
        "- Input baseline: `dataset/manifests/final29_manifest.csv`",
        "- Source list: `configs/phase2_source_list.json`",
        "",
        "## Per-Gloss Plan",
        "",
        "| Gloss | Current | Gap->15 | Gap->20 | Recommended Sources | Priority |",
        "|---|---:|---:|---:|---|---|",
    ]
    for row in plan_rows:
        lines.append(
            f"| {row['gloss']} | {row['current_usable']} | {row['target_15_gap']} | "
            f"{row['target_20_gap']} | {row['recommended_sources']} | {row['priority']} |"
        )

    lines.extend(
        [
            "",
            "## Source Priority Table",
            "",
            "| Priority | Source | Type | Mode | Output Dir |",
            "|---:|---|---|---|---|",
        ]
    )
    for src in sorted(sources, key=lambda x: x.priority):
        lines.append(
            f"| {src.priority} | {src.source_name} | {src.source_type} | "
            f"{src.collection_mode} | `{src.default_output_dir}` |"
        )

    lines.extend(
        [
            "",
            "## Workflow Mode Notes",
            "",
            "- `manual`: collect by human review and save clips under source folders.",
            "- `semi_auto`: script can generate candidate links/queries, human confirms and stores clips.",
            "- `scripted`: reserved for API/download flows where licensing is clear.",
        ]
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate Phase 2 low-resource collection plan.")
    parser.add_argument(
        "--source-config",
        type=Path,
        default=Path("configs/phase2_source_list.json"),
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("dataset/manifests/final29_manifest.csv"),
    )
    parser.add_argument(
        "--low-resource-csv",
        type=Path,
        default=Path("reports/final29_low_resource_glosses.csv"),
    )
    parser.add_argument(
        "--plan-csv",
        type=Path,
        default=Path("reports/phase2_collection_plan.csv"),
    )
    parser.add_argument(
        "--plan-md",
        type=Path,
        default=Path("reports/phase2_collection_plan.md"),
    )
    args = parser.parse_args()

    sources = load_sources(args.source_config)
    low_resource_glosses = load_low_resource_glosses(args.low_resource_csv)
    counts = load_current_usable_counts(args.manifest)

    plan_rows = write_plan_csv(args.plan_csv, low_resource_glosses, counts, sources)
    write_plan_md(args.plan_md, plan_rows, sources)

    print(f"plan_csv={args.plan_csv}")
    print(f"plan_md={args.plan_md}")
    print(f"glosses={len(low_resource_glosses)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
