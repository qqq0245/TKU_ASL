"""
audit_dataset.py — Post-manifest dataset audit.

Reads the manifest and produces detailed integrity reports.

Usage:
    python audit_dataset.py [--manifest path/to/manifest.csv] [--report-dir reports/final29]
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_MANIFEST = PROJECT_ROOT / "dataset" / "manifests" / "final29_manifest.csv"
DEFAULT_REPORT_DIR = PROJECT_ROOT / "reports" / "final29"

FINAL29 = [
    "EAT", "DRINK", "HELP", "GIVE", "WORK", "STUDY", "LEARN", "LIKE",
    "TEACHER", "STUDENT", "MOTHER", "FATHER", "FRIEND", "YOU",
    "SCHOOL", "HOME", "WATER", "BOOK", "CAR",
    "HELLO", "SORRY", "PLEASE", "THANK-YOU", "YES", "NO", "FINE",
    "FAMILY", "WANT", "GO",
]


def load_manifest(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def is_usable(row: dict) -> bool:
    return str(row.get("usable", "")).strip().lower() in {"yes", "true", "1", "y"}


def infer_report_dir(manifest_path: Path, report_dir_arg: Path | None) -> Path:
    if report_dir_arg is not None:
        return report_dir_arg
    stem = manifest_path.stem.lower()
    if "final29" in stem:
        return PROJECT_ROOT / "reports" / "final29"
    if "final30" in stem:
        return PROJECT_ROOT / "reports" / "final30"
    return DEFAULT_REPORT_DIR


def audit(rows: list[dict], report_dir: Path, target_glosses: list[str]) -> None:
    report_dir.mkdir(parents=True, exist_ok=True)

    usable = [r for r in rows if is_usable(r)]
    unusable = [r for r in rows if not is_usable(r)]

    # === Integrity checks ===
    issues: list[dict] = []

    # 1. Check all glosses present
    glosses_found = set(r["gloss"] for r in usable)
    for g in target_glosses:
        if g not in glosses_found:
            issues.append({"type": "missing_gloss", "gloss": g, "detail": "No usable clips"})

    # 2. Check for zero-frame clips
    for r in usable:
        nf = int(r.get("num_frames", 0) or 0)
        if nf == 0:
            issues.append({"type": "zero_frames", "clip_id": r["clip_id"],
                           "gloss": r["gloss"], "detail": f"num_frames=0"})

    # 3. Check for very short clips (< 0.3s)
    for r in usable:
        dur = float(r.get("duration_sec", 0) or 0)
        if 0 < dur < 0.3:
            issues.append({"type": "very_short", "clip_id": r["clip_id"],
                           "gloss": r["gloss"], "detail": f"duration={dur:.3f}s"})

    # 4. Check for very long clips (> 15s — likely untrimmed)
    for r in usable:
        dur = float(r.get("duration_sec", 0) or 0)
        if dur > 15.0:
            issues.append({"type": "very_long", "clip_id": r["clip_id"],
                           "gloss": r["gloss"], "detail": f"duration={dur:.3f}s"})

    # 5. Split leakage: same clip_id in train+val or train+test
    id_splits = defaultdict(set)
    for r in rows:
        if r["split"] in ("train", "val", "test"):
            id_splits[r["clip_id"]].add(r["split"])
    for cid, splits in id_splits.items():
        if len(splits) > 1:
            issues.append({"type": "split_leakage", "clip_id": cid,
                           "detail": f"in splits: {','.join(sorted(splits))}"})

    # Write issues
    with open(report_dir / "audit_issues.csv", "w", newline="", encoding="utf-8") as f:
        fields = ["type", "clip_id", "gloss", "detail"]
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for iss in issues:
            w.writerow(iss)
    print(f"Audit issues: {len(issues)} → {report_dir / 'audit_issues.csv'}")

    # === Duration & resolution statistics ===
    durations = [float(r["duration_sec"]) for r in usable if float(r.get("duration_sec", 0) or 0) > 0]
    widths = [int(r["width"]) for r in usable if int(r.get("width", 0) or 0) > 0]
    heights = [int(r["height"]) for r in usable if int(r.get("height", 0) or 0) > 0]
    fpss = [float(r["fps"]) for r in usable if float(r.get("fps", 0) or 0) > 0]

    stats_lines = [
        f"Total clips: {len(rows)}",
        f"Usable clips: {len(usable)}",
        f"Unusable clips: {len(unusable)}",
        f"Glosses with clips: {len(glosses_found)}/{len(target_glosses)}",
        "",
        "Duration stats (usable clips):",
        f"  min={min(durations):.2f}s  max={max(durations):.2f}s  mean={sum(durations)/len(durations):.2f}s" if durations else "  N/A",
        "",
        "Resolution stats:",
        f"  Width range: {min(widths)}-{max(widths)}" if widths else "  N/A",
        f"  Height range: {min(heights)}-{max(heights)}" if heights else "  N/A",
        "",
        "FPS stats:",
        f"  FPS range: {min(fpss):.1f}-{max(fpss):.1f}" if fpss else "  N/A",
        f"  Most common: {Counter(int(f) for f in fpss).most_common(3)}" if fpss else "",
        "",
        f"Audit issues found: {len(issues)}",
    ]

    report_path = report_dir / "audit_summary.txt"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(stats_lines))
    print(f"Audit summary → {report_path}")
    for line in stats_lines:
        print(f"  {line}")


def main():
    parser = argparse.ArgumentParser(description="Audit final29/final30 dataset manifest")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--report-dir", type=Path, default=None)
    args = parser.parse_args()

    if not args.manifest.exists():
        print(f"ERROR: Manifest not found: {args.manifest}")
        print("Run build_manifest.py first.")
        sys.exit(1)

    rows = load_manifest(args.manifest)
    print(f"Loaded {len(rows)} rows from {args.manifest}")
    report_dir = infer_report_dir(args.manifest, args.report_dir)
    audit(rows, report_dir=report_dir, target_glosses=FINAL29)


if __name__ == "__main__":
    main()
