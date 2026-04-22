"""
Phase 2 Supplementation Tools — Low-Resource Gloss Enhancement

Functions to collect additional clips for glosses with <15 training samples.
Supports ASLLVD, Handspeak, ASL-LEX, and manual sources.

Usage:
    python phase2_collection_tools.py --mode check_asllvd
    python phase2_collection_tools.py --mode generate_collection_log
"""

from __future__ import annotations

import csv
import hashlib
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_ROOT = PROJECT_ROOT / "datasets"
MANIFEST_DIR = PROJECT_ROOT / "dataset" / "manifests"
PHASE2_DIR = PROJECT_ROOT / "dataset" / "phase2_supplementary"
REPORT_DIR = PROJECT_ROOT / "reports" / "phase2"

# Low-resource glosses needing supplementation
LOW_RESOURCE_GLOSSES = {
    "HELLO": 6,
    "THANK-YOU": 7,
    "FOOD": 8,
    "CAR": 8,
    "SORRY": 8,
    "PLEASE": 8,
    "EAT": 9,
    "HELP": 9,
    "FATHER": 9,
    "FRIEND": 9,
    "HOME": 9,
}

PHASE2_TARGET = 15  # Target clips per gloss


@dataclass
class CollectionRecord:
    """Record for each supplementary clip collected."""
    gloss: str
    source: str
    original_url: str = ""
    local_filename: str = ""
    file_path: str = ""
    md5_hash: str = ""
    added_date: str = ""
    quality_notes: str = ""
    included_in_split: str = "pending"  # pending, train, val, test
    collect_priority: int = 0  # 1=urgent (HELLO), 2=high, 3=medium


def md5_file(path: Path, nbytes: int = 8192) -> str:
    """Compute MD5 hash of file."""
    h = hashlib.md5()
    try:
        with open(path, "rb") as f:
            h.update(f.read(nbytes))
    except Exception:
        return ""
    return h.hexdigest()[:12]


def load_existing_manifest() -> dict[str, set[str]]:
    """Load existing manifest and extract all MD5 hashes to prevent duplicates."""
    manifest_path = MANIFEST_DIR / "final30_manifest.csv"
    existing_hashes = set()
    try:
        with open(manifest_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row.get("md5_prefix"):
                    existing_hashes.add(row["md5_prefix"])
    except Exception as e:
        print(f"Warning: Could not load existing manifest: {e}")
    return existing_hashes


def check_duplicate(file_path: Path, existing_hashes: set[str]) -> bool:
    """Check if file is duplicate based on MD5."""
    if not file_path.exists():
        return False
    file_hash = md5_file(file_path)
    return file_hash in existing_hashes


def estimate_collection_priority() -> dict[str, int]:
    """Assign collection priority based on urgency/deficit."""
    priorities = {}
    for gloss, current_clips in LOW_RESOURCE_GLOSSES.items():
        deficit = PHASE2_TARGET - current_clips
        if deficit >= 9:
            priorities[gloss] = 1  # Urgent (HELLO, THANK-YOU)
        elif deficit >= 7:
            priorities[gloss] = 2  # High (FOOD, CAR, SORRY, PLEASE)
        else:
            priorities[gloss] = 3  # Medium (EAT, HELP, FATHER, FRIEND, HOME)
    return priorities


def generate_collection_plan() -> list[CollectionRecord]:
    """Generate collection plan for all low-resource glosses."""
    plan = []
    priorities = estimate_collection_priority()
    sources_priority = [
        "asllvd_supplementary",
        "handspeak",
        "aslfex",
        "youtube_educational",
        "manual_recording",
    ]
    
    for gloss, current_clips in sorted(LOW_RESOURCE_GLOSSES.items()):
        deficit = PHASE2_TARGET - current_clips
        # Allocate sources by priority
        for source_idx, source in enumerate(sources_priority[:deficit // 2 + 1]):
            # Create placeholder records for each needed clip
            for clip_idx in range(max(1, deficit // len(sources_priority) + 1)):
                record = CollectionRecord(
                    gloss=gloss,
                    source=source,
                    added_date="",  # To be filled when actually collected
                    collect_priority=priorities[gloss],
                )
                plan.append(record)
    
    return plan


def create_phase2_metadata() -> None:
    """Create Phase 2 working directory and metadata."""
    PHASE2_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    
    # Write collection plan template
    plan = generate_collection_plan()
    plan_path = REPORT_DIR / "collection_plan_template.csv"
    with open(plan_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "gloss", "source", "original_url", "local_filename", 
            "file_path", "md5_hash", "added_date", "quality_notes",
            "included_in_split", "collect_priority"
        ])
        for rec in plan:
            writer.writerow([
                rec.gloss,
                rec.source,
                rec.original_url,
                rec.local_filename,
                rec.file_path,
                rec.md5_hash,
                rec.added_date,
                rec.quality_notes,
                rec.included_in_split,
                rec.collect_priority,
            ])
    
    print(f"✅ Collection plan created: {plan_path}")
    print(f"   Template ready for {len(plan)} clip entries")


def write_collection_log(records: list[CollectionRecord], output_path: Path) -> None:
    """Write collection log (records of actually collected clips)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "gloss", "source", "original_url", "local_filename",
                "file_path", "md5_hash", "added_date", "quality_notes",
                "included_in_split", "collect_priority"
            ]
        )
        writer.writeheader()
        for rec in records:
            writer.writerow(asdict(rec))


def check_gloss_count_status() -> dict[str, dict]:
    """Check current clip count per gloss from manifest."""
    manifest_path = MANIFEST_DIR / "final30_manifest.csv"
    gloss_counts = {}
    
    try:
        with open(manifest_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row.get("usable") == "yes":
                    gloss = row.get("gloss")
                    if gloss:
                        gloss_counts.setdefault(gloss, {"total": 0, "sources": {}})
                        gloss_counts[gloss]["total"] += 1
                        source = row.get("source", "unknown")
                        gloss_counts[gloss]["sources"].setdefault(source, 0)
                        gloss_counts[gloss]["sources"][source] += 1
    except Exception as e:
        print(f"Error reading manifest: {e}")
    
    # Add deficit info for low-resource glosses
    status = {}
    for gloss, current in LOW_RESOURCE_GLOSSES.items():
        actual = gloss_counts.get(gloss, {}).get("total", 0)
        deficit = PHASE2_TARGET - actual
        status[gloss] = {
            "expected_current": current,
            "actual_current": actual,
            "deficit_to_15": max(0, deficit),
            "sources": gloss_counts.get(gloss, {}).get("sources", {}),
        }
    
    return status


def print_status_report() -> None:
    """Print collection status report."""
    status = check_gloss_count_status()
    
    print("\n" + "=" * 70)
    print("PHASE 2 COLLECTION STATUS REPORT")
    print("=" * 70)
    
    urgent = []
    high = []
    medium = []
    
    for gloss, info in sorted(status.items()):
        deficit = info["deficit_to_15"]
        if deficit >= 8:
            urgent.append((gloss, info))
        elif deficit >= 6:
            high.append((gloss, info))
        else:
            medium.append((gloss, info))
    
    print(f"\n🔴 URGENT (need ≥8): {len(urgent)} glosses")
    for gloss, info in urgent:
        print(f"   {gloss:12} | current: {info['actual_current']:2} | deficit: +{info['deficit_to_15']}")
    
    print(f"\n🟠 HIGH (need 6–7): {len(high)} glosses")
    for gloss, info in high:
        print(f"   {gloss:12} | current: {info['actual_current']:2} | deficit: +{info['deficit_to_15']}")
    
    print(f"\n🟡 MEDIUM (need ≤5): {len(medium)} glosses")
    for gloss, info in medium:
        print(f"   {gloss:12} | current: {info['actual_current']:2} | deficit: +{info['deficit_to_15']}")
    
    total_deficit = sum(info["deficit_to_15"] for info in status.values())
    print(f"\n📊 TOTAL DEFICIT: {total_deficit} clips needed to reach 15 each")
    print("=" * 70 + "\n")


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="Phase 2 Collection Tools")
    parser.add_argument("--mode", default="status", choices=[
        "status", "init", "check_asllvd"
    ], help="Operation mode")
    
    args = parser.parse_args()
    
    if args.mode == "status":
        print_status_report()
    
    elif args.mode == "init":
        create_phase2_metadata()
        print("\n✅ Phase 2 infrastructure initialized")
        print_status_report()
    
    elif args.mode == "check_asllvd":
        print("\n🔍 Checking ASLLVD directory structure...")
        asllvd_path = DATASET_ROOT / "core21_cross_dataset" / "asllvd_bu"
        if asllvd_path.exists():
            glosses = set(d.name for d in asllvd_path.glob("*") if d.is_dir())
            clips = list(asllvd_path.rglob("*.mp4")) + list(asllvd_path.rglob("*.mov"))
            print(f"   Path: {asllvd_path}")
            print(f"   Glosses found: {len(glosses)}")
            print(f"   Total clips: {len(clips)}")
            print(f"   Coverage: {', '.join(sorted(glosses))}")
        else:
            print(f"   Path not found: {asllvd_path}")


if __name__ == "__main__":
    main()
