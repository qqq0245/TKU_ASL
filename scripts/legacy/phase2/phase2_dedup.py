from __future__ import annotations

import argparse
import csv
import hashlib
import shutil
from pathlib import Path

VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}


def md5_prefix(path: Path, nbytes: int = 8192) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        h.update(f.read(nbytes))
    return h.hexdigest()[:12]


def sha1_full(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha1()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def load_existing_md5_prefixes(manifest_path: Path) -> set[str]:
    existing = set()
    if not manifest_path.exists():
        return existing
    with manifest_path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            value = (row.get("md5_prefix") or "").strip()
            if value:
                existing.add(value)
    return existing


def move_rejected(src: Path, rejected_root: Path) -> Path:
    rejected_root.mkdir(parents=True, exist_ok=True)
    target = rejected_root / src.name
    if not target.exists():
        shutil.move(str(src), str(target))
        return target
    stem = src.stem
    suffix = src.suffix
    idx = 1
    while True:
        candidate = rejected_root / f"{stem}_{idx}{suffix}"
        if not candidate.exists():
            shutil.move(str(src), str(candidate))
            return candidate
        idx += 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 2 dedup for incoming collected videos.")
    parser.add_argument("--incoming-dir", type=Path, default=Path("dataset/raw/phase2_collected/_incoming"))
    parser.add_argument("--manifest", type=Path, default=Path("dataset/manifests/final29_manifest.csv"))
    parser.add_argument("--output-csv", type=Path, default=Path("reports/phase2_dedup_report.csv"))
    parser.add_argument("--rejected-dir", type=Path, default=Path("dataset/raw/phase2_collected/_dedup_rejected"))
    parser.add_argument("--move-rejected", action="store_true")
    args = parser.parse_args()

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    args.incoming_dir.mkdir(parents=True, exist_ok=True)

    existing_md5 = load_existing_md5_prefixes(args.manifest)
    seen_sha1: dict[str, Path] = {}

    rows = []
    for path in sorted(args.incoming_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in VIDEO_EXTS:
            continue
        size_bytes = path.stat().st_size
        sha1 = sha1_full(path)
        md5p = md5_prefix(path)

        duplicate = "no"
        duplicate_reason = ""
        duplicate_reference = ""

        if md5p in existing_md5:
            duplicate = "yes"
            duplicate_reason = "existing_manifest_md5_prefix"
            duplicate_reference = args.manifest.name
        elif sha1 in seen_sha1:
            duplicate = "yes"
            duplicate_reason = "incoming_sha1_duplicate"
            duplicate_reference = str(seen_sha1[sha1])
        else:
            seen_sha1[sha1] = path

        moved_to = ""
        if duplicate == "yes" and args.move_rejected:
            moved = move_rejected(path, args.rejected_dir)
            moved_to = str(moved)

        rows.append(
            {
                "file_path": str(path),
                "file_name": path.name,
                "file_size_bytes": str(size_bytes),
                "file_sha1": sha1,
                "file_md5_prefix": md5p,
                "perceptual_hash": "",
                "duplicate": duplicate,
                "duplicate_reason": duplicate_reason,
                "duplicate_reference": duplicate_reference,
                "moved_to_rejected": moved_to,
            }
        )

    fields = [
        "file_path",
        "file_name",
        "file_size_bytes",
        "file_sha1",
        "file_md5_prefix",
        "perceptual_hash",
        "duplicate",
        "duplicate_reason",
        "duplicate_reference",
        "moved_to_rejected",
    ]
    with args.output_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    print(f"output={args.output_csv}")
    print(f"processed_files={len(rows)}")
    print(f"duplicates={sum(1 for r in rows if r['duplicate'] == 'yes')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
