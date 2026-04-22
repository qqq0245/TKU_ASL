from __future__ import annotations

import argparse
import csv
from datetime import datetime
from pathlib import Path

BASE_FIELDS = [
    "clip_id",
    "source",
    "gloss",
    "file_path",
    "usable",
    "width",
    "height",
    "fps",
    "num_frames",
    "duration_sec",
    "split",
    "notes",
    "is_test_video",
    "file_size_bytes",
    "md5_prefix",
    "low_resource_class",
]

PHASE2_FIELDS = [
    "license_or_usage_note",
    "collection_batch_id",
    "collection_mode",
    "reference_url",
    "collector",
]

NEW_CLIP_REQUIRED_FIELDS = [
    "clip_id",
    "source",
    "gloss",
    "file_path",
    "usable",
    "license_or_usage_note",
    "collection_batch_id",
]


def load_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def validate_new_rows(rows: list[dict[str, str]]) -> None:
    for idx, row in enumerate(rows, start=2):
        for field in NEW_CLIP_REQUIRED_FIELDS:
            if not str(row.get(field, "")).strip():
                raise ValueError(f"Missing required field '{field}' in new clips row {idx}")


def normalize_new_row(row: dict[str, str]) -> dict[str, str]:
    out = {k: "" for k in BASE_FIELDS + PHASE2_FIELDS}
    out.update(
        {
            "clip_id": row.get("clip_id", "").strip(),
            "source": row.get("source", "").strip(),
            "gloss": row.get("gloss", "").strip().upper(),
            "file_path": row.get("file_path", "").strip(),
            "usable": row.get("usable", "yes").strip() or "yes",
            "width": row.get("width", "0").strip() or "0",
            "height": row.get("height", "0").strip() or "0",
            "fps": row.get("fps", "0.0").strip() or "0.0",
            "num_frames": row.get("num_frames", "0").strip() or "0",
            "duration_sec": row.get("duration_sec", "0.0").strip() or "0.0",
            "split": row.get("split", "train").strip() or "train",
            "notes": row.get("notes", "phase2_collected").strip() or "phase2_collected",
            "is_test_video": row.get("is_test_video", "no").strip() or "no",
            "file_size_bytes": row.get("file_size_bytes", "0").strip() or "0",
            "md5_prefix": row.get("md5_prefix", "").strip(),
            "low_resource_class": row.get("low_resource_class", "").strip(),
            "license_or_usage_note": row.get("license_or_usage_note", "").strip(),
            "collection_batch_id": row.get("collection_batch_id", "").strip(),
            "collection_mode": row.get("collection_mode", "").strip(),
            "reference_url": row.get("reference_url", "").strip(),
            "collector": row.get("collector", "").strip(),
        }
    )
    return out


def normalize_base_row(row: dict[str, str]) -> dict[str, str]:
    out = {k: "" for k in BASE_FIELDS + PHASE2_FIELDS}
    for key in BASE_FIELDS:
        out[key] = row.get(key, "")
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Merge phase2 collected clips into versioned manifest.")
    parser.add_argument("--base-manifest", type=Path, default=Path("dataset/manifests/final29_manifest.csv"))
    parser.add_argument(
        "--new-clips-csv",
        type=Path,
        default=Path("dataset/manifests/phase2/new_collected_clips.csv"),
    )
    parser.add_argument("--output-dir", type=Path, default=Path("dataset/manifests/phase2"))
    parser.add_argument("--output-prefix", type=str, default="")
    parser.add_argument("--allow-empty-new", action="store_true")
    args = parser.parse_args()

    if not args.base_manifest.exists():
        raise FileNotFoundError(f"Base manifest not found: {args.base_manifest}")
    if not args.new_clips_csv.exists() and not args.allow_empty_new:
        raise FileNotFoundError(
            f"New clips CSV not found: {args.new_clips_csv}. Use --allow-empty-new for dry merge."
        )

    base_rows = load_csv_rows(args.base_manifest)
    new_rows = load_csv_rows(args.new_clips_csv) if args.new_clips_csv.exists() else []
    if new_rows:
        validate_new_rows(new_rows)

    merged: list[dict[str, str]] = []
    seen_clip_ids: set[str] = set()
    seen_paths: set[str] = set()

    for row in base_rows:
        normalized = normalize_base_row(row)
        cid = normalized.get("clip_id", "")
        fpath = normalized.get("file_path", "")
        if cid:
            seen_clip_ids.add(cid)
        if fpath:
            seen_paths.add(fpath)
        merged.append(normalized)

    skipped_duplicates = 0
    appended = 0
    for row in new_rows:
        normalized = normalize_new_row(row)
        cid = normalized["clip_id"]
        fpath = normalized["file_path"]
        if cid in seen_clip_ids or fpath in seen_paths:
            skipped_duplicates += 1
            continue
        merged.append(normalized)
        seen_clip_ids.add(cid)
        seen_paths.add(fpath)
        appended += 1

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    prefix = args.output_prefix.strip()
    if not prefix:
        stem = args.base_manifest.stem
        prefix = f"{stem}_phase2"
    output_path = args.output_dir / f"{prefix}_{timestamp}.csv"

    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=BASE_FIELDS + PHASE2_FIELDS)
        writer.writeheader()
        writer.writerows(merged)

    print(f"output_manifest={output_path}")
    print(f"base_rows={len(base_rows)}")
    print(f"new_rows={len(new_rows)}")
    print(f"appended={appended}")
    print(f"skipped_duplicates={skipped_duplicates}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
