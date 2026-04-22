from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}


def parse_usable(value: str) -> bool:
    return str(value).strip().lower() in {"yes", "true", "1", "y"}


def load_manifest_rows(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as f:
        return [r for r in csv.DictReader(f) if parse_usable(r.get("usable", ""))]


def sample_indices(total_frames: int, num_frames: int) -> np.ndarray:
    if total_frames <= 0:
        return np.zeros((num_frames,), dtype=np.int32)
    if total_frames == 1:
        return np.zeros((num_frames,), dtype=np.int32)
    return np.linspace(0, total_frames - 1, num=num_frames, dtype=np.int32)


def resize_then_crop(frame: np.ndarray, output_size: int, enable_center_crop: bool) -> np.ndarray:
    h, w = frame.shape[:2]
    if h <= 0 or w <= 0:
        return np.zeros((output_size, output_size, 3), dtype=np.uint8)

    if enable_center_crop:
        scale = output_size / float(min(h, w))
        new_w = max(int(round(w * scale)), output_size)
        new_h = max(int(round(h * scale)), output_size)
        resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
        y0 = max((new_h - output_size) // 2, 0)
        x0 = max((new_w - output_size) // 2, 0)
        cropped = resized[y0 : y0 + output_size, x0 : x0 + output_size]
        if cropped.shape[0] != output_size or cropped.shape[1] != output_size:
            return cv2.resize(cropped, (output_size, output_size), interpolation=cv2.INTER_AREA)
        return cropped

    return cv2.resize(frame, (output_size, output_size), interpolation=cv2.INTER_AREA)


@dataclass
class ClipResult:
    clip_id: str
    gloss: str
    source: str
    split: str
    input_path: str
    output_npz: str
    status: str
    reason: str
    sampled_frames: int
    original_frames: int
    original_width: int
    original_height: int
    output_size: int
    center_crop: str


def process_clip(
    row: dict,
    out_dir: Path,
    num_frames: int,
    output_size: int,
    center_crop: bool,
    fallback_search_root: Path,
) -> ClipResult:
    clip_id = str(row.get("clip_id", "")).strip()
    gloss = str(row.get("gloss", "")).strip().upper()
    source = str(row.get("source", "")).strip()
    split = str(row.get("split", "")).strip()
    input_path = Path(str(row.get("file_path", "")).strip())
    output_npz = out_dir / f"{clip_id}.npz"

    if not input_path.exists():
        candidates = list(fallback_search_root.rglob(input_path.name)) if fallback_search_root.exists() else []
        if len(candidates) == 1:
            input_path = candidates[0]
        elif len(candidates) > 1:
            # Prefer non-rejected location when both incoming and rejected exist.
            preferred = [p for p in candidates if "_dedup_rejected" not in str(p)]
            input_path = preferred[0] if preferred else candidates[0]

    if not input_path.exists():
        return ClipResult(
            clip_id=clip_id,
            gloss=gloss,
            source=source,
            split=split,
            input_path=str(input_path),
            output_npz=str(output_npz),
            status="failed",
            reason="missing_file",
            sampled_frames=0,
            original_frames=0,
            original_width=0,
            original_height=0,
            output_size=output_size,
            center_crop="yes" if center_crop else "no",
        )

    if input_path.suffix.lower() not in VIDEO_EXTS:
        return ClipResult(
            clip_id=clip_id,
            gloss=gloss,
            source=source,
            split=split,
            input_path=str(input_path),
            output_npz=str(output_npz),
            status="failed",
            reason="unsupported_extension",
            sampled_frames=0,
            original_frames=0,
            original_width=0,
            original_height=0,
            output_size=output_size,
            center_crop="yes" if center_crop else "no",
        )

    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        return ClipResult(
            clip_id=clip_id,
            gloss=gloss,
            source=source,
            split=split,
            input_path=str(input_path),
            output_npz=str(output_npz),
            status="failed",
            reason="decode_open_failed",
            sampled_frames=0,
            original_frames=0,
            original_width=0,
            original_height=0,
            output_size=output_size,
            center_crop="yes" if center_crop else "no",
        )

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    indices = sample_indices(total_frames, num_frames)

    sampled: list[np.ndarray] = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame = cap.read()
        if not ok or frame is None:
            sampled.append(np.zeros((output_size, output_size, 3), dtype=np.uint8))
            continue
        processed = resize_then_crop(frame, output_size=output_size, enable_center_crop=center_crop)
        sampled.append(cv2.cvtColor(processed, cv2.COLOR_BGR2RGB))
    cap.release()

    if not sampled:
        return ClipResult(
            clip_id=clip_id,
            gloss=gloss,
            source=source,
            split=split,
            input_path=str(input_path),
            output_npz=str(output_npz),
            status="failed",
            reason="no_frames_sampled",
            sampled_frames=0,
            original_frames=total_frames,
            original_width=width,
            original_height=height,
            output_size=output_size,
            center_crop="yes" if center_crop else "no",
        )

    frames = np.stack(sampled, axis=0).astype(np.uint8)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_npz, frames=frames)

    return ClipResult(
        clip_id=clip_id,
        gloss=gloss,
        source=source,
        split=split,
        input_path=str(input_path),
        output_npz=str(output_npz),
        status="success",
        reason="",
        sampled_frames=num_frames,
        original_frames=total_frames,
        original_width=width,
        original_height=height,
        output_size=output_size,
        center_crop="yes" if center_crop else "no",
    )


def rows_with_limit(rows: list[dict], limit: int) -> Iterable[dict]:
    if limit <= 0:
        return rows
    return rows[:limit]


def main() -> int:
    parser = argparse.ArgumentParser(description="Preprocess final29 videos into fixed RGB clip tensors.")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("dataset/manifests/phase2/final29_manifest_phase2_latest.csv"),
    )
    parser.add_argument("--output-root", type=Path, default=Path("dataset/processed/final29"))
    parser.add_argument("--num-frames", type=int, default=16)
    parser.add_argument("--frame-size", type=int, default=224)
    parser.add_argument("--center-crop", action="store_true")
    parser.add_argument("--limit", type=int, default=0, help="0 means process all usable clips.")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--summary-csv",
        type=Path,
        default=Path("reports/phase3/preprocess_summary.csv"),
    )
    parser.add_argument(
        "--failures-csv",
        type=Path,
        default=Path("reports/phase3/preprocess_failures.csv"),
    )
    parser.add_argument(
        "--metadata-csv",
        type=Path,
        default=Path("dataset/processed/final29/metadata/preprocess_metadata.csv"),
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default="full",
    )
    parser.add_argument(
        "--fallback-search-root",
        type=Path,
        default=Path("dataset/raw/phase2_collected"),
    )
    args = parser.parse_args()

    rows = load_manifest_rows(args.manifest)
    selected_rows = list(rows_with_limit(rows, args.limit))
    rgb_dir = args.output_root / "rgb_clips"

    args.summary_csv.parent.mkdir(parents=True, exist_ok=True)
    args.failures_csv.parent.mkdir(parents=True, exist_ok=True)
    args.metadata_csv.parent.mkdir(parents=True, exist_ok=True)

    if args.dry_run:
        preview = [
            {
                "clip_id": str(r.get("clip_id", "")),
                "gloss": str(r.get("gloss", "")),
                "file_path": str(r.get("file_path", "")),
            }
            for r in selected_rows[: min(20, len(selected_rows))]
        ]
        dry_run_path = args.summary_csv.with_name(f"preprocess_dry_run_{args.run_name}.json")
        dry_run_path.write_text(json.dumps(preview, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"dry_run_count={len(selected_rows)}")
        print(f"dry_run_preview={dry_run_path}")
        return 0

    results: list[ClipResult] = []
    for row in selected_rows:
        results.append(
            process_clip(
                row=row,
                out_dir=rgb_dir,
                num_frames=args.num_frames,
                output_size=args.frame_size,
                center_crop=args.center_crop,
                fallback_search_root=args.fallback_search_root,
            )
        )

    with args.metadata_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "clip_id",
                "gloss",
                "source",
                "split",
                "input_path",
                "output_npz",
                "status",
                "reason",
                "sampled_frames",
                "original_frames",
                "original_width",
                "original_height",
                "output_size",
                "center_crop",
            ],
        )
        writer.writeheader()
        for r in results:
            writer.writerow(r.__dict__)

    failures = [r for r in results if r.status != "success"]
    with args.failures_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["clip_id", "gloss", "source", "input_path", "reason"],
        )
        writer.writeheader()
        for r in failures:
            writer.writerow(
                {
                    "clip_id": r.clip_id,
                    "gloss": r.gloss,
                    "source": r.source,
                    "input_path": r.input_path,
                    "reason": r.reason,
                }
            )

    success = sum(1 for r in results if r.status == "success")
    summary_rows = [
        ["run_name", args.run_name],
        ["manifest", str(args.manifest)],
        ["usable_rows_in_manifest", str(len(rows))],
        ["processed_rows", str(len(selected_rows))],
        ["success_count", str(success)],
        ["failure_count", str(len(failures))],
        ["num_frames", str(args.num_frames)],
        ["frame_size", str(args.frame_size)],
        ["center_crop", "yes" if args.center_crop else "no"],
        ["rgb_output_dir", str(rgb_dir)],
        ["metadata_csv", str(args.metadata_csv)],
        ["failures_csv", str(args.failures_csv)],
    ]
    with args.summary_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["key", "value"])
        writer.writerows(summary_rows)

    print(f"processed_rows={len(selected_rows)}")
    print(f"success_count={success}")
    print(f"failure_count={len(failures)}")
    print(f"metadata_csv={args.metadata_csv}")
    print(f"summary_csv={args.summary_csv}")
    print(f"failures_csv={args.failures_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
