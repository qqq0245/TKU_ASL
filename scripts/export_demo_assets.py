from __future__ import annotations

import argparse
import csv
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

TARGET_SENTENCES = [
    ("sentence1", ["STUDENT", "GO", "SCHOOL"]),
    ("sentence2", ["STUDENT", "STUDY", "BOOK"]),
    ("sentence3", ["MOTHER", "DRINK", "WATER"]),
]


def read_manifest(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def pick_clip(rows: list[dict], gloss: str) -> dict | None:
    usable = [r for r in rows if str(r.get("usable", "")).lower() == "yes" and str(r.get("gloss", "")).upper() == gloss]
    pref_order = ["test_self", "test", "val", "train"]
    for split in pref_order:
        cands = [r for r in usable if str(r.get("split", "")) == split]
        cands = [r for r in cands if Path(str(r.get("file_path", ""))).exists()]
        if cands:
            return cands[0]
    return None


def read_frames(video_path: Path, max_frames: int = 40) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(video_path))
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        frames.append(frame)
    cap.release()
    if len(frames) == 0:
        return []
    idx = np.linspace(0, len(frames) - 1, num=min(max_frames, len(frames)), dtype=np.int32)
    return [frames[int(i)] for i in idx]


def main() -> int:
    parser = argparse.ArgumentParser(description="Export sentence-demo assets by stitching existing clips.")
    parser.add_argument("--manifest", type=Path, default=Path("dataset/manifests/phase2/final29_manifest_phase2_latest.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("dataset/processed/final29/demo_inputs"))
    parser.add_argument("--report-csv", type=Path, default=Path("reports/phase7/demo_input_manifest.csv"))
    parser.add_argument("--asset-version", type=str, default="")
    parser.add_argument("--fps", type=float, default=25.0)
    parser.add_argument("--gap-frames", type=int, default=6)
    parser.add_argument("--lead-neutral-frames", type=int, default=8)
    parser.add_argument("--tail-neutral-frames", type=int, default=8)
    parser.add_argument("--pause-mode", choices=["black", "freeze"], default="freeze")
    args = parser.parse_args()

    rows = read_manifest(args.manifest)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.report_csv.parent.mkdir(parents=True, exist_ok=True)
    version = args.asset_version.strip() or datetime.now().strftime("v%Y%m%d_%H%M%S")

    out_rows = []
    for sid, tokens in TARGET_SENTENCES:
        chosen = []
        missing = []
        for tok in tokens:
            row = pick_clip(rows, tok)
            if row is None:
                missing.append(tok)
            else:
                chosen.append(row)

        out_name = f"{sid}_{'_'.join(tokens)}_{version}.mp4"
        out_path = args.out_dir / out_name
        status = "ready"
        notes = ""
        used_clip_ids = []
        used_paths = []
        if missing:
            status = "missing_source_clips"
            notes = ",".join(missing)
        else:
            all_frames = []
            neutral_ref = None
            for i, r in enumerate(chosen):
                vp = Path(str(r["file_path"]))
                frames = read_frames(vp, max_frames=40)
                if len(frames) == 0:
                    status = "decode_failed"
                    notes = f"decode_failed:{vp}"
                    all_frames = []
                    break
                if neutral_ref is None:
                    neutral_ref = frames[0]
                    for _ in range(args.lead_neutral_frames):
                        all_frames.append(neutral_ref.copy())
                if len(all_frames) > 0:
                    if args.pause_mode == "black":
                        gap = np.zeros_like(frames[0])
                    else:
                        gap = frames[0]
                    for _ in range(args.gap_frames):
                        all_frames.append(gap.copy())
                all_frames.extend(frames)
                used_clip_ids.append(str(r["clip_id"]))
                used_paths.append(str(vp))
            if all_frames and neutral_ref is not None:
                for _ in range(args.tail_neutral_frames):
                    all_frames.append(neutral_ref.copy())

            if all_frames:
                h, w = all_frames[0].shape[:2]
                writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (w, h))
                for fr in all_frames:
                    if fr.shape[0] != h or fr.shape[1] != w:
                        fr = cv2.resize(fr, (w, h), interpolation=cv2.INTER_AREA)
                    writer.write(fr)
                writer.release()

        out_rows.append(
            {
                "sentence_id": sid,
                "expected_tokens": " ".join(tokens),
                "status": status,
                "video_path": str(out_path),
                "asset_version": version,
                "source_clip_ids": ";".join(used_clip_ids),
                "source_paths": ";".join(used_paths),
                "notes": notes,
            }
        )

    with args.report_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "sentence_id",
                "expected_tokens",
                "status",
                "video_path",
                "asset_version",
                "source_clip_ids",
                "source_paths",
                "notes",
            ],
        )
        writer.writeheader()
        writer.writerows(out_rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
