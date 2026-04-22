from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import mediapipe as mp
import numpy as np

POSE_POINTS = 33
HAND_POINTS = 21
TOTAL_POINTS = POSE_POINTS + HAND_POINTS + HAND_POINTS  # pose + left + right = 75
FEATURE_DIM = 4  # x, y, z, visibility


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


def load_frames_from_video(video_path: Path, num_frames: int) -> np.ndarray:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError("decode_open_failed")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    idxs = sample_indices(total, num_frames)
    frames = []
    for idx in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame = cap.read()
        if not ok or frame is None:
            frames.append(np.zeros((224, 224, 3), dtype=np.uint8))
            continue
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame = cv2.resize(frame, (224, 224), interpolation=cv2.INTER_AREA)
        frames.append(frame)
    cap.release()
    return np.stack(frames, axis=0).astype(np.uint8)


def load_frames_from_npz(npz_path: Path) -> np.ndarray:
    if not npz_path.exists():
        raise RuntimeError("rgb_npz_missing")
    payload = np.load(npz_path)
    if "frames" not in payload:
        raise RuntimeError("rgb_npz_missing_frames_key")
    frames = payload["frames"]
    if frames.ndim != 4 or frames.shape[-1] != 3:
        raise RuntimeError("rgb_npz_invalid_shape")
    return frames.astype(np.uint8)


def fill_landmarks(
    output: np.ndarray,
    mask: np.ndarray,
    frame_idx: int,
    start_idx: int,
    landmarks,
    default_visibility: float,
) -> None:
    if landmarks is None:
        return
    pts = landmarks.landmark
    for i, lm in enumerate(pts):
        p = start_idx + i
        if p >= TOTAL_POINTS:
            break
        output[frame_idx, p, 0] = lm.x
        output[frame_idx, p, 1] = lm.y
        output[frame_idx, p, 2] = lm.z
        output[frame_idx, p, 3] = getattr(lm, "visibility", default_visibility)
        mask[frame_idx, p] = 1


def normalize_sequence(seq: np.ndarray, mask: np.ndarray) -> np.ndarray:
    # Normalize around shoulder midpoint to reduce camera shift variance.
    normalized = seq.copy()
    for t in range(normalized.shape[0]):
        left_shoulder = normalized[t, 11]
        right_shoulder = normalized[t, 12]
        ls_ok = mask[t, 11] == 1
        rs_ok = mask[t, 12] == 1
        if ls_ok and rs_ok:
            center = 0.5 * (left_shoulder[:3] + right_shoulder[:3])
            scale = np.linalg.norm(left_shoulder[:2] - right_shoulder[:2])
            if scale < 1e-4:
                scale = 1.0
        else:
            visible = normalized[t, mask[t] == 1, :3]
            if visible.size == 0:
                continue
            center = visible.mean(axis=0)
            span = np.max(visible[:, :2], axis=0) - np.min(visible[:, :2], axis=0)
            scale = float(np.linalg.norm(span))
            if scale < 1e-4:
                scale = 1.0
        normalized[t, :, :3] = (normalized[t, :, :3] - center) / scale
    return normalized


@dataclass
class SkeletonResult:
    clip_id: str
    gloss: str
    source: str
    split: str
    input_path: str
    output_npz: str
    status: str
    reason: str
    num_frames: int
    valid_points: int
    valid_ratio: float


def extract_single_clip(
    row: dict,
    skeleton_dir: Path,
    input_mode: str,
    rgb_dir: Path,
    num_frames: int,
    detector,
) -> SkeletonResult:
    clip_id = str(row.get("clip_id", "")).strip()
    gloss = str(row.get("gloss", "")).strip().upper()
    source = str(row.get("source", "")).strip()
    split = str(row.get("split", "")).strip()
    video_path = Path(str(row.get("file_path", "")).strip())
    output_path = skeleton_dir / f"{clip_id}.npz"

    try:
        if input_mode == "rgb_npz":
            frames = load_frames_from_npz(rgb_dir / f"{clip_id}.npz")
        else:
            frames = load_frames_from_video(video_path=video_path, num_frames=num_frames)
    except Exception as exc:  # noqa: BLE001
        return SkeletonResult(
            clip_id=clip_id,
            gloss=gloss,
            source=source,
            split=split,
            input_path=str(video_path),
            output_npz=str(output_path),
            status="failed",
            reason=str(exc),
            num_frames=0,
            valid_points=0,
            valid_ratio=0.0,
        )

    if frames.shape[0] != num_frames:
        # enforce fixed length for downstream models
        if frames.shape[0] > num_frames:
            frames = frames[:num_frames]
        else:
            pad = np.repeat(frames[-1][None, ...], repeats=(num_frames - frames.shape[0]), axis=0)
            frames = np.concatenate([frames, pad], axis=0)

    seq = np.zeros((num_frames, TOTAL_POINTS, FEATURE_DIM), dtype=np.float32)
    mask = np.zeros((num_frames, TOTAL_POINTS), dtype=np.uint8)

    for t in range(num_frames):
        frame = frames[t]
        result = detector.process(frame)
        fill_landmarks(seq, mask, t, 0, result.pose_landmarks, 0.0)
        fill_landmarks(seq, mask, t, POSE_POINTS, result.left_hand_landmarks, 1.0)
        fill_landmarks(seq, mask, t, POSE_POINTS + HAND_POINTS, result.right_hand_landmarks, 1.0)

    valid_points = int(mask.sum())
    total_points = int(mask.size)
    valid_ratio = float(valid_points / total_points) if total_points > 0 else 0.0
    if valid_points == 0:
        return SkeletonResult(
            clip_id=clip_id,
            gloss=gloss,
            source=source,
            split=split,
            input_path=str(video_path),
            output_npz=str(output_path),
            status="failed",
            reason="no_landmarks_detected",
            num_frames=num_frames,
            valid_points=0,
            valid_ratio=0.0,
        )

    seq = normalize_sequence(seq, mask)
    skeleton_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, skeleton=seq, mask=mask)

    return SkeletonResult(
        clip_id=clip_id,
        gloss=gloss,
        source=source,
        split=split,
        input_path=str(video_path),
        output_npz=str(output_path),
        status="success",
        reason="",
        num_frames=num_frames,
        valid_points=valid_points,
        valid_ratio=valid_ratio,
    )


def rows_with_limit(rows: list[dict], limit: int) -> Iterable[dict]:
    if limit <= 0:
        return rows
    return rows[:limit]


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract normalized skeleton sequences for final29 clips.")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("dataset/manifests/phase2/final29_manifest_phase2_latest.csv"),
    )
    parser.add_argument("--output-root", type=Path, default=Path("dataset/processed/final29"))
    parser.add_argument("--input-mode", choices=["manifest", "rgb_npz"], default="rgb_npz")
    parser.add_argument("--num-frames", type=int, default=16)
    parser.add_argument("--limit", type=int, default=0, help="0 means process all usable clips.")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--summary-csv",
        type=Path,
        default=Path("reports/phase3/skeleton_extraction_summary.csv"),
    )
    parser.add_argument(
        "--failures-csv",
        type=Path,
        default=Path("reports/phase3/skeleton_failures.csv"),
    )
    parser.add_argument(
        "--metadata-csv",
        type=Path,
        default=Path("dataset/processed/final29/metadata/skeleton_metadata.csv"),
    )
    parser.add_argument("--run-name", type=str, default="full")
    args = parser.parse_args()

    rows = load_manifest_rows(args.manifest)
    selected_rows = list(rows_with_limit(rows, args.limit))
    rgb_dir = args.output_root / "rgb_clips"
    skeleton_dir = args.output_root / "skeleton"

    args.summary_csv.parent.mkdir(parents=True, exist_ok=True)
    args.failures_csv.parent.mkdir(parents=True, exist_ok=True)
    args.metadata_csv.parent.mkdir(parents=True, exist_ok=True)

    if args.dry_run:
        dry_run_path = args.summary_csv.with_name(f"skeleton_dry_run_{args.run_name}.csv")
        with dry_run_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["clip_id", "gloss", "source", "file_path"])
            writer.writeheader()
            for r in selected_rows[: min(20, len(selected_rows))]:
                writer.writerow(
                    {
                        "clip_id": r.get("clip_id", ""),
                        "gloss": r.get("gloss", ""),
                        "source": r.get("source", ""),
                        "file_path": r.get("file_path", ""),
                    }
                )
        print(f"dry_run_count={len(selected_rows)}")
        print(f"dry_run_preview={dry_run_path}")
        return 0

    mp_holistic = mp.solutions.holistic
    results: list[SkeletonResult] = []
    with mp_holistic.Holistic(
        static_image_mode=False,
        model_complexity=1,
        smooth_landmarks=True,
        enable_segmentation=False,
        refine_face_landmarks=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as detector:
        for row in selected_rows:
            results.append(
                extract_single_clip(
                    row=row,
                    skeleton_dir=skeleton_dir,
                    input_mode=args.input_mode,
                    rgb_dir=rgb_dir,
                    num_frames=args.num_frames,
                    detector=detector,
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
                "num_frames",
                "valid_points",
                "valid_ratio",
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
    mean_valid_ratio = (
        float(np.mean([r.valid_ratio for r in results if r.status == "success"])) if success > 0 else 0.0
    )
    summary_rows = [
        ["run_name", args.run_name],
        ["manifest", str(args.manifest)],
        ["input_mode", args.input_mode],
        ["usable_rows_in_manifest", str(len(rows))],
        ["processed_rows", str(len(selected_rows))],
        ["success_count", str(success)],
        ["failure_count", str(len(failures))],
        ["num_frames", str(args.num_frames)],
        ["mean_valid_ratio_success", f"{mean_valid_ratio:.6f}"],
        ["skeleton_output_dir", str(skeleton_dir)],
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
    print(f"mean_valid_ratio_success={mean_valid_ratio:.6f}")
    print(f"metadata_csv={args.metadata_csv}")
    print(f"summary_csv={args.summary_csv}")
    print(f"failures_csv={args.failures_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
