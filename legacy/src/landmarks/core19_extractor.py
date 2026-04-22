from __future__ import annotations

import csv
import io
import subprocess
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.core.base_options import BaseOptions

from .core19_manifest_writer import atomic_write_bytes, sha1_file
from .core19_retry_utils import MAX_RETRY_ATTEMPTS, decide_retry
from project_paths import PROJECT_ROOT, normalize_path_fields, resolve_legacy_path


ROOT = PROJECT_ROOT
REPORT_DIR = ROOT / "reports" / "legacy" / "core19"
INPUT_MINIMAL = REPORT_DIR / "core19_round1_landmark_input_minimal.csv"
OUTPUT_ROOT_DRYRUN = ROOT / "outputs" / "landmarks" / "core19_round1_dryrun"
MODEL_CACHE_DIR = ROOT / "artifacts" / "mediapipe_models"

SPEC_VERSION = "core19_landmark_v1.2"
EXTRACTOR_VERSION = "core19_extract_landmarks_round1_v0.1"
MAX_FRAMES_PER_SAMPLE = 192
DEFAULT_FPS_FALLBACK = 30.0
POSE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
)
HAND_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)
ALLOWED_NOTE_TAGS = {
    "end_clamped_to_video_length",
    "possible_handedness_swap",
    "single_hand_only",
    "low_landmark_nonempty_ratio",
    "retry_recovered",
}

RESULT_MANIFEST_FIELDS = [
    "sample_id",
    "gloss",
    "class_index_19",
    "experiment_split",
    "local_path",
    "landmark_output_path",
    "extraction_status",
    "extractor_version",
    "spec_version",
    "mediapipe_version",
    "code_commit",
    "retry_count",
    "last_error_type",
    "fps_reported",
    "frame_count_raw_total",
    "frame_count_read",
    "frame_count_after_sampling",
    "frame_count_extracted",
    "frame_index_start_used",
    "frame_index_end_used",
    "frame_sampling_policy",
    "decoded_frame_ratio",
    "landmark_nonempty_frame_ratio",
    "missing_left_hand_ratio",
    "missing_right_hand_ratio",
    "missing_hand_ratio",
    "output_sha1",
    "note_tags",
]

FAILURE_LOG_FIELDS = [
    "sample_id",
    "gloss",
    "experiment_split",
    "local_path",
    "last_error_type",
    "failure_reason",
    "retry_count",
    "note_tags",
]

RETRY_LOG_FIELDS = [
    "sample_id",
    "gloss",
    "experiment_split",
    "retry_count",
    "last_error_type",
    "final_status",
]


@dataclass
class ExtractionConfig:
    output_root: Path
    code_commit: str
    mediapipe_version: str
    max_frames_per_sample: int = MAX_FRAMES_PER_SAMPLE


def get_code_commit() -> str:
    try:
        proc = subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
        return proc.stdout.strip() or "unavailable"
    except Exception:
        return "unavailable"


def load_minimal_input(path: Path = INPUT_MINIMAL) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return [normalize_path_fields(row) for row in csv.DictReader(f)]


def parse_int(value: Any, default: int | None = None) -> int | None:
    try:
        return int(str(value).strip())
    except Exception:
        return default


def normalize_manifest_index(value: int | None) -> int | None:
    if value is None:
        return None
    return value - 1 if value >= 1 else value


def compute_uniform_indices(raw_total: int, max_frames: int) -> np.ndarray:
    if raw_total <= 0:
        return np.array([], dtype=np.int32)
    if raw_total <= max_frames:
        return np.arange(raw_total, dtype=np.int32)
    out: list[int] = []
    used: set[int] = set()
    last_valid = raw_total - 1
    for i in range(max_frames):
        idx = int(round(i * last_valid / (max_frames - 1)))
        while idx in used and idx < last_valid:
            idx += 1
        if idx in used:
            idx = max(j for j in range(last_valid, -1, -1) if j not in used)
        used.add(idx)
        out.append(idx)
    out.sort()
    out[0] = 0
    out[-1] = last_valid
    for i in range(1, len(out)):
        if out[i] <= out[i - 1]:
            out[i] = min(last_valid, out[i - 1] + 1)
    out[-1] = last_valid
    return np.array(out, dtype=np.int32)


def serialize_npz_bytes(landmarks: np.ndarray, mask: np.ndarray, frame_indices: np.ndarray) -> bytes:
    bio = io.BytesIO()
    np.savez_compressed(
        bio,
        landmarks=landmarks.astype(np.float32, copy=False),
        mask=mask.astype(np.uint8, copy=False),
        frame_indices=frame_indices.astype(np.int32, copy=False),
    )
    return bio.getvalue()


def whitelist_note_tags(tags: set[str]) -> str:
    return ";".join(sorted(tag for tag in tags if tag in ALLOWED_NOTE_TAGS))


def build_output_path(cfg: ExtractionConfig, sample: dict[str, str]) -> Path:
    return cfg.output_root / sample["experiment_split"] / sample["gloss"] / f"{sample['sample_id']}.npz"


def ensure_task_model(dst: Path, url: str) -> Path:
    if dst.exists() and dst.stat().st_size > 0:
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=120) as resp:
        payload = resp.read()
    atomic_write_bytes(dst, payload)
    return dst


def open_models():
    pose_model_path = ensure_task_model(MODEL_CACHE_DIR / "pose_landmarker_lite.task", POSE_MODEL_URL)
    hand_model_path = ensure_task_model(MODEL_CACHE_DIR / "hand_landmarker.task", HAND_MODEL_URL)
    pose = vision.PoseLandmarker.create_from_options(
        vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(pose_model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            output_segmentation_masks=False,
        )
    )
    hands = vision.HandLandmarker.create_from_options(
        vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(hand_model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
    )
    return pose, hands


def assign_hand(label: str, hand_landmarks: list[Any], left_arr: np.ndarray, right_arr: np.ndarray, tags: set[str]) -> None:
    target = None
    label = label.lower()
    if label == "left":
        if np.any(left_arr[:, 3] > 0):
            tags.add("possible_handedness_swap")
            if not np.any(right_arr[:, 3] > 0):
                target = right_arr
        else:
            target = left_arr
    elif label == "right":
        if np.any(right_arr[:, 3] > 0):
            tags.add("possible_handedness_swap")
            if not np.any(left_arr[:, 3] > 0):
                target = left_arr
        else:
            target = right_arr
    if target is None:
        return
    for idx, lm in enumerate(hand_landmarks[:21]):
        target[idx, 0] = lm.x
        target[idx, 1] = lm.y
        target[idx, 2] = lm.z
        target[idx, 3] = 1.0


def frame_timestamp_ms(frame_idx: int, fps_reported: float) -> int:
    fps = fps_reported if fps_reported > 0 else DEFAULT_FPS_FALLBACK
    return int(round((frame_idx * 1000.0) / fps))


def extract_frame_landmarks(
    frame_bgr: np.ndarray,
    pose_model,
    hands_model,
    timestamp_ms: int,
    sample_tags: set[str],
) -> tuple[np.ndarray, np.ndarray]:
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
    pose_res = pose_model.detect_for_video(mp_image, timestamp_ms)
    hands_res = hands_model.detect_for_video(mp_image, timestamp_ms)

    pose_arr = np.zeros((33, 4), dtype=np.float32)
    left_arr = np.zeros((21, 4), dtype=np.float32)
    right_arr = np.zeros((21, 4), dtype=np.float32)

    if pose_res.pose_landmarks:
        for idx, lm in enumerate(pose_res.pose_landmarks[0][:33]):
            pose_arr[idx, 0] = lm.x
            pose_arr[idx, 1] = lm.y
            pose_arr[idx, 2] = lm.z
            pose_arr[idx, 3] = float(getattr(lm, "visibility", 0.0) or 0.0)

    if hands_res.hand_landmarks and hands_res.handedness:
        for hand_lms, handedness in zip(hands_res.hand_landmarks, hands_res.handedness):
            label = handedness[0].category_name if handedness else ""
            assign_hand(label, hand_lms, left_arr, right_arr, sample_tags)

    pose_present = 1 if int(np.count_nonzero(pose_arr[:, 3] > 0)) >= 5 else 0
    left_present = 1 if int(np.count_nonzero(left_arr[:, 3] > 0)) >= 3 else 0
    right_present = 1 if int(np.count_nonzero(right_arr[:, 3] > 0)) >= 3 else 0

    landmarks = np.concatenate([pose_arr, left_arr, right_arr], axis=0)
    mask = np.array([pose_present, left_present, right_present], dtype=np.uint8)
    return landmarks, mask


def evaluate_status(
    frame_count_raw_total: int,
    frame_count_read: int,
    frame_count_extracted: int,
    masks: np.ndarray,
    landmarks: np.ndarray,
    tags: set[str],
) -> tuple[str, str, dict[str, float]]:
    decoded_frame_ratio = (frame_count_read / frame_count_raw_total) if frame_count_raw_total > 0 else 0.0
    nonempty_landmark_frames = int(np.count_nonzero(np.any(masks == 1, axis=1))) if frame_count_extracted > 0 else 0
    left_hand_missing_frames = int(np.count_nonzero(masks[:, 1] == 0)) if frame_count_extracted > 0 else 0
    right_hand_missing_frames = int(np.count_nonzero(masks[:, 2] == 0)) if frame_count_extracted > 0 else 0
    frames_with_any_hand_missing = int(np.count_nonzero((masks[:, 1] == 0) | (masks[:, 2] == 0))) if frame_count_extracted > 0 else 0

    landmark_nonempty_frame_ratio = (nonempty_landmark_frames / frame_count_extracted) if frame_count_extracted > 0 else 0.0
    missing_left_hand_ratio = (left_hand_missing_frames / frame_count_extracted) if frame_count_extracted > 0 else 0.0
    missing_right_hand_ratio = (right_hand_missing_frames / frame_count_extracted) if frame_count_extracted > 0 else 0.0
    missing_hand_ratio = (frames_with_any_hand_missing / frame_count_extracted) if frame_count_extracted > 0 else 0.0

    metrics = {
        "decoded_frame_ratio": decoded_frame_ratio,
        "landmark_nonempty_frame_ratio": landmark_nonempty_frame_ratio,
        "missing_left_hand_ratio": missing_left_hand_ratio,
        "missing_right_hand_ratio": missing_right_hand_ratio,
        "missing_hand_ratio": missing_hand_ratio,
    }

    if frame_count_extracted < 8:
        return "failure", "too_short_sequence", metrics
    if decoded_frame_ratio < 0.5:
        return "failure", "decoded_frame_ratio_below_failure_threshold", metrics
    if 0.5 <= decoded_frame_ratio < 0.8:
        return "retry", "decoded_frame_ratio_retry_band", metrics
    if landmark_nonempty_frame_ratio < 0.3:
        return "failure", "landmark_nonempty_frame_ratio_below_failure_threshold", metrics
    if 0.3 <= landmark_nonempty_frame_ratio < 0.6:
        tags.add("low_landmark_nonempty_ratio")

    pose_all_zero = bool(np.all(landmarks[:, :33, :] == 0)) if frame_count_extracted > 0 else True
    all_zero = bool(np.all(landmarks == 0)) if frame_count_extracted > 0 else True
    if pose_all_zero:
        return "failure", "pose_all_zero", metrics
    if all_zero:
        return "failure", "all_landmarks_zero", metrics

    if missing_left_hand_ratio == 1.0 and missing_right_hand_ratio < 1.0:
        tags.add("single_hand_only")
    if missing_right_hand_ratio == 1.0 and missing_left_hand_ratio < 1.0:
        tags.add("single_hand_only")

    return "success", "none", metrics


def build_failure_manifest(
    sample: dict[str, str],
    cfg: ExtractionConfig,
    last_error_type: str,
    fps_reported: float = 0.0,
    raw_total: int = 0,
) -> dict[str, str]:
    return {
        "sample_id": sample["sample_id"],
        "gloss": sample["gloss"],
        "class_index_19": sample["class_index_19"],
        "experiment_split": sample["experiment_split"],
        "local_path": sample["local_path"],
        "landmark_output_path": "",
        "extraction_status": "failure",
        "extractor_version": EXTRACTOR_VERSION,
        "spec_version": SPEC_VERSION,
        "mediapipe_version": cfg.mediapipe_version,
        "code_commit": cfg.code_commit,
        "retry_count": "0",
        "last_error_type": last_error_type,
        "fps_reported": f"{fps_reported:.6f}",
        "frame_count_raw_total": str(raw_total),
        "frame_count_read": "0",
        "frame_count_after_sampling": "0",
        "frame_count_extracted": "0",
        "frame_index_start_used": "",
        "frame_index_end_used": "",
        "frame_sampling_policy": "",
        "decoded_frame_ratio": "0.000000",
        "landmark_nonempty_frame_ratio": "0.000000",
        "missing_left_hand_ratio": "0.000000",
        "missing_right_hand_ratio": "0.000000",
        "missing_hand_ratio": "0.000000",
        "output_sha1": "",
        "note_tags": "",
    }


def extract_once(sample: dict[str, str], cfg: ExtractionConfig) -> tuple[dict[str, str], str]:
    sample_tags: set[str] = set()
    output_path = build_output_path(cfg, sample)
    sample_local_path = str(resolve_legacy_path(sample["local_path"]))
    cap = cv2.VideoCapture(sample_local_path)
    if not cap.isOpened():
        return build_failure_manifest(sample, cfg, "video_open_failed"), "video_open_failed"

    frame_count_raw_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps_reported = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    last_valid_frame = frame_count_raw_total - 1
    clip_type = sample["clip_boundary_type"]

    if frame_count_raw_total <= 0:
        cap.release()
        return build_failure_manifest(sample, cfg, "zero_raw_frames", fps_reported, frame_count_raw_total), "zero_raw_frames"

    if clip_type == "bounded_from_manifest":
        start = normalize_manifest_index(parse_int(sample["clip_start_frame"], -1))
        end = normalize_manifest_index(parse_int(sample["clip_end_frame"], -1))
        if start is None or end is None or start < 0 or end < start:
            cap.release()
            return build_failure_manifest(sample, cfg, "invalid_frame_range", fps_reported, frame_count_raw_total), "invalid_frame_range"
        if start > last_valid_frame:
            cap.release()
            return build_failure_manifest(sample, cfg, "start_beyond_video_length", fps_reported, frame_count_raw_total), "start_beyond_video_length"
        if end > last_valid_frame:
            end = last_valid_frame
            sample_tags.add("end_clamped_to_video_length")
        frame_indices = np.arange(start, end + 1, dtype=np.int32)
        frame_index_start_used = int(frame_indices[0])
        frame_index_end_used = int(frame_indices[-1])
        frame_sampling_policy = "keep_all_frames"
    elif clip_type == "full_video_fallback":
        frame_indices = compute_uniform_indices(frame_count_raw_total, cfg.max_frames_per_sample)
        frame_index_start_used = int(frame_indices[0]) if len(frame_indices) else 0
        frame_index_end_used = int(frame_indices[-1]) if len(frame_indices) else -1
        frame_sampling_policy = "keep_all_frames" if frame_count_raw_total <= cfg.max_frames_per_sample else "uniform_subsample_to_max_frames"
    else:
        cap.release()
        return build_failure_manifest(sample, cfg, "unavailable_boundary_holdout", fps_reported, frame_count_raw_total), "unavailable_boundary_holdout"

    frame_count_after_sampling = int(len(frame_indices))
    target_ptr = 0
    extracted_landmarks: list[np.ndarray] = []
    extracted_masks: list[np.ndarray] = []
    used_indices: list[int] = []
    frame_count_read = 0

    pose_model, hands_model = open_models()
    current_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_count_read += 1
        while target_ptr < frame_count_after_sampling and frame_indices[target_ptr] < current_idx:
            target_ptr += 1
        if target_ptr < frame_count_after_sampling and frame_indices[target_ptr] == current_idx:
            timestamp_ms = frame_timestamp_ms(current_idx, fps_reported)
            frame_landmarks, frame_mask = extract_frame_landmarks(
                frame,
                pose_model,
                hands_model,
                timestamp_ms,
                sample_tags,
            )
            extracted_landmarks.append(frame_landmarks)
            extracted_masks.append(frame_mask)
            used_indices.append(current_idx)
            target_ptr += 1
        current_idx += 1

    cap.release()
    pose_model.close()
    hands_model.close()

    if extracted_landmarks:
        landmarks_arr = np.stack(extracted_landmarks).astype(np.float32)
        masks_arr = np.stack(extracted_masks).astype(np.uint8)
        frame_indices_used = np.array(used_indices, dtype=np.int32)
    else:
        landmarks_arr = np.zeros((0, 75, 4), dtype=np.float32)
        masks_arr = np.zeros((0, 3), dtype=np.uint8)
        frame_indices_used = np.zeros((0,), dtype=np.int32)

    frame_count_extracted = int(len(frame_indices_used))
    status, last_error_type, metrics = evaluate_status(
        frame_count_raw_total,
        frame_count_read,
        frame_count_extracted,
        masks_arr,
        landmarks_arr,
        sample_tags,
    )

    output_sha1 = ""
    landmark_output_path = ""
    if status == "success":
        payload = serialize_npz_bytes(landmarks_arr, masks_arr, frame_indices_used)
        atomic_write_bytes(output_path, payload)
        output_sha1 = sha1_file(output_path)
        landmark_output_path = str(output_path)

    row = {
        "sample_id": sample["sample_id"],
        "gloss": sample["gloss"],
        "class_index_19": sample["class_index_19"],
        "experiment_split": sample["experiment_split"],
        "local_path": sample_local_path,
        "landmark_output_path": landmark_output_path,
        "extraction_status": status,
        "extractor_version": EXTRACTOR_VERSION,
        "spec_version": SPEC_VERSION,
        "mediapipe_version": cfg.mediapipe_version,
        "code_commit": cfg.code_commit,
        "retry_count": "0",
        "last_error_type": last_error_type,
        "fps_reported": f"{fps_reported:.6f}",
        "frame_count_raw_total": str(frame_count_raw_total),
        "frame_count_read": str(frame_count_read),
        "frame_count_after_sampling": str(frame_count_after_sampling),
        "frame_count_extracted": str(frame_count_extracted),
        "frame_index_start_used": str(frame_index_start_used),
        "frame_index_end_used": str(frame_index_end_used),
        "frame_sampling_policy": frame_sampling_policy,
        "decoded_frame_ratio": f"{metrics['decoded_frame_ratio']:.6f}",
        "landmark_nonempty_frame_ratio": f"{metrics['landmark_nonempty_frame_ratio']:.6f}",
        "missing_left_hand_ratio": f"{metrics['missing_left_hand_ratio']:.6f}",
        "missing_right_hand_ratio": f"{metrics['missing_right_hand_ratio']:.6f}",
        "missing_hand_ratio": f"{metrics['missing_hand_ratio']:.6f}",
        "output_sha1": output_sha1,
        "note_tags": whitelist_note_tags(sample_tags),
    }
    return row, last_error_type


def run_sample_with_retries(sample: dict[str, str], cfg: ExtractionConfig) -> tuple[dict[str, str], list[dict[str, str]]]:
    retry_rows: list[dict[str, str]] = []
    retry_count = 0
    while True:
        result_row, last_error_type = extract_once(sample, cfg)
        result_row["retry_count"] = str(retry_count)
        decision = decide_retry(result_row["extraction_status"], retry_count)
        if decision.should_retry:
            retry_rows.append(
                {
                    "sample_id": sample["sample_id"],
                    "gloss": sample["gloss"],
                    "experiment_split": sample["experiment_split"],
                    "retry_count": str(decision.retry_count),
                    "last_error_type": last_error_type,
                    "final_status": "retry_pending",
                }
            )
            retry_count = decision.retry_count
            continue
        if result_row["extraction_status"] == "success" and retry_count > 0:
            tags = set(filter(None, result_row["note_tags"].split(";")))
            tags.add("retry_recovered")
            result_row["note_tags"] = whitelist_note_tags(tags)
        if decision.final_status == "failure" and result_row["extraction_status"] == "retry":
            result_row["extraction_status"] = "failure"
            result_row["last_error_type"] = last_error_type
            result_row["retry_count"] = str(retry_count)
        if retry_count > 0:
            retry_rows.append(
                {
                    "sample_id": sample["sample_id"],
                    "gloss": sample["gloss"],
                    "experiment_split": sample["experiment_split"],
                    "retry_count": str(retry_count),
                    "last_error_type": result_row["last_error_type"],
                    "final_status": result_row["extraction_status"],
                }
            )
        return result_row, retry_rows


def validate_result_row(row: dict[str, str]) -> list[str]:
    errors: list[str] = []
    if row["note_tags"]:
        bad = [t for t in row["note_tags"].split(";") if t not in ALLOWED_NOTE_TAGS]
        if bad:
            errors.append(f"invalid_note_tags:{','.join(bad)}")
    return errors
