"""
LiveWebcamRunner
================
Runs Core9 rolling inference on a real webcam in a background thread and
also provides an offline video path that reuses the same live-state logic.
"""

from __future__ import annotations

import statistics
import threading
import time
from collections import Counter, deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from landmarks.core19_extractor import (
    extract_frame_landmarks,
    frame_timestamp_ms,
    open_models,
)
from inference.core9_video_inference import _predict, CLASS_NAMES, InferenceConfig
from data.feature_transform import FeatureTransformConfig

_CAP_FRAMES: int = 300
_OVERLAY_BG = (22, 33, 62)
_STATE_COLORS = {
    "IDLE": (140, 140, 140),
    "CANDIDATE": (68, 204, 255),
    "ACCEPTED": (78, 204, 163),
    "COOLDOWN": (255, 204, 68),
}


@dataclass(frozen=True)
class LiveFrameStatus:
    state: str
    display_gloss: str
    candidate_gloss: str
    confidence: float
    stability_ratio: float
    false_trigger_ratio: float
    hand_presence_ratio: float
    pose_presence_ratio: float
    motion_score: float
    hand_present: bool
    pose_present: bool
    raw_frame_count: int
    live_frame_count: int
    valid_landmark_frame_count: int
    min_live_frames_required: int
    dropped_frame_count_recent: int
    dropped_reason_summary: str
    landmarks_ready: bool
    cooldown_remaining: float
    accepted_gloss: str
    status_reason: str
    blocked_by: str


@dataclass
class _RuntimeState:
    landmarks: list[np.ndarray]
    hand_presence_window: deque[int]
    pose_presence_window: deque[int]
    motion_window: deque[float]
    valid_frame_window: deque[int]
    dropped_reason_window: deque[str]
    label_window: deque[str]
    conf_window: deque[float]
    accepted_timeline: deque[str]
    sample_tags: set[str]
    frame_idx: int = 0
    prev_gray: np.ndarray | None = None
    cooldown_until: float = 0.0
    last_preview_sent: float = 0.0
    last_landmarks: np.ndarray | None = None
    raw_frame_count: int = 0
    total_valid_landmark_frames: int = 0
    total_dropped_frames: int = 0
    total_dropped_reason_counts: Counter[str] | None = None
    state_counts: Counter[str] | None = None
    blocked_by_counts: Counter[str] | None = None
    status_reason_counts: Counter[str] | None = None
    accepted_events: list[dict] | None = None
    confidence_values: list[float] | None = None
    stability_values: list[float] | None = None
    false_trigger_values: list[float] | None = None
    motion_values: list[float] | None = None
    hand_presence_values: list[float] | None = None
    pose_presence_values: list[float] | None = None
    landmark_frame_indices: list[int] | None = None
    decision_history: list[dict] | None = None
    statuses_emitted: int = 0
    ever_candidate: bool = False
    ever_accepted: bool = False


class LiveWebcamRunner:
    def __init__(
        self,
        model,
        cfg: InferenceConfig,
        device,
        on_decision: Callable[[str, float, float, float], None],
        on_status: Callable[[dict, np.ndarray], None] | None = None,
        stability_window: int = 10,
        camera_index: int = 0,
        idle_motion_threshold: float = 0.006,
        no_sign_conf_threshold: float = 0.20,
        candidate_min_stability: float = 0.30,
        accepted_min_confidence: float = 0.25,
        cooldown_sec: float = 2.0,
        min_hand_presence_ratio: float = 0.30,
        min_pose_presence_ratio: float = 0.30,
        preview_fps: float = 10.0,
        feature_config: FeatureTransformConfig | None = None,
    ) -> None:
        self._model = model
        self._cfg = cfg
        self._device = device
        self._on_decision = on_decision
        self._on_status = on_status
        self._stability_window = stability_window
        self._camera_index = camera_index
        self._idle_motion_threshold = idle_motion_threshold
        self._no_sign_conf_threshold = no_sign_conf_threshold
        self._candidate_min_stability = candidate_min_stability
        self._accepted_min_confidence = accepted_min_confidence
        self._cooldown_sec = cooldown_sec
        self._min_hand_presence_ratio = min_hand_presence_ratio
        self._min_pose_presence_ratio = min_pose_presence_ratio
        self._preview_interval = 1.0 / max(preview_fps, 1.0)
        self._feature_config = feature_config

        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self.is_running: bool = False
        self.error: str | None = None

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self.error = None
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()
        self.is_running = True

    def stop(self) -> None:
        self._stop_event.set()
        self.is_running = False

    def analyze_video_file(
        self,
        video_path: str | Path,
        *,
        resize_max_dim: int = 1280,
        emit_status: bool = False,
    ) -> dict:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {video_path}")
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        if fps <= 0:
            fps = 30.0
        pose_model, hands_model = open_models()
        try:
            return self._process_stream(
                cap=cap,
                fps=fps,
                pose_model=pose_model,
                hands_model=hands_model,
                resize_max_dim=resize_max_dim,
                allow_stop=False,
                emit_status=emit_status,
                video_path=str(video_path),
            )
        finally:
            pose_model.close()
            hands_model.close()
            cap.release()

    @staticmethod
    def _compute_motion(frame_bgr: np.ndarray, prev_gray: np.ndarray | None) -> tuple[float, np.ndarray]:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        if prev_gray is None:
            return 0.0, gray
        diff = cv2.absdiff(gray, prev_gray)
        motion_score = float(np.mean(diff) / 255.0)
        return motion_score, gray

    @staticmethod
    def _normalized_xy(landmarks: np.ndarray) -> np.ndarray:
        valid = landmarks[:, 3] > 0
        if not np.any(valid):
            return np.zeros((0, 2), dtype=np.float32)
        return landmarks[valid][:, :2]

    @staticmethod
    def _resize_frame(frame_bgr: np.ndarray, max_dim: int | None) -> np.ndarray:
        if not max_dim or max_dim <= 0:
            return frame_bgr
        height, width = frame_bgr.shape[:2]
        current_max = max(height, width)
        if current_max <= max_dim:
            return frame_bgr
        scale = max_dim / current_max
        new_size = (max(1, int(width * scale)), max(1, int(height * scale)))
        return cv2.resize(frame_bgr, new_size, interpolation=cv2.INTER_AREA)

    def _new_runtime_state(self) -> _RuntimeState:
        return _RuntimeState(
            landmarks=[],
            hand_presence_window=deque(maxlen=self._stability_window),
            pose_presence_window=deque(maxlen=self._stability_window),
            motion_window=deque(maxlen=self._stability_window),
            valid_frame_window=deque(maxlen=self._stability_window),
            dropped_reason_window=deque(maxlen=self._stability_window),
            label_window=deque(maxlen=self._stability_window),
            conf_window=deque(maxlen=self._stability_window),
            accepted_timeline=deque(maxlen=5),
            sample_tags=set(),
            last_landmarks=np.zeros((75, 4), dtype=np.float32),
            total_dropped_reason_counts=Counter(),
            state_counts=Counter(),
            blocked_by_counts=Counter(),
            status_reason_counts=Counter(),
            accepted_events=[],
            confidence_values=[],
            stability_values=[],
            false_trigger_values=[],
            motion_values=[],
            hand_presence_values=[],
            pose_presence_values=[],
            landmark_frame_indices=[],
            decision_history=[],
        )

    def _draw_landmarks(self, frame_bgr: np.ndarray, landmarks: np.ndarray) -> np.ndarray:
        out = frame_bgr.copy()
        height, width = out.shape[:2]
        pose = landmarks[:33]
        left = landmarks[33:54]
        right = landmarks[54:75]
        for group, color in ((pose, (255, 170, 120)), (left, (100, 220, 120)), (right, (120, 180, 255))):
            for x, y in self._normalized_xy(group):
                px = int(np.clip(x * width, 0, width - 1))
                py = int(np.clip(y * height, 0, height - 1))
                cv2.circle(out, (px, py), 3, color, -1, lineType=cv2.LINE_AA)
        return out

    def _build_preview_frame(
        self,
        frame_bgr: np.ndarray,
        landmarks: np.ndarray,
        status: LiveFrameStatus,
        accepted_timeline: list[str],
    ) -> np.ndarray:
        preview = self._draw_landmarks(frame_bgr, landmarks)
        state_color = _STATE_COLORS.get(status.state, (220, 220, 220))
        info_lines = [
            f"STATE: {status.state}",
            f"GLOSS: {status.display_gloss}",
            f"CONF: {status.confidence:.2f}",
            f"STAB: {status.stability_ratio:.2f}",
            f"FT: {status.false_trigger_ratio:.2f}",
            f"HAND/Pose: {status.hand_presence_ratio:.2f} / {status.pose_presence_ratio:.2f}",
            f"MOTION: {status.motion_score:.4f}",
            f"RAW/VALID/MIN: {status.raw_frame_count} / {status.valid_landmark_frame_count} / {status.min_live_frames_required}",
            f"DROPPED(win): {status.dropped_frame_count_recent}",
            f"READY: {'yes' if status.landmarks_ready else 'no'}",
            f"REASON: {status.status_reason}",
            f"BLOCKED: {status.blocked_by}",
            f"DROP RSN: {status.dropped_reason_summary}",
        ]
        cv2.rectangle(preview, (0, 0), (preview.shape[1], 245), _OVERLAY_BG, -1)
        cv2.putText(preview, info_lines[0], (16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, state_color, 2, cv2.LINE_AA)
        for idx, line in enumerate(info_lines[1:], start=1):
            cv2.putText(preview, line, (16, 28 + idx * 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (235, 235, 235), 1, cv2.LINE_AA)
        timeline_text = "Accepted: " + (" -> ".join(accepted_timeline[-5:]) if accepted_timeline else "(none)")
        cv2.rectangle(preview, (0, preview.shape[0] - 32), (preview.shape[1], preview.shape[0]), _OVERLAY_BG, -1)
        cv2.putText(preview, timeline_text, (16, preview.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (235, 235, 235), 1, cv2.LINE_AA)
        return preview

    @staticmethod
    def _topk_from_probs(probs: np.ndarray, k: int = 5) -> list[dict[str, float | str]]:
        if probs.size == 0:
            return []
        order = np.argsort(probs)[::-1][:k]
        out: list[dict[str, float | str]] = []
        for idx in order:
            out.append(
                {
                    "label": CLASS_NAMES[int(idx)],
                    "score": float(probs[int(idx)]),
                }
            )
        return out

    @staticmethod
    def _counter_summary(counter: Counter[str]) -> str:
        if not counter:
            return "none"
        return ",".join(f"{k}:{v}" for k, v in counter.most_common())

    def _build_accepted_segment_records(self, runtime: _RuntimeState, *, video_path: str | None, context_n: int = 5) -> list[dict]:
        records: list[dict] = []
        if not runtime.accepted_events:
            return records
        decision_history = runtime.decision_history or []
        for accepted_index, event in enumerate(runtime.accepted_events, start=1):
            decision_idx = int(event.get("decision_event_index", -1))
            if decision_idx < 0 or decision_idx >= len(decision_history):
                continue
            current = decision_history[decision_idx]
            pre = decision_history[max(0, decision_idx - context_n):decision_idx]
            post = decision_history[decision_idx + 1: decision_idx + 1 + context_n]
            state_transition = [f"{item['state']}:{item['top1_label']}@{item['frame_idx']}" for item in (pre + [current] + post)]
            records.append(
                {
                    "video_path": video_path or "",
                    "accepted_index": accepted_index,
                    "accepted_label": current["top1_label"],
                    "accepted_frame_index": current["frame_idx"],
                    "decision_window_start_frame": current["decision_window_start_frame"],
                    "decision_window_end_frame": current["decision_window_end_frame"],
                    "decision_window_frame_count": current["decision_window_frame_count"],
                    "top1": current["topk"][0] if current["topk"] else None,
                    "top3": current["topk"][:3],
                    "top5": current["topk"][:5],
                    "stability_ratio": current["stability_ratio"],
                    "false_trigger_ratio": current["false_trigger_ratio"],
                    "motion_score": current["motion_score"],
                    "hand_presence_ratio": current["hand_presence_ratio"],
                    "pose_presence_ratio": current["pose_presence_ratio"],
                    "blocked_by": current["blocked_by"],
                    "status_reason": current["status_reason"],
                    "state_transition_summary": state_transition,
                    "pre_window_topk": pre,
                    "post_window_topk": post,
                }
            )
        return records

    def _evaluate_state(
        self,
        *,
        candidate_gloss: str,
        confidence: float,
        stability_ratio: float,
        false_trigger_ratio: float,
        hand_presence_ratio: float,
        pose_presence_ratio: float,
        motion_score: float,
        raw_frame_count: int,
        live_frame_count: int,
        valid_landmark_frame_count: int,
        min_live_frames_required: int,
        dropped_frame_count_recent: int,
        dropped_reason_summary: str,
        cooldown_remaining: float,
    ) -> LiveFrameStatus:
        landmarks_ready = valid_landmark_frame_count >= min_live_frames_required
        hand_present = hand_presence_ratio >= self._min_hand_presence_ratio
        pose_present = pose_presence_ratio >= self._min_pose_presence_ratio
        idle_motion = motion_score < self._idle_motion_threshold

        if cooldown_remaining > 0:
            return LiveFrameStatus(
                state="COOLDOWN",
                display_gloss="NO_SIGN",
                candidate_gloss=candidate_gloss,
                confidence=confidence,
                stability_ratio=stability_ratio,
                false_trigger_ratio=false_trigger_ratio,
                hand_presence_ratio=hand_presence_ratio,
                pose_presence_ratio=pose_presence_ratio,
                motion_score=motion_score,
                hand_present=hand_present,
                pose_present=pose_present,
                raw_frame_count=raw_frame_count,
                live_frame_count=live_frame_count,
                valid_landmark_frame_count=valid_landmark_frame_count,
                min_live_frames_required=min_live_frames_required,
                dropped_frame_count_recent=dropped_frame_count_recent,
                dropped_reason_summary=dropped_reason_summary,
                landmarks_ready=landmarks_ready,
                cooldown_remaining=cooldown_remaining,
                accepted_gloss="",
                status_reason="cooldown_active",
                blocked_by="cooldown",
            )

        if not landmarks_ready:
            blocked_by = "need_more_valid_frames"
            if dropped_frame_count_recent > 0:
                blocked_by = f"need_more_valid_frames|recent_drops={dropped_reason_summary}"
            return LiveFrameStatus(
                state="IDLE",
                display_gloss="NO_SIGN",
                candidate_gloss=candidate_gloss,
                confidence=confidence,
                stability_ratio=stability_ratio,
                false_trigger_ratio=false_trigger_ratio,
                hand_presence_ratio=hand_presence_ratio,
                pose_presence_ratio=pose_presence_ratio,
                motion_score=motion_score,
                hand_present=hand_present,
                pose_present=pose_present,
                raw_frame_count=raw_frame_count,
                live_frame_count=live_frame_count,
                valid_landmark_frame_count=valid_landmark_frame_count,
                min_live_frames_required=min_live_frames_required,
                dropped_frame_count_recent=dropped_frame_count_recent,
                dropped_reason_summary=dropped_reason_summary,
                landmarks_ready=False,
                cooldown_remaining=0.0,
                accepted_gloss="",
                status_reason="insufficient_landmarks",
                blocked_by=blocked_by,
            )

        if not hand_present:
            return LiveFrameStatus(
                state="IDLE",
                display_gloss="NO_SIGN",
                candidate_gloss=candidate_gloss,
                confidence=confidence,
                stability_ratio=stability_ratio,
                false_trigger_ratio=false_trigger_ratio,
                hand_presence_ratio=hand_presence_ratio,
                pose_presence_ratio=pose_presence_ratio,
                motion_score=motion_score,
                hand_present=False,
                pose_present=pose_present,
                raw_frame_count=raw_frame_count,
                live_frame_count=live_frame_count,
                valid_landmark_frame_count=valid_landmark_frame_count,
                min_live_frames_required=min_live_frames_required,
                dropped_frame_count_recent=dropped_frame_count_recent,
                dropped_reason_summary=dropped_reason_summary,
                landmarks_ready=landmarks_ready,
                cooldown_remaining=0.0,
                accepted_gloss="",
                status_reason="hands_not_present",
                blocked_by="hand_presence_gate",
            )

        if not pose_present:
            return LiveFrameStatus(
                state="IDLE",
                display_gloss="NO_SIGN",
                candidate_gloss=candidate_gloss,
                confidence=confidence,
                stability_ratio=stability_ratio,
                false_trigger_ratio=false_trigger_ratio,
                hand_presence_ratio=hand_presence_ratio,
                pose_presence_ratio=pose_presence_ratio,
                motion_score=motion_score,
                hand_present=hand_present,
                pose_present=False,
                raw_frame_count=raw_frame_count,
                live_frame_count=live_frame_count,
                valid_landmark_frame_count=valid_landmark_frame_count,
                min_live_frames_required=min_live_frames_required,
                dropped_frame_count_recent=dropped_frame_count_recent,
                dropped_reason_summary=dropped_reason_summary,
                landmarks_ready=landmarks_ready,
                cooldown_remaining=0.0,
                accepted_gloss="",
                status_reason="pose_not_present",
                blocked_by="pose_presence_gate",
            )

        if idle_motion:
            return LiveFrameStatus(
                state="IDLE",
                display_gloss="NO_SIGN",
                candidate_gloss=candidate_gloss,
                confidence=confidence,
                stability_ratio=stability_ratio,
                false_trigger_ratio=false_trigger_ratio,
                hand_presence_ratio=hand_presence_ratio,
                pose_presence_ratio=pose_presence_ratio,
                motion_score=motion_score,
                hand_present=hand_present,
                pose_present=pose_present,
                raw_frame_count=raw_frame_count,
                live_frame_count=live_frame_count,
                valid_landmark_frame_count=valid_landmark_frame_count,
                min_live_frames_required=min_live_frames_required,
                dropped_frame_count_recent=dropped_frame_count_recent,
                dropped_reason_summary=dropped_reason_summary,
                landmarks_ready=landmarks_ready,
                cooldown_remaining=0.0,
                accepted_gloss="",
                status_reason="low_motion_idle",
                blocked_by="motion_gate",
            )

        if confidence < self._no_sign_conf_threshold:
            return LiveFrameStatus(
                state="IDLE",
                display_gloss="NO_SIGN",
                candidate_gloss=candidate_gloss,
                confidence=confidence,
                stability_ratio=stability_ratio,
                false_trigger_ratio=false_trigger_ratio,
                hand_presence_ratio=hand_presence_ratio,
                pose_presence_ratio=pose_presence_ratio,
                motion_score=motion_score,
                hand_present=hand_present,
                pose_present=pose_present,
                raw_frame_count=raw_frame_count,
                live_frame_count=live_frame_count,
                valid_landmark_frame_count=valid_landmark_frame_count,
                min_live_frames_required=min_live_frames_required,
                dropped_frame_count_recent=dropped_frame_count_recent,
                dropped_reason_summary=dropped_reason_summary,
                landmarks_ready=landmarks_ready,
                cooldown_remaining=0.0,
                accepted_gloss="",
                status_reason="low_confidence_no_sign",
                blocked_by="confidence_gate",
            )

        if stability_ratio < self._candidate_min_stability:
            return LiveFrameStatus(
                state="IDLE",
                display_gloss="NO_SIGN",
                candidate_gloss=candidate_gloss,
                confidence=confidence,
                stability_ratio=stability_ratio,
                false_trigger_ratio=false_trigger_ratio,
                hand_presence_ratio=hand_presence_ratio,
                pose_presence_ratio=pose_presence_ratio,
                motion_score=motion_score,
                hand_present=hand_present,
                pose_present=pose_present,
                raw_frame_count=raw_frame_count,
                live_frame_count=live_frame_count,
                valid_landmark_frame_count=valid_landmark_frame_count,
                min_live_frames_required=min_live_frames_required,
                dropped_frame_count_recent=dropped_frame_count_recent,
                dropped_reason_summary=dropped_reason_summary,
                landmarks_ready=landmarks_ready,
                cooldown_remaining=0.0,
                accepted_gloss="",
                status_reason="low_stability_no_sign",
                blocked_by="stability_gate",
            )

        if (
            confidence >= self._accepted_min_confidence
            and stability_ratio >= self._cfg.stability_ratio_min
            and false_trigger_ratio <= self._cfg.false_trigger_ratio_max
        ):
            return LiveFrameStatus(
                state="ACCEPTED",
                display_gloss=candidate_gloss,
                candidate_gloss=candidate_gloss,
                confidence=confidence,
                stability_ratio=stability_ratio,
                false_trigger_ratio=false_trigger_ratio,
                hand_presence_ratio=hand_presence_ratio,
                pose_presence_ratio=pose_presence_ratio,
                motion_score=motion_score,
                hand_present=hand_present,
                pose_present=pose_present,
                raw_frame_count=raw_frame_count,
                live_frame_count=live_frame_count,
                valid_landmark_frame_count=valid_landmark_frame_count,
                min_live_frames_required=min_live_frames_required,
                dropped_frame_count_recent=dropped_frame_count_recent,
                dropped_reason_summary=dropped_reason_summary,
                landmarks_ready=landmarks_ready,
                cooldown_remaining=0.0,
                accepted_gloss=candidate_gloss,
                status_reason="accepted_gate_passed",
                blocked_by="none",
            )

        return LiveFrameStatus(
            state="CANDIDATE",
            display_gloss=candidate_gloss,
            candidate_gloss=candidate_gloss,
            confidence=confidence,
            stability_ratio=stability_ratio,
            false_trigger_ratio=false_trigger_ratio,
            hand_presence_ratio=hand_presence_ratio,
            pose_presence_ratio=pose_presence_ratio,
            motion_score=motion_score,
            hand_present=hand_present,
            pose_present=pose_present,
            raw_frame_count=raw_frame_count,
            live_frame_count=live_frame_count,
            valid_landmark_frame_count=valid_landmark_frame_count,
            min_live_frames_required=min_live_frames_required,
            dropped_frame_count_recent=dropped_frame_count_recent,
            dropped_reason_summary=dropped_reason_summary,
            landmarks_ready=landmarks_ready,
            cooldown_remaining=0.0,
            accepted_gloss="",
            status_reason="candidate_waiting_for_accept",
            blocked_by="accepted_gate_pending",
        )

    def _emit_status(
        self,
        *,
        frame_bgr: np.ndarray,
        landmarks: np.ndarray,
        status: LiveFrameStatus,
        accepted_timeline: list[str],
        runtime: _RuntimeState,
        emit_status: bool,
    ) -> None:
        runtime.statuses_emitted += 1
        runtime.state_counts[status.state] += 1
        runtime.blocked_by_counts[status.blocked_by] += 1
        runtime.status_reason_counts[status.status_reason] += 1
        runtime.motion_values.append(status.motion_score)
        runtime.hand_presence_values.append(status.hand_presence_ratio)
        runtime.pose_presence_values.append(status.pose_presence_ratio)
        if status.confidence > 0.0:
            runtime.confidence_values.append(status.confidence)
        if status.stability_ratio > 0.0:
            runtime.stability_values.append(status.stability_ratio)
        if status.false_trigger_ratio < 1.0:
            runtime.false_trigger_values.append(status.false_trigger_ratio)
        if status.state == "CANDIDATE":
            runtime.ever_candidate = True
        if status.state == "ACCEPTED":
            runtime.ever_candidate = True
            runtime.ever_accepted = True

        if not emit_status or self._on_status is None:
            return
        now = time.monotonic()
        if now - runtime.last_preview_sent < self._preview_interval:
            return
        preview = self._build_preview_frame(frame_bgr, landmarks, status, accepted_timeline)
        payload = asdict(status)
        payload["accepted_timeline"] = list(accepted_timeline[-5:])
        self._on_status(payload, preview)
        runtime.last_preview_sent = now

    @staticmethod
    def _stats(values: list[float]) -> tuple[float, float]:
        if not values:
            return 0.0, 0.0
        return float(sum(values) / len(values)), float(max(values))

    def _finalize_summary(self, runtime: _RuntimeState, *, video_path: str | None) -> dict:
        avg_hand, max_hand = self._stats(runtime.hand_presence_values)
        avg_pose, max_pose = self._stats(runtime.pose_presence_values)
        avg_motion, max_motion = self._stats(runtime.motion_values)
        avg_conf, max_conf = self._stats(runtime.confidence_values)
        avg_stab, max_stab = self._stats(runtime.stability_values)
        idle_no_sign_count = runtime.state_counts.get("IDLE", 0)
        long_idle_no_sign = (
            runtime.statuses_emitted > 0
            and (idle_no_sign_count / runtime.statuses_emitted) >= 0.80
            and not runtime.ever_candidate
        )
        final_accepted_gloss = runtime.accepted_events[-1]["gloss"] if runtime.accepted_events else ""
        accepted_segments = self._build_accepted_segment_records(runtime, video_path=video_path)
        return {
            "video_path": video_path or "",
            "raw_frame_count": runtime.raw_frame_count,
            "valid_landmark_frame_count": runtime.total_valid_landmark_frames,
            "min_live_frames_required": min(self._cfg.min_live_frames, 6),
            "dropped_frame_count_total": runtime.total_dropped_frames,
            "dropped_reason_summary": ",".join(
                f"{k}:{v}" for k, v in runtime.total_dropped_reason_counts.most_common()
            ) if runtime.total_dropped_reason_counts else "none",
            "entered_candidate": runtime.ever_candidate,
            "entered_accepted": runtime.ever_accepted,
            "accepted_count": len(runtime.accepted_events),
            "accepted_gloss_timeline": [f"{e['gloss']}@{e['frame_idx']}" for e in runtime.accepted_events],
            "final_accepted_gloss": final_accepted_gloss,
            "blocked_by_summary": ",".join(
                f"{k}:{v}" for k, v in runtime.blocked_by_counts.most_common()
            ) if runtime.blocked_by_counts else "none",
            "status_reason_summary": ",".join(
                f"{k}:{v}" for k, v in runtime.status_reason_counts.most_common()
            ) if runtime.status_reason_counts else "none",
            "avg_hand_presence_ratio": avg_hand,
            "max_hand_presence_ratio": max_hand,
            "avg_pose_presence_ratio": avg_pose,
            "max_pose_presence_ratio": max_pose,
            "avg_motion_score": avg_motion,
            "max_motion_score": max_motion,
            "avg_confidence": avg_conf,
            "max_confidence": max_conf,
            "avg_stability_ratio": avg_stab,
            "max_stability_ratio": max_stab,
            "long_idle_no_sign": long_idle_no_sign,
            "state_counts": dict(runtime.state_counts),
            "blocked_by_counts": dict(runtime.blocked_by_counts),
            "status_reason_counts": dict(runtime.status_reason_counts),
            "decision_history": runtime.decision_history,
            "accepted_segments": accepted_segments,
        }

    def _process_stream(
        self,
        *,
        cap,
        fps: float,
        pose_model,
        hands_model,
        resize_max_dim: int | None,
        allow_stop: bool,
        emit_status: bool,
        video_path: str | None,
    ) -> dict:
        runtime = self._new_runtime_state()
        min_live_frames_required = min(self._cfg.min_live_frames, 6)

        while True:
            if allow_stop and self._stop_event.is_set():
                break
            ok, frame = cap.read()
            if not ok:
                break

            runtime.raw_frame_count += 1
            frame = self._resize_frame(frame, resize_max_dim)
            motion_score, runtime.prev_gray = self._compute_motion(frame, runtime.prev_gray)
            ts = frame_timestamp_ms(runtime.frame_idx, fps)
            lm, mask = extract_frame_landmarks(frame, pose_model, hands_model, ts, runtime.sample_tags)
            runtime.last_landmarks = lm.astype(np.float32)

            hand_present_now = int(bool(mask[1] or mask[2]))
            pose_present_now = int(bool(mask[0]))
            runtime.hand_presence_window.append(hand_present_now)
            runtime.pose_presence_window.append(pose_present_now)
            runtime.motion_window.append(motion_score)

            valid_landmark_now = int(bool(hand_present_now or pose_present_now))
            if valid_landmark_now:
                runtime.landmarks.append(runtime.last_landmarks)
                runtime.landmark_frame_indices.append(runtime.frame_idx)
                if len(runtime.landmarks) > _CAP_FRAMES:
                    runtime.landmarks = runtime.landmarks[-_CAP_FRAMES:]
                    runtime.landmark_frame_indices = runtime.landmark_frame_indices[-_CAP_FRAMES:]
                runtime.valid_frame_window.append(1)
                runtime.dropped_reason_window.append("kept")
                runtime.total_valid_landmark_frames += 1
            else:
                runtime.valid_frame_window.append(0)
                runtime.dropped_reason_window.append("missing_pose_and_hands")
                runtime.total_dropped_frames += 1
                runtime.total_dropped_reason_counts["missing_pose_and_hands"] += 1

            live_count = len(runtime.landmarks)
            valid_landmark_frame_count = sum(runtime.valid_frame_window)
            candidate_gloss = "NO_SIGN"
            avg_conf = 0.0
            stability = 0.0
            false_trigger = 1.0
            probs = np.array([], dtype=np.float32)

            if (
                live_count >= min_live_frames_required
                and (live_count - min_live_frames_required) % self._cfg.rolling_stride == 0
            ):
                label, conf, probs = _predict(self._model, self._device, runtime.landmarks,
                                              feature_config=self._feature_config)
                runtime.label_window.append(label)
                runtime.conf_window.append(conf)
                labels_list = list(runtime.label_window)
                confs_list = list(runtime.conf_window)
                cnts = Counter(labels_list)
                candidate_gloss, dom_count = cnts.most_common(1)[0]
                stability = dom_count / len(labels_list)
                false_trigger = 1.0 - stability
                dom_confs = [c for lbl, c in zip(labels_list, confs_list) if lbl == candidate_gloss]
                avg_conf = statistics.mean(dom_confs) if dom_confs else conf

            hand_presence_ratio = sum(runtime.hand_presence_window) / max(1, len(runtime.hand_presence_window))
            pose_presence_ratio = sum(runtime.pose_presence_window) / max(1, len(runtime.pose_presence_window))
            motion_ratio = sum(runtime.motion_window) / max(1, len(runtime.motion_window))
            cooldown_remaining = max(0.0, runtime.cooldown_until - time.monotonic())
            dropped_frame_count_recent = len(runtime.valid_frame_window) - valid_landmark_frame_count
            reason_counts = Counter(reason for reason in runtime.dropped_reason_window if reason != "kept")
            dropped_reason_summary = ",".join(
                f"{reason}:{count}" for reason, count in reason_counts.most_common()
            ) if reason_counts else "none"

            status = self._evaluate_state(
                candidate_gloss=candidate_gloss,
                confidence=avg_conf,
                stability_ratio=stability,
                false_trigger_ratio=false_trigger,
                hand_presence_ratio=hand_presence_ratio,
                pose_presence_ratio=pose_presence_ratio,
                motion_score=motion_ratio,
                raw_frame_count=runtime.raw_frame_count,
                live_frame_count=live_count,
                valid_landmark_frame_count=valid_landmark_frame_count,
                min_live_frames_required=min_live_frames_required,
                dropped_frame_count_recent=dropped_frame_count_recent,
                dropped_reason_summary=dropped_reason_summary,
                cooldown_remaining=cooldown_remaining,
            )

            if status.state == "IDLE" and status.status_reason in {"hands_not_present", "pose_not_present"}:
                if dropped_frame_count_recent >= min_live_frames_required:
                    runtime.landmarks.clear()
                    runtime.landmark_frame_indices.clear()
                    runtime.label_window.clear()
                    runtime.conf_window.clear()

            if probs.size > 0:
                decision_frame_indices = runtime.landmark_frame_indices[-min(96, len(runtime.landmark_frame_indices)):]
                runtime.decision_history.append(
                    {
                        "frame_idx": runtime.frame_idx,
                        "decision_window_start_frame": int(decision_frame_indices[0]) if decision_frame_indices else runtime.frame_idx,
                        "decision_window_end_frame": int(decision_frame_indices[-1]) if decision_frame_indices else runtime.frame_idx,
                        "decision_window_frame_count": len(decision_frame_indices),
                        "live_frame_count": live_count,
                        "top1_label": candidate_gloss,
                        "top1_score": float(avg_conf),
                        "topk": self._topk_from_probs(probs, k=5),
                        "stability_ratio": float(stability),
                        "false_trigger_ratio": float(false_trigger),
                        "motion_score": float(motion_ratio),
                        "hand_presence_ratio": float(hand_presence_ratio),
                        "pose_presence_ratio": float(pose_presence_ratio),
                        "state": status.state,
                        "blocked_by": status.blocked_by,
                        "status_reason": status.status_reason,
                    }
                )

            if status.state == "ACCEPTED":
                runtime.accepted_timeline.append(status.accepted_gloss)
                runtime.cooldown_until = time.monotonic() + self._cooldown_sec
                runtime.accepted_events.append(
                    {
                        "gloss": status.accepted_gloss,
                        "frame_idx": runtime.frame_idx,
                        "confidence": status.confidence,
                        "stability_ratio": status.stability_ratio,
                        "false_trigger_ratio": status.false_trigger_ratio,
                        "decision_event_index": len(runtime.decision_history) - 1,
                    }
                )
                self._on_decision(
                    status.accepted_gloss,
                    status.confidence,
                    status.stability_ratio,
                    status.false_trigger_ratio,
                )
                status = LiveFrameStatus(
                    **{
                        **asdict(status),
                        "cooldown_remaining": self._cooldown_sec,
                    }
                )

            self._emit_status(
                frame_bgr=frame,
                landmarks=runtime.last_landmarks,
                status=status,
                accepted_timeline=list(runtime.accepted_timeline),
                runtime=runtime,
                emit_status=emit_status,
            )
            runtime.sample_tags.clear()
            runtime.frame_idx += 1

        return self._finalize_summary(runtime, video_path=video_path)

    def _run_loop(self) -> None:
        cap = cv2.VideoCapture(self._camera_index)
        if not cap.isOpened():
            self.error = f"Cannot open camera index {self._camera_index}"
            self.is_running = False
            return

        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        if fps <= 0:
            fps = 30.0

        pose_model, hands_model = open_models()
        try:
            self._process_stream(
                cap=cap,
                fps=fps,
                pose_model=pose_model,
                hands_model=hands_model,
                resize_max_dim=None,
                allow_stop=True,
                emit_status=True,
                video_path=None,
            )
        finally:
            pose_model.close()
            hands_model.close()
            cap.release()
            self.is_running = False
