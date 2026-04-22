"""Background QThread worker for real-time webcam inference.

Captures frames from the webcam, extracts landmarks, and runs rolling
inference in a background thread. Emits signals for each recognised
frame so the UI can update in real time.

Falls back to the existing mock controller behaviour if the real
model or camera is unavailable.
"""

from __future__ import annotations

import time
from collections import Counter
from typing import Any

import numpy as np
from PyQt6.QtCore import QThread, pyqtSignal
from PyQt6.QtGui import QImage

from app.models.app_state import CandidateResult, LiveSessionState, RecognitionResult
from app.services.inference_service import CLASS_NAME_ZH, CLASS_NAMES, InferenceService

# Lazy imports for heavy dependencies
_cv2: Any = None
_extractor: Any = None


def _lazy_imports():
    global _cv2, _extractor
    if _cv2 is None:
        try:
            import cv2
            _cv2 = cv2
        except ImportError:
            pass
    if _extractor is None:
        try:
            from landmarks.core19_extractor import extract_one_frame
            _extractor = extract_one_frame
        except ImportError:
            pass


class RealtimeInferenceWorker(QThread):
    """Worker thread for real-time webcam inference."""

    state_changed = pyqtSignal(object)   # LiveSessionState
    frame_ready = pyqtSignal(object)     # QImage for camera preview

    def __init__(
        self,
        service: InferenceService,
        camera_index: int = 0,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._service = service
        self._camera_index = camera_index
        self._running = False

        # Rolling window of landmark frames
        self._landmark_buffer: list[np.ndarray] = []
        self._max_buffer = 96
        self._recent_results: list[str] = []

        # Timing / cooldown
        self._predict_interval = 0.3        # seconds between predictions
        self._cooldown_after_result = 1.5   # cooldown after stable result

    def stop(self) -> None:
        self._running = False

    def run(self) -> None:
        _lazy_imports()
        self._running = True
        self._landmark_buffer.clear()

        cap = None
        if _cv2 is not None:
            cap = _cv2.VideoCapture(self._camera_index)
            if not cap.isOpened():
                cap = None

        # If no camera or no cv2, emit one idle state and exit
        if cap is None or _cv2 is None:
            self.state_changed.emit(LiveSessionState(
                running=False,
                status_text="無法開啟攝影機",
                current_result=RecognitionResult(
                    quality_tip="找不到攝影機。請在設定中選擇正確的攝影機。",
                    debug_lines=["cv2 available" if _cv2 else "cv2 not available",
                                 f"camera_index={self._camera_index}"],
                    status_text="攝影機錯誤",
                ),
            ))
            return

        pose_model = None
        hands_model = None
        try:
            pose_model, hands_model = self._service._ensure_mediapipe()
        except Exception:
            pass

        last_predict_time = 0.0
        status = "等待動作"
        last_result = RecognitionResult()
        cooldown_until = 0.0

        try:
            while self._running:
                ret, frame = cap.read()
                if not ret:
                    time.sleep(0.01)
                    continue

                # Convert frame to QImage for display
                self._emit_frame(frame)

                # Extract landmarks from the frame
                lm = self._extract_frame_landmarks(frame, pose_model, hands_model)
                if lm is not None:
                    self._landmark_buffer.append(lm)
                    if len(self._landmark_buffer) > self._max_buffer:
                        self._landmark_buffer = self._landmark_buffer[-self._max_buffer:]

                now = time.monotonic()

                # Cooldown after a stable result
                if now < cooldown_until:
                    status = "請稍候下一次辨識"
                    self.state_changed.emit(LiveSessionState(
                        running=True,
                        status_text=status,
                        current_result=last_result,
                        recent_results=self._recent_results[:4],
                        quality_score=self._quality_score(len(self._landmark_buffer)),
                        quality_tip="系統正在準備下一次辨識。",
                    ))
                    time.sleep(0.05)
                    continue

                # Need enough frames before predicting
                if len(self._landmark_buffer) < 8:
                    status = "等待動作"
                    self.state_changed.emit(LiveSessionState(
                        running=True,
                        status_text=status,
                        current_result=RecognitionResult(
                            debug_lines=[f"frames_collected={len(self._landmark_buffer)}"],
                            status_text="等待動作",
                        ),
                        recent_results=self._recent_results[:4],
                        quality_score=self._quality_score(len(self._landmark_buffer)),
                        quality_tip="請做出手語動作。",
                    ))
                    time.sleep(0.05)
                    continue

                # Throttle predictions
                if now - last_predict_time < self._predict_interval:
                    time.sleep(0.02)
                    continue

                last_predict_time = now

                # Run prediction
                status = "正在辨識"
                label, conf, probs = self._service.predict_landmarks(
                    self._landmark_buffer
                )

                # Build result
                top_indices = np.argsort(probs)[::-1]
                candidates = []
                for idx in top_indices[1:4]:
                    cn = CLASS_NAMES[int(idx)]
                    candidates.append(CandidateResult(
                        label=CLASS_NAME_ZH.get(cn, cn),
                        score=round(float(probs[idx]) * 100, 1),
                    ))

                main_zh = CLASS_NAME_ZH.get(label, label)
                if label != "IDLE" and conf >= 0.25:
                    conf_level = "高" if conf >= 0.80 else "中" if conf >= 0.50 else "低"
                    current_result = RecognitionResult(
                        main_result=main_zh,
                        confidence_level=conf_level,
                        confidence_score=round(conf * 100, 1),
                        candidate_results=candidates,
                        time_range="即時輸入",
                        quality_tip="手勢已捕捉到，請暫時保持姿勢。",
                        debug_lines=[
                            f"label={label} ({main_zh})",
                            f"confidence={conf:.4f}",
                            f"buffer_size={len(self._landmark_buffer)}",
                        ],
                        status_text="正在辨識",
                    )

                    # Check if result is stable enough to commit
                    if conf >= 0.50:
                        status = "辨識完成"
                        current_result.status_text = "辨識完成"
                        current_result.quality_tip = "辨識成功！可稍候再做下一個動作。"
                        if main_zh not in self._recent_results:
                            self._recent_results.insert(0, main_zh)
                        self._landmark_buffer.clear()
                        cooldown_until = now + self._cooldown_after_result
                    last_result = current_result
                else:
                    current_result = RecognitionResult(
                        debug_lines=[
                            f"label={label}",
                            f"confidence={conf:.4f}",
                            "信心度不足，繼續等待",
                        ],
                        status_text="等待動作",
                    )

                self.state_changed.emit(LiveSessionState(
                    running=True,
                    status_text=status,
                    current_result=current_result,
                    recent_results=self._recent_results[:4],
                    quality_score=self._quality_score(len(self._landmark_buffer)),
                    quality_tip=current_result.quality_tip,
                ))

                time.sleep(0.02)

        finally:
            cap.release()
            self.state_changed.emit(LiveSessionState(
                running=False,
                status_text="等待動作",
                current_result=RecognitionResult(),
                recent_results=self._recent_results[:4],
                quality_score=0,
                quality_tip="即時辨識已停止。",
            ))

    # ── Helpers ──────────────────────────────────────────────────────

    def _emit_frame(self, frame: np.ndarray) -> None:
        """Convert BGR frame to QImage and emit."""
        h, w, ch = frame.shape
        rgb = _cv2.cvtColor(frame, _cv2.COLOR_BGR2RGB)
        img = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888)
        self.frame_ready.emit(img.copy())

    def _extract_frame_landmarks(self, frame, pose_model, hands_model) -> np.ndarray | None:
        """Extract landmarks from a single video frame."""
        if _extractor is None or pose_model is None or hands_model is None:
            return None
        try:
            rgb = _cv2.cvtColor(frame, _cv2.COLOR_BGR2RGB)
            result = _extractor(rgb, pose_model, hands_model)
            if result is not None:
                return result
        except Exception:
            pass
        return None

    @staticmethod
    def _quality_score(buffer_len: int) -> int:
        if buffer_len >= 48:
            return 90
        if buffer_len >= 24:
            return 60
        if buffer_len >= 8:
            return 35
        return 10
