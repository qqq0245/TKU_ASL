from __future__ import annotations

from pathlib import Path

import cv2
from PyQt6.QtCore import QTimer, Qt
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtWidgets import QFrame, QLabel, QSizePolicy, QVBoxLayout

LOCKED_PREVIEW_WIDTH = 640
LOCKED_PREVIEW_HEIGHT = 360


class VideoPreviewWidget(QFrame):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("VideoPreview")
        self._video_path = ""
        self._cap: cv2.VideoCapture | None = None
        self._current_frame = None
        self._fps = 12.0
        self._frame_timer = QTimer(self)
        self._frame_timer.timeout.connect(self._advance_frame)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(6)

        title = QLabel("影片預覽")
        title.setObjectName("SectionTitle")
        layout.addWidget(title)

        self.preview_area = QLabel("選擇影片後，這裡會顯示預覽。")
        self.preview_area.setObjectName("PreviewCanvas")
        self.preview_area.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview_area.setFixedSize(LOCKED_PREVIEW_WIDTH, LOCKED_PREVIEW_HEIGHT)
        self.preview_area.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.preview_area.setWordWrap(True)
        layout.addWidget(self.preview_area, 0, Qt.AlignmentFlag.AlignHCenter)

        self.meta_label = QLabel("尚未選擇檔案")
        self.meta_label.setObjectName("PreviewFileName")
        self.meta_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.meta_label.setWordWrap(True)
        layout.addWidget(self.meta_label)

        self.preview_hint = QLabel("預覽會依視窗大小自動縮放，辨識中也會維持顯示。")
        self.preview_hint.setObjectName("PreviewHint")
        self.preview_hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview_hint.setWordWrap(True)
        layout.addWidget(self.preview_hint)

    def set_video_path(self, path: str) -> None:
        self._stop_preview()
        self._video_path = path
        if not path:
            self._current_frame = None
            self.preview_area.setPixmap(QPixmap())
            self.preview_area.setText("選擇影片後，這裡會顯示預覽。")
            self.meta_label.setText("尚未選擇檔案")
            return

        self._cap = cv2.VideoCapture(path)
        if not self._cap.isOpened():
            self._cap = None
            self._current_frame = None
            self.preview_area.setPixmap(QPixmap())
            self.preview_area.setText("無法讀取這支影片。")
            self.meta_label.setText(Path(path).name)
            return

        fps = float(self._cap.get(cv2.CAP_PROP_FPS) or 0.0)
        self._fps = fps if fps > 1.0 else 12.0
        frame_count = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        duration = (frame_count / self._fps) if frame_count and self._fps else 0.0
        self.meta_label.setText(
            f"{Path(path).name} | {width}x{height} | {duration:.1f}s | {self._fps:.1f} fps"
        )

        ok, frame = self._cap.read()
        if not ok or frame is None:
            self._current_frame = None
            self.preview_area.setPixmap(QPixmap())
            self.preview_area.setText("影片已選取，但無法擷取畫面。")
            return

        self._current_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        self._render_current_frame()
        interval_ms = max(40, int(round(1000.0 / self._fps)))
        self._frame_timer.start(interval_ms)

    def _advance_frame(self) -> None:
        if self._cap is None:
            return
        ok, frame = self._cap.read()
        if not ok or frame is None:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self._cap.read()
            if not ok or frame is None:
                return
        self._current_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        self._render_current_frame()

    def _render_current_frame(self) -> None:
        if self._current_frame is None:
            return
        frame = self._current_frame
        height, width, channels = frame.shape
        bytes_per_line = channels * width
        image = QImage(frame.data, width, height, bytes_per_line, QImage.Format.Format_RGB888).copy()
        pixmap = QPixmap.fromImage(image)
        scaled = pixmap.scaled(
            self.preview_area.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.preview_area.setText("")
        self.preview_area.setPixmap(scaled)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._render_current_frame()

    def _stop_preview(self) -> None:
        self._frame_timer.stop()
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def closeEvent(self, event) -> None:
        self._stop_preview()
        super().closeEvent(event)
