from __future__ import annotations

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QColor, QPainter, QPen
from PyQt6.QtWidgets import QFrame, QLabel, QVBoxLayout


class CameraPreviewWidget(QFrame):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("CameraPreview")
        self._show_skeleton = False
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        label = QLabel("相機預覽")
        label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        label.setObjectName("CameraPreviewLabel")
        layout.addWidget(label)

    def set_show_skeleton(self, enabled: bool) -> None:
        self._show_skeleton = enabled
        self.update()

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        border_pen = QPen(QColor("#0058be"))
        border_pen.setWidth(3)
        painter.setPen(border_pen)
        rect = self.rect().adjusted(self.width() // 4, self.height() // 4, -self.width() // 4, -self.height() // 4)
        painter.drawRoundedRect(rect, 26, 26)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(247, 249, 251, 220))
        bubble_rect = self.rect().adjusted(self.width() // 3, self.height() - 56, -self.width() // 3, -14)
        painter.drawRoundedRect(bubble_rect, 18, 18)
        painter.setPen(QColor("#191c1e"))
        painter.drawText(bubble_rect, Qt.AlignmentFlag.AlignCenter, "請讓雙手清楚出現在畫面內")
        if self._show_skeleton:
            skeleton_pen = QPen(QColor("#adc6ff"))
            skeleton_pen.setWidth(2)
            painter.setPen(skeleton_pen)
            center = self.rect().center()
            painter.drawLine(center.x() - 40, center.y(), center.x(), center.y() - 50)
            painter.drawLine(center.x(), center.y() - 50, center.x() + 40, center.y())
            painter.drawLine(center.x(), center.y() - 10, center.x(), center.y() + 50)
