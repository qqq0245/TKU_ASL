from __future__ import annotations

from functools import partial

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import QFrame, QGridLayout, QLabel, QPushButton, QScrollArea, QVBoxLayout, QWidget

from app.models.app_state import UncertainSegment


class UncertaintyPanel(QFrame):
    selection_changed = pyqtSignal(int, str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("CandidateList")
        self._segments: list[UncertainSegment] = []
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(12)
        self.title = QLabel("不確定片段")
        self.title.setObjectName("SectionTitle")
        self.body = QWidget()
        self.body_layout = QVBoxLayout(self.body)
        self.body_layout.setContentsMargins(0, 0, 0, 0)
        self.body_layout.setSpacing(8)
        self.body_scroll = QScrollArea()
        self.body_scroll.setWidgetResizable(True)
        self.body_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.body_scroll.setWidget(self.body)
        self.body_scroll.setMinimumHeight(130)
        self.body_scroll.setMaximumHeight(300)
        layout.addWidget(self.title)
        layout.addWidget(self.body_scroll)

    def set_segments(self, segments: list[UncertainSegment]) -> None:
        self._segments = segments
        while self.body_layout.count():
            item = self.body_layout.takeAt(0)
            widget = item.widget()
            if widget:
                widget.deleteLater()
        if not segments:
            label = QLabel("目前沒有不確定片段。")
            label.setObjectName("MutedBody")
            self.body_layout.addWidget(label)
            return
        for segment in segments:
            card = QFrame()
            card.setObjectName("CandidateRow")
            card_layout = QVBoxLayout(card)
            card_layout.setContentsMargins(14, 12, 14, 12)
            card_layout.setSpacing(6)
            title = QLabel(
                f"片段 {segment.segment_index} | {segment.current_choice} | {segment.start_sec:.2f}s - {segment.end_sec:.2f}s"
            )
            title.setObjectName("CandidateWord")
            reason = QLabel(segment.reason or "模型對這段較不確定。")
            reason.setObjectName("MutedBody")
            card_layout.addWidget(title)
            card_layout.addWidget(reason)
            options_grid = QGridLayout()
            options_grid.setContentsMargins(0, 0, 0, 0)
            options_grid.setHorizontalSpacing(6)
            options_grid.setVerticalSpacing(6)
            for idx, option in enumerate(segment.options):
                button = QPushButton(option)
                button.setObjectName("SecondaryButton")
                button.clicked.connect(partial(self.selection_changed.emit, segment.segment_index, option))
                options_grid.addWidget(button, idx // 3, idx % 3)
            card_layout.addLayout(options_grid)
            self.body_layout.addWidget(card)
