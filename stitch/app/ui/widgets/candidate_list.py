from __future__ import annotations

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QFrame, QGridLayout, QLabel, QScrollArea, QVBoxLayout, QWidget

from app.models.app_state import CandidateResult


class CandidateList(QFrame):
    def __init__(self, title: str = "候選結果", parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("CandidateList")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(12)
        title_label = QLabel(title)
        title_label.setObjectName("SectionTitle")
        layout.addWidget(title_label)
        self.items_container = QWidget()
        self.items_layout = QVBoxLayout(self.items_container)
        self.items_layout.setContentsMargins(0, 0, 0, 0)
        self.items_layout.setSpacing(8)
        self.items_scroll = QScrollArea()
        self.items_scroll.setWidgetResizable(True)
        self.items_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.items_scroll.setWidget(self.items_container)
        self.items_scroll.setMinimumHeight(70)
        self.items_scroll.setMaximumHeight(260)
        layout.addWidget(self.items_scroll)

    def set_candidates(self, candidates: list[CandidateResult]) -> None:
        while self.items_layout.count():
            item = self.items_layout.takeAt(0)
            widget = item.widget()
            if widget:
                widget.deleteLater()
        if not candidates:
            empty = QLabel("辨識後會在這裡顯示其他可能結果。")
            empty.setObjectName("MutedBody")
            self.items_layout.addWidget(empty)
            return
        for idx, candidate in enumerate(candidates):
            row = QFrame()
            row.setObjectName("CandidateRow")
            row_layout = QGridLayout(row)
            row_layout.setContentsMargins(14, 10, 14, 10)
            row_layout.setHorizontalSpacing(12)
            row_layout.setVerticalSpacing(4)
            word = QLabel(candidate.label)
            word.setObjectName("CandidateWord")
            word.setWordWrap(True)
            score = QLabel(f"{candidate.score:.1f}%")
            score.setObjectName("CandidateScore")
            score.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignTop)
            meta = QLabel(candidate.source or "候選句子")
            meta.setObjectName("MutedBody")
            meta.setWordWrap(True)
            detail = QLabel(candidate.detail or "")
            detail.setObjectName("MutedBody")
            detail.setWordWrap(True)
            row_layout.addWidget(word, 0, 0)
            row_layout.addWidget(score, 0, 1)
            row_layout.addWidget(meta, 1, 0, 1, 2)
            if candidate.detail:
                row_layout.addWidget(detail, 2, 0, 1, 2)
            self.items_layout.addWidget(row)
        self.items_layout.addStretch(1)
