from __future__ import annotations

from PyQt6.QtWidgets import QFrame, QLabel, QVBoxLayout


class QualityTipCard(QFrame):
    def __init__(self, title: str = "品質提示", parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("QualityTipCard")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(8)
        title_label = QLabel(title)
        title_label.setObjectName("QualityTipTitle")
        self.body_label = QLabel("請讓雙手保持在清楚、穩定且明亮的位置。")
        self.body_label.setObjectName("QualityTipBody")
        self.body_label.setWordWrap(True)
        layout.addWidget(title_label)
        layout.addWidget(self.body_label)

    def set_text(self, text: str) -> None:
        self.body_label.setText(text)
