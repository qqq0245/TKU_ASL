from __future__ import annotations

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QFrame, QGridLayout, QLabel, QVBoxLayout

from app.models.app_state import RecognitionResult
from app.ui.widgets.status_chip import StatusChip


class ResultCard(QFrame):
    def __init__(self, title: str = "辨識結果", parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("ResultCard")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(8)
        top = QGridLayout()
        self.kicker = QLabel(title)
        self.kicker.setObjectName("CardKicker")
        self.chip = StatusChip("低信心", "neutral")
        top.addWidget(self.kicker, 0, 0)
        top.addWidget(self.chip, 0, 1, alignment=Qt.AlignmentFlag.AlignRight)
        layout.addLayout(top)
        self.main_result_label = QLabel("尚未辨識")
        self.main_result_label.setObjectName("ResultWord")
        self.main_result_label.setWordWrap(True)
        layout.addWidget(self.main_result_label)
        self.source_label = QLabel("來源：-")
        self.source_label.setObjectName("MutedBody")
        self.source_label.setWordWrap(True)
        layout.addWidget(self.source_label)
        meta = QGridLayout()
        meta.setHorizontalSpacing(10)
        meta.setVerticalSpacing(4)
        self.time_title = QLabel("時間區段")
        self.time_title.setObjectName("MetaTitle")
        self.time_value = QLabel("-")
        self.time_value.setObjectName("MetaValue")
        self.score_title = QLabel("信心分數")
        self.score_title.setObjectName("MetaTitle")
        self.score_value = QLabel("0%")
        self.score_value.setObjectName("MetaValue")
        self.raw_score_title = QLabel("Raw Model")
        self.raw_score_title.setObjectName("MetaTitle")
        self.raw_score_value = QLabel("0%")
        self.raw_score_value.setObjectName("MetaValue")
        meta.addWidget(self.time_title, 0, 0)
        meta.addWidget(self.score_title, 0, 1)
        meta.addWidget(self.raw_score_title, 0, 2)
        meta.addWidget(self.time_value, 1, 0)
        meta.addWidget(self.score_value, 1, 1)
        meta.addWidget(self.raw_score_value, 1, 2)
        layout.addLayout(meta)

    def update_result(self, result: RecognitionResult) -> None:
        self.main_result_label.setText(result.main_result)
        source_parts = []
        if result.model_used:
            source_parts.append(result.model_used)
        if result.fallback_used:
            source_parts.append("fallback")
        elif result.fallback_attempted:
            source_parts.append("fallback-tried")
        self.source_label.setText(f"來源：{' / '.join(source_parts) if source_parts else '-'}")
        self.time_value.setText(result.time_range)
        self.score_value.setText(f"{result.final_decision_confidence:.1f}%")
        self.raw_score_value.setText(f"{result.raw_model_confidence:.1f}%")
        self.chip.setText(f"{result.confidence_level}信心")
        self.chip.set_tone({"高": "success", "中": "warning", "低": "neutral"}.get(result.confidence_level, "neutral"))
