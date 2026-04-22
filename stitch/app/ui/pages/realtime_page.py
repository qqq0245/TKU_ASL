from __future__ import annotations

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import QFrame, QGridLayout, QHBoxLayout, QLabel, QListWidget, QPushButton, QProgressBar, QVBoxLayout, QWidget

from app.models.app_state import LiveSessionState
from app.ui.widgets.camera_preview_widget import CameraPreviewWidget
from app.ui.widgets.candidate_list import CandidateList
from app.ui.widgets.collapsible_panel import CollapsiblePanel, DebugTextPanel
from app.ui.widgets.quality_tip_card import QualityTipCard
from app.ui.widgets.result_card import ResultCard
from app.ui.widgets.status_chip import StatusChip


class RealtimePage(QWidget):
    start_requested = pyqtSignal()
    stop_requested = pyqtSignal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._is_running = False

        root = QVBoxLayout(self)
        root.setContentsMargins(28, 24, 28, 28)
        root.setSpacing(18)
        title = QLabel("即時辨識")
        title.setObjectName("PageTitle")
        subtitle = QLabel("即時顯示鏡頭畫面、辨識狀態、最新結果與最近辨識紀錄。")
        subtitle.setObjectName("PageSubtitle")
        subtitle.setWordWrap(True)
        root.addWidget(title)
        root.addWidget(subtitle)

        # ── Mode indicator ──────────────────────────────────────────
        mode_row = QHBoxLayout()
        mode_row.setSpacing(10)
        self.mode_chip = StatusChip("示範模式", "neutral")
        mode_row.addWidget(self.mode_chip)
        mode_row.addStretch(1)
        root.addLayout(mode_row)

        grid = QGridLayout()
        grid.setHorizontalSpacing(24)
        grid.setVerticalSpacing(18)
        root.addLayout(grid, 1)

        # ── Preview column ──────────────────────────────────────────
        preview_column = QVBoxLayout()
        preview_column.setSpacing(16)
        self.camera_preview = CameraPreviewWidget()
        self.camera_preview.setMinimumHeight(480)
        actions = QHBoxLayout()
        self.start_button = QPushButton("開始即時辨識")
        self.start_button.setObjectName("PrimaryButton")
        self.stop_button = QPushButton("停止")
        self.stop_button.setObjectName("SecondaryButton")
        self.stop_button.setEnabled(False)
        self.start_button.clicked.connect(self._on_start_clicked)
        self.stop_button.clicked.connect(self._on_stop_clicked)
        actions.addWidget(self.start_button)
        actions.addWidget(self.stop_button)
        preview_column.addWidget(self.camera_preview, 1)
        preview_column.addLayout(actions)

        # ── Side column ─────────────────────────────────────────────
        side_column = QVBoxLayout()
        side_column.setSpacing(16)

        self.status_card = QFrame()
        self.status_card.setObjectName("StatusCard")
        status_layout = QVBoxLayout(self.status_card)
        status_layout.setContentsMargins(20, 20, 20, 20)
        status_layout.setSpacing(12)
        status_title = QLabel("辨識狀態")
        status_title.setObjectName("SectionTitle")
        self.status_label = QLabel("等待動作")
        self.status_label.setObjectName("StatusHeadline")
        quality_title = QLabel("辨識品質")
        quality_title.setObjectName("MetaTitle")
        self.quality_label = QLabel("—")
        self.quality_label.setObjectName("MetaValue")
        self.quality_bar = QProgressBar()
        self.quality_bar.setRange(0, 100)
        status_layout.addWidget(status_title)
        status_layout.addWidget(self.status_label)
        status_layout.addWidget(quality_title)
        status_layout.addWidget(self.quality_label)
        status_layout.addWidget(self.quality_bar)

        self.result_card = ResultCard("目前辨識結果")
        self.candidates = CandidateList("候選結果")
        self.quality_tip = QualityTipCard("操作提示")

        self.recent_list = QListWidget()
        self.recent_list.setObjectName("RecentList")
        self.recent_frame = QFrame()
        self.recent_frame.setObjectName("RecentFrame")
        recent_layout = QVBoxLayout(self.recent_frame)
        recent_layout.setContentsMargins(18, 18, 18, 18)
        recent_layout.setSpacing(12)
        recent_title = QLabel("最近結果")
        recent_title.setObjectName("SectionTitle")
        recent_layout.addWidget(recent_title)
        recent_layout.addWidget(self.recent_list)

        self.debug_panel = DebugTextPanel()
        self.detail_panel = CollapsiblePanel("詳細資訊")
        self.detail_panel.set_content_widget(self.debug_panel)

        side_column.addWidget(self.status_card)
        side_column.addWidget(self.result_card)
        side_column.addWidget(self.candidates)
        side_column.addWidget(self.quality_tip)
        side_column.addWidget(self.recent_frame)
        side_column.addWidget(self.detail_panel)

        preview_widget = QWidget()
        preview_widget.setLayout(preview_column)
        side_widget = QWidget()
        side_widget.setLayout(side_column)
        grid.addWidget(preview_widget, 0, 0, 1, 8)
        grid.addWidget(side_widget, 0, 8, 1, 4)
        self.update_state(LiveSessionState())

    # ── Mode indicator ──────────────────────────────────────────────

    def set_mode(self, is_real: bool) -> None:
        if is_real:
            self.mode_chip.setText("相機辨識模式")
            self.mode_chip.set_tone("success")
        else:
            self.mode_chip.setText("示範模式")
            self.mode_chip.set_tone("neutral")

    # ── Start / stop guards ─────────────────────────────────────────

    def _on_start_clicked(self) -> None:
        if self._is_running:
            return
        self._is_running = True
        self.start_button.setEnabled(False)
        self.stop_button.setEnabled(True)
        self.start_button.setText("辨識中⋯")
        self.start_requested.emit()

    def _on_stop_clicked(self) -> None:
        self._is_running = False
        self.stop_button.setEnabled(False)
        self.stop_requested.emit()

    # ── State update ────────────────────────────────────────────────

    def update_state(self, state: LiveSessionState) -> None:
        self.status_label.setText(state.status_text)

        if not state.running:
            self._is_running = False
            self.start_button.setEnabled(True)
            self.stop_button.setEnabled(False)
            self.start_button.setText("開始即時辨識")
        else:
            self.start_button.setEnabled(False)
            self.stop_button.setEnabled(True)
            self.start_button.setText("辨識中⋯")

        self.result_card.update_result(state.current_result)
        self.candidates.set_candidates(state.current_result.candidate_results)
        self.quality_tip.set_text(state.quality_tip)
        self.quality_bar.setValue(state.quality_score)
        self.quality_label.setText(
            "高" if state.quality_score >= 75
            else "中" if state.quality_score >= 45
            else "低" if state.quality_score > 0
            else "—"
        )
        self.debug_panel.set_lines(state.current_result.debug_lines)
        self.recent_list.clear()
        self.recent_list.addItems(state.recent_results)
