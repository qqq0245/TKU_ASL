from __future__ import annotations

from PyQt6.QtCore import QSignalBlocker, pyqtSignal
from PyQt6.QtWidgets import QCheckBox, QComboBox, QLabel, QVBoxLayout, QWidget

from app.models.app_state import AppSettings


class SettingsPage(QWidget):
    settings_changed = pyqtSignal(object)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(28, 24, 28, 28)
        layout.setSpacing(16)
        title = QLabel("設定")
        title.setObjectName("PageTitle")
        subtitle = QLabel("保留一般使用者需要的少量設定，其餘技術資訊預設隱藏。")
        subtitle.setObjectName("PageSubtitle")
        layout.addWidget(title)
        layout.addWidget(subtitle)

        # ── Camera ──────────────────────────────────────────────────
        cam_label = QLabel("攝影機選擇")
        cam_label.setObjectName("SectionTitle")
        cam_desc = QLabel("選擇用於即時辨識的攝影機裝置。")
        cam_desc.setObjectName("SettingDesc")
        cam_desc.setWordWrap(True)
        self.camera_combo = QComboBox()
        self.camera_combo.addItems(["預設攝影機（目前僅系統預設）"])
        self.camera_combo.setEnabled(False)
        self.camera_combo.currentTextChanged.connect(self.emit_settings)
        layout.addWidget(cam_label)
        layout.addWidget(cam_desc)
        layout.addWidget(self.camera_combo)

        # ── Profile ─────────────────────────────────────────────────
        profile_label = QLabel("推論模式")
        profile_label.setObjectName("SectionTitle")
        profile_desc = QLabel("Deploy 模式適用展示；Debug 模式會顯示額外資訊且自動開啟開發者模式。切換後立即生效。")
        profile_desc.setObjectName("SettingDesc")
        profile_desc.setWordWrap(True)
        self.profile_combo = QComboBox()
        self.profile_combo.addItem("Deploy 模式", "deploy")
        self.profile_combo.addItem("Debug 模式", "debug")
        self.profile_combo.currentIndexChanged.connect(self.emit_settings)
        layout.addWidget(profile_label)
        layout.addWidget(profile_desc)
        layout.addWidget(self.profile_combo)

        # ── Display options ─────────────────────────────────────────
        display_label = QLabel("顯示選項")
        display_label.setObjectName("SectionTitle")
        layout.addWidget(display_label)
        self.show_skeleton = QCheckBox("顯示骨架")
        self.show_skeleton.toggled.connect(self.emit_settings)
        self.show_candidates = QCheckBox("顯示候選結果")
        self.show_candidates.setChecked(True)
        self.show_candidates.toggled.connect(self.emit_settings)
        self.developer_mode = QCheckBox("開啟開發者模式")
        self.developer_mode.toggled.connect(self.emit_settings)
        layout.addWidget(self.show_skeleton)
        layout.addWidget(self.show_candidates)
        layout.addWidget(self.developer_mode)
        layout.addStretch(1)

    def emit_settings(self) -> None:
        self.settings_changed.emit(
            AppSettings(
                camera_name=self.camera_combo.currentText(),
                show_skeleton=self.show_skeleton.isChecked(),
                show_candidates=self.show_candidates.isChecked(),
                developer_mode=self.developer_mode.isChecked(),
                profile_name=self.profile_combo.currentData() or "deploy",
            )
        )

    def apply_settings(self, settings: AppSettings) -> None:
        blockers = [
            QSignalBlocker(self.camera_combo),
            QSignalBlocker(self.show_skeleton),
            QSignalBlocker(self.show_candidates),
            QSignalBlocker(self.developer_mode),
            QSignalBlocker(self.profile_combo),
        ]
        self.camera_combo.setCurrentText(settings.camera_name)
        self.show_skeleton.setChecked(settings.show_skeleton)
        self.show_candidates.setChecked(settings.show_candidates)
        self.developer_mode.setChecked(settings.developer_mode)
        idx = self.profile_combo.findData(settings.profile_name)
        if idx >= 0:
            self.profile_combo.setCurrentIndex(idx)
        del blockers
