from __future__ import annotations

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QCursor
from PyQt6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QWidget


class TopNav(QWidget):
    navigate_requested = pyqtSignal(str)
    developer_mode_toggled = pyqtSignal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("TopNav")
        layout = QHBoxLayout(self)
        layout.setContentsMargins(16, 10, 16, 10)
        layout.setSpacing(12)
        brand = QLabel("SignLink AI")
        brand.setObjectName("BrandLabel")
        layout.addWidget(brand)
        layout.addStretch(1)
        self.nav_buttons: dict[str, QPushButton] = {}
        for page_name, text in [("home", "辨識"), ("history", "歷史紀錄"), ("tutorials", "教學")]:
            button = QPushButton(text)
            button.setProperty("nav", True)
            button.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
            button.clicked.connect(lambda _, name=page_name: self.navigate_requested.emit(name))
            layout.addWidget(button)
            self.nav_buttons[page_name] = button
        self.dev_button = QPushButton("開發者模式")
        self.dev_button.setObjectName("DeveloperButton")
        self.dev_button.setCheckable(True)
        self.dev_button.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self.dev_button.clicked.connect(self.developer_mode_toggled.emit)
        layout.addWidget(self.dev_button)

        self.status_label = QLabel("")
        self.status_label.setObjectName("ModelStatusLabel")
        layout.addWidget(self.status_label)

    def set_active_page(self, page_name: str) -> None:
        for name, button in self.nav_buttons.items():
            button.setProperty("active", name == page_name or (page_name in {"video", "realtime"} and name == "home"))
            button.style().unpolish(button)
            button.style().polish(button)

    def set_developer_mode(self, enabled: bool) -> None:
        self.dev_button.setChecked(enabled)

    def set_model_status(self, msg: str) -> None:
        self.status_label.setText(msg)
