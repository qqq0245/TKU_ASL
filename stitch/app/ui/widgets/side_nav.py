from __future__ import annotations

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QCursor
from PyQt6.QtWidgets import QLabel, QPushButton, QVBoxLayout, QWidget


class SideNav(QWidget):
    navigate_requested = pyqtSignal(str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("SideNav")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 24, 18, 24)
        layout.setSpacing(12)
        title = QLabel("辨識工具")
        title.setObjectName("SideNavTitle")
        subtitle = QLabel("Empathetic Lens v1.0")
        subtitle.setObjectName("SideNavSubtitle")
        layout.addWidget(title)
        layout.addWidget(subtitle)
        layout.addSpacing(18)
        self.buttons: dict[str, QPushButton] = {}
        for page_name, text, icon in [
            ("home", "辨識", "✋"),
            ("history", "歷史紀錄", "⟲"),
            ("tutorials", "教學", "🎓"),
            ("settings", "設定", "⚙"),
        ]:
            button = QPushButton(f"{icon}  {text}")
            button.setProperty("sideNavButton", True)
            button.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
            button.clicked.connect(lambda _, name=page_name: self.navigate_requested.emit(name))
            layout.addWidget(button)
            self.buttons[page_name] = button
        layout.addStretch(1)

    def set_active_page(self, page_name: str) -> None:
        for name, button in self.buttons.items():
            active = name == page_name or (page_name in {"video", "realtime"} and name == "home")
            button.setProperty("active", active)
            button.style().unpolish(button)
            button.style().polish(button)
