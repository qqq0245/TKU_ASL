from __future__ import annotations

from PyQt6.QtCore import QObject, pyqtSignal


class NavigationController(QObject):
    page_changed = pyqtSignal(str)

    def navigate(self, page_name: str) -> None:
        self.page_changed.emit(page_name)
