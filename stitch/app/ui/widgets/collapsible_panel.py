from __future__ import annotations

from PyQt6.QtWidgets import QFrame, QPushButton, QTextEdit, QVBoxLayout, QWidget


class CollapsiblePanel(QFrame):
    def __init__(self, title: str, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("CollapsiblePanel")
        self._title = title
        self._expanded = False
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.toggle_button = QPushButton(f"{title}  ▸")
        self.toggle_button.setCheckable(True)
        self.toggle_button.setObjectName("CollapsibleButton")
        self.toggle_button.clicked.connect(self._toggle)
        layout.addWidget(self.toggle_button)
        self.content = QWidget()
        self.content_layout = QVBoxLayout(self.content)
        self.content_layout.setContentsMargins(18, 0, 18, 18)
        self.content_layout.setSpacing(12)
        self.content.setVisible(False)
        layout.addWidget(self.content)

    def _toggle(self) -> None:
        self._expanded = not self._expanded
        self.content.setVisible(self._expanded)
        self.toggle_button.setText(f"{self._title}  {'▾' if self._expanded else '▸'}")

    def set_content_widget(self, widget: QWidget) -> None:
        while self.content_layout.count():
            item = self.content_layout.takeAt(0)
            child = item.widget()
            if child:
                child.deleteLater()
        self.content_layout.addWidget(widget)


class DebugTextPanel(QTextEdit):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setReadOnly(True)
        self.setObjectName("DebugTextPanel")
        self.setMinimumHeight(120)

    def set_lines(self, lines: list[str]) -> None:
        self.setPlainText("\n".join(lines))
