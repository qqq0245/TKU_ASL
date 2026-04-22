from __future__ import annotations

from PyQt6.QtWidgets import QLabel, QListWidget, QVBoxLayout, QWidget


class HistoryPage(QWidget):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(28, 24, 28, 28)
        layout.setSpacing(16)
        title = QLabel("歷史紀錄")
        title.setObjectName("PageTitle")
        subtitle = QLabel("這裡預留給未來的辨識歷史紀錄。")
        subtitle.setObjectName("PageSubtitle")
        records = QListWidget()
        records.setObjectName("RecentList")
        records.addItems(["工作  •  影片辨識  •  今天 14:32", "你好  •  即時辨識  •  今天 14:18", "謝謝  •  即時辨識  •  今天 13:55"])
        layout.addWidget(title)
        layout.addWidget(subtitle)
        layout.addWidget(records)
