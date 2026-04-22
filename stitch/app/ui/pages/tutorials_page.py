from __future__ import annotations

from PyQt6.QtWidgets import QFrame, QLabel, QVBoxLayout, QWidget


class TutorialsPage(QWidget):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(28, 24, 28, 28)
        layout.setSpacing(16)
        title = QLabel("教學")
        title.setObjectName("PageTitle")
        subtitle = QLabel("用簡單步驟教使用者如何拍攝與進行辨識。")
        subtitle.setObjectName("PageSubtitle")
        layout.addWidget(title)
        layout.addWidget(subtitle)
        for heading, body in [
            ("開始前", "請在光線充足的環境中拍攝，讓雙手完整出現在鏡頭內。"),
            ("影片辨識", "先選擇影片，再按下開始辨識。結果會顯示主要詞語與其他候選詞。"),
            ("即時辨識", "按下開始後，系統會自動在等待、辨識中與完成之間切換。"),
        ]:
            card = QFrame()
            card.setObjectName("GuideCard")
            card_layout = QVBoxLayout(card)
            card_layout.setContentsMargins(18, 18, 18, 18)
            card_title = QLabel(heading)
            card_title.setObjectName("SectionTitle")
            card_body = QLabel(body)
            card_body.setObjectName("MutedBody")
            card_body.setWordWrap(True)
            card_layout.addWidget(card_title)
            card_layout.addWidget(card_body)
            layout.addWidget(card)
        layout.addStretch(1)
