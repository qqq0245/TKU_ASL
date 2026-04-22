from __future__ import annotations

from PyQt6.QtCore import Qt, pyqtSignal
from pathlib import Path

from PyQt6.QtGui import QDragEnterEvent, QDropEvent
from PyQt6.QtWidgets import QFileDialog, QFrame, QLabel, QPushButton, QVBoxLayout


class UploadDropzone(QFrame):
    file_dropped = pyqtSignal(str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("UploadDropzone")
        self.setAcceptDrops(True)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(32, 32, 32, 32)
        layout.setSpacing(12)
        icon = QLabel("⬆")
        icon.setObjectName("DropzoneIcon")
        icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title = QLabel("拖放影片到這裡")
        title.setObjectName("DropzoneTitle")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        subtitle = QLabel("支援 MP4、MOV、WEBM")
        subtitle.setObjectName("MutedBody")
        subtitle.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.button = QPushButton("選擇影片")
        self.button.setObjectName("SecondaryPillButton")
        self.button.clicked.connect(self.open_file_dialog)
        self.file_label = QLabel("尚未選擇檔案")
        self.file_label.setObjectName("MutedBody")
        self.file_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.file_label.setWordWrap(True)
        layout.addWidget(icon)
        layout.addWidget(title)
        layout.addWidget(subtitle)
        layout.addWidget(self.button, alignment=Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.file_label)

    def open_file_dialog(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "選擇影片", "", "影片檔案 (*.mp4 *.mov *.webm *.avi);;所有檔案 (*)")
        if path:
            self.set_selected_file(path)
            self.file_dropped.emit(path)

    def set_selected_file(self, path: str) -> None:
        self.file_label.setText(Path(path).name if path else "尚未選擇檔案")

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            self.setProperty("dragging", True)
            self.style().unpolish(self)
            self.style().polish(self)
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragLeaveEvent(self, event) -> None:
        self.setProperty("dragging", False)
        self.style().unpolish(self)
        self.style().polish(self)
        super().dragLeaveEvent(event)

    def dropEvent(self, event: QDropEvent) -> None:
        self.setProperty("dragging", False)
        self.style().unpolish(self)
        self.style().polish(self)
        urls = event.mimeData().urls()
        if urls:
            path = urls[0].toLocalFile()
            if path:
                self.set_selected_file(path)
                self.file_dropped.emit(path)
                event.acceptProposedAction()
