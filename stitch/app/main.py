from __future__ import annotations

import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from PyQt6.QtGui import QColor, QFont, QFontDatabase, QPalette
from PyQt6.QtWidgets import QApplication

from app.services.profile_loader import set_project_root
from app.ui.main_window import MainWindow

# Project root: stitch/ sits inside the real project directory
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


def load_fonts() -> None:
    preferred_font_files = [
        Path("C:/Windows/Fonts/NotoSansTC-VF.ttf"),
        Path("C:/Windows/Fonts/msjh.ttc"),
        Path("C:/Windows/Fonts/segoeui.ttf"),
        Path("C:/Windows/Fonts/ARIALUNI.TTF"),
    ]
    added_families: list[str] = []
    for font_path in preferred_font_files:
        if not font_path.is_file():
            continue
        font_id = QFontDatabase.addApplicationFont(str(font_path))
        if font_id >= 0:
            added_families.extend(QFontDatabase.applicationFontFamilies(font_id))
    for family in added_families:
        if family:
            QApplication.setFont(QFont(family, 10))
            return
    for family in ["Microsoft JhengHei UI", "Noto Sans TC", "Segoe UI", "Arial Unicode MS", "Arial"]:
        QApplication.setFont(QFont(family, 10))
        return


def load_stylesheet(app: QApplication) -> None:
    qss_path = Path(__file__).parent / "resources" / "qss" / "theme.qss"
    app.setStyleSheet(qss_path.read_text(encoding="utf-8"))


def apply_light_palette(app: QApplication) -> None:
    palette = app.palette()
    palette.setColor(QPalette.ColorRole.Window, QColor("#F7F8FA"))
    palette.setColor(QPalette.ColorRole.Base, QColor("#FFFFFF"))
    palette.setColor(QPalette.ColorRole.AlternateBase, QColor("#F3F4F6"))
    palette.setColor(QPalette.ColorRole.Button, QColor("#FFFFFF"))
    palette.setColor(QPalette.ColorRole.WindowText, QColor("#1F2937"))
    palette.setColor(QPalette.ColorRole.Text, QColor("#1F2937"))
    palette.setColor(QPalette.ColorRole.ButtonText, QColor("#1F2937"))
    app.setPalette(palette)


def main() -> int:
    set_project_root(_PROJECT_ROOT)
    app = QApplication(sys.argv)
    app.setApplicationName("SignLink AI")
    apply_light_palette(app)
    load_fonts()
    load_stylesheet(app)
    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
