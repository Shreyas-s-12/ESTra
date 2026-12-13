"""Main PyQt6 desktop entry point for ESTra (`py app.py`)."""

from __future__ import annotations

import sys

from PyQt6.QtWidgets import QApplication

from config import APP_NAME, ensure_app_directories
from ui.main_window import MainWindow
from ui.styles import get_app_stylesheet


def main() -> int:
    ensure_app_directories()
    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setStyle("Fusion")
    app.setStyleSheet(get_app_stylesheet())

    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
