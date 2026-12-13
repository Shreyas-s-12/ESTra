"""Standalone PyQt6 entry point for the ESTra Dataset Explorer (`py dataset.py`)."""

from __future__ import annotations

import sys

from PyQt6.QtWidgets import QMainWindow, QStatusBar, QApplication

from config import APP_TITLE, ensure_app_directories
from ui.dataset_viewer import DatasetViewerWidget
from ui.styles import get_app_stylesheet


class StandaloneDatasetExplorerWindow(QMainWindow):
    """Dedicated desktop window wrapping DatasetViewerWidget."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle(f"{APP_TITLE} — Dataset Explorer")
        self.resize(1360, 840)

        self.viewer = DatasetViewerWidget(self)
        self.setCentralWidget(self.viewer)

        status = QStatusBar(self)
        status.showMessage("Ready — Using ESTra shared backend & processed CSV dataset.")
        self.setStatusBar(status)
        self.viewer.status_message.connect(status.showMessage)


def main() -> int:
    ensure_app_directories()
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setStyleSheet(get_app_stylesheet())

    win = StandaloneDatasetExplorerWindow()
    win.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
