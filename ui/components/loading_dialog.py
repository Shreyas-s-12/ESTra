"""Non-blocking progress dialog and inline busy indicator for background tasks."""

from __future__ import annotations

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
)

from config import THEME_COLORS


class LoadingDialog(QDialog):
    """Modal-friendly progress dialog wired to background QThread progress & cancel."""

    cancel_requested = pyqtSignal()

    def __init__(
        self,
        title: str = "Processing...",
        message: str = "Please wait while ESTra completes this operation.",
        allow_cancel: bool = True,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setMinimumWidth(420)
        self.setWindowFlags(self.windowFlags() & ~Qt.WindowType.WindowContextHelpButtonHint)
        self.setStyleSheet(
            f"QDialog {{ background-color: {THEME_COLORS['bg_card']}; border: 1px solid {THEME_COLORS['border']}; }}"
        )

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 18, 20, 18)
        layout.setSpacing(12)

        self.msg_label = QLabel(message)
        self.msg_label.setWordWrap(True)
        self.msg_label.setStyleSheet(f"color: {THEME_COLORS['text_main']}; font-size: 10pt;")

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)

        layout.addWidget(self.msg_label)
        layout.addWidget(self.progress_bar)

        if allow_cancel:
            btn_row = QHBoxLayout()
            btn_row.addStretch()
            self.cancel_btn = QPushButton("Cancel")
            self.cancel_btn.setObjectName("DangerBtn")
            self.cancel_btn.clicked.connect(self._on_cancel)
            btn_row.addWidget(self.cancel_btn)
            layout.addLayout(btn_row)

    def update_progress(self, pct: int, message: str = "") -> None:
        self.progress_bar.setValue(pct)
        if message:
            self.msg_label.setText(message)

    def _on_cancel(self) -> None:
        self.msg_label.setText("Cancelling safely...")
        self.cancel_btn.setEnabled(False)
        self.cancel_requested.emit()
