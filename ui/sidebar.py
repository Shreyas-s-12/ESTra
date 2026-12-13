"""Persistent left navigation sidebar for the ESTra main window."""

from __future__ import annotations

from typing import Dict, List, Tuple

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import QFrame, QLabel, QPushButton, QVBoxLayout

from config import APP_NAME, THEME_COLORS

NAV_ITEMS: List[Tuple[str, str]] = [
    ("overview", "1.  Overview"),
    ("explorer", "2.  Dataset Explorer"),
    ("clinical", "3.  Clinical Analysis"),
    ("preprocessing", "4.  Preprocessing"),
    ("training", "5.  Model Training"),
    ("evaluation", "6.  Model Evaluation"),
    ("prediction", "7.  Patient Prediction"),
]


class SidebarWidget(QFrame):
    """Left navigation rail with branding, 7 page buttons, and dataset status badge."""

    page_selected = pyqtSignal(str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("Sidebar")
        self.setFixedWidth(230)
        self._buttons: Dict[str, QPushButton] = {}

        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 18, 14, 16)
        layout.setSpacing(6)

        # Brand Header
        brand = QLabel(APP_NAME)
        brand.setStyleSheet(
            f"font-size: 20pt; font-weight: 800; color: {THEME_COLORS['text_main']}; background: transparent;"
        )
        tag = QLabel("Early Sepsis Detection\n& Risk Assessment")
        tag.setStyleSheet(
            f"font-size: 8.5pt; color: {THEME_COLORS['secondary']}; background: transparent;"
        )
        layout.addWidget(brand)
        layout.addWidget(tag)

        divider = QFrame()
        divider.setFrameShape(QFrame.Shape.HLine)
        divider.setStyleSheet(f"background-color: {THEME_COLORS['border']}; max-height: 1px; margin: 8px 0;")
        layout.addWidget(divider)

        nav_lbl = QLabel("WORKFLOW")
        nav_lbl.setStyleSheet(
            f"font-size: 8pt; font-weight: 700; color: {THEME_COLORS['text_secondary']}; "
            "letter-spacing: 1px; background: transparent; padding-left: 4px;"
        )
        layout.addWidget(nav_lbl)

        for key, label in NAV_ITEMS:
            btn = QPushButton(label)
            btn.setObjectName("NavButton")
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(lambda _chk=False, k=key: self.select_page(k))
            self._buttons[key] = btn
            layout.addWidget(btn)

        layout.addStretch()

        # Dataset Status Card at bottom of sidebar
        self.status_box = QFrame()
        self.status_box.setObjectName("Card")
        sb_layout = QVBoxLayout(self.status_box)
        sb_layout.setContentsMargins(10, 10, 10, 10)
        sb_layout.setSpacing(3)

        self.status_title = QLabel("DATASET STATUS")
        self.status_title.setStyleSheet(
            f"font-size: 7.5pt; font-weight: 700; color: {THEME_COLORS['text_secondary']}; background: transparent;"
        )
        self.status_value = QLabel("Checking...")
        self.status_value.setWordWrap(True)
        self.status_value.setStyleSheet(
            f"font-size: 8.5pt; font-weight: 600; color: {THEME_COLORS['success']}; background: transparent;"
        )
        sb_layout.addWidget(self.status_title)
        sb_layout.addWidget(self.status_value)
        layout.addWidget(self.status_box)

        self.select_page("overview", emit=False)

    def select_page(self, key: str, emit: bool = True) -> None:
        for k, btn in self._buttons.items():
            btn.setProperty("active", k == key)
            btn.style().unpolish(btn)
            btn.style().polish(btn)
        if emit:
            self.page_selected.emit(key)

    def set_dataset_status(self, available: bool, text: str) -> None:
        color = THEME_COLORS["success"] if available else THEME_COLORS["danger"]
        self.status_value.setStyleSheet(
            f"font-size: 8.5pt; font-weight: 600; color: {color}; background: transparent;"
        )
        self.status_value.setText(text)
