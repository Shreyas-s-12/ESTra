"""Fixed white left navigation rail with logo, version, settings, and status."""

from __future__ import annotations

from typing import Dict, List, Tuple

from PyQt6.QtCore import QSize, Qt, pyqtSignal
from PyQt6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QVBoxLayout

from config import APP_NAME, APP_SUBTITLE, APP_VERSION, THEME_COLORS
from ui.icons import draw_icon_pixmap, get_icon

NAV_ITEMS: List[Tuple[str, str, str]] = [
    ("overview", "Overview", "overview"),
    ("explorer", "Dataset Explorer", "explorer"),
    ("clinical", "Clinical Analysis", "clinical"),
    ("preprocessing", "Preprocessing", "preprocessing"),
    ("training", "Model Training", "training"),
    ("evaluation", "Model Evaluation", "evaluation"),
    ("prediction", "Patient Prediction", "prediction"),
]


class SidebarWidget(QFrame):
    """Fixed 238px white navigation rail for ESTra."""

    page_selected = pyqtSignal(str)
    settings_clicked = pyqtSignal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("Sidebar")
        self.setFixedWidth(238)
        self._buttons: Dict[str, QPushButton] = {}
        self._icon_keys: Dict[str, str] = {}

        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 16, 14, 14)
        layout.setSpacing(4)

        # Top: ESTra Logo, Wordmark, Clinical Intelligence Platform
        brand_row = QHBoxLayout()
        brand_row.setSpacing(10)

        logo_badge = QLabel()
        logo_badge.setFixedSize(36, 36)
        logo_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        logo_badge.setPixmap(draw_icon_pixmap("pulse", color="#FFFFFF", size=20))
        logo_badge.setStyleSheet(
            f"background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 {THEME_COLORS['primary']}, stop:1 {THEME_COLORS['cyan']}); "
            "border-radius: 8px;"
        )
        brand_row.addWidget(logo_badge)

        brand_col = QVBoxLayout()
        brand_col.setSpacing(0)
        wordmark = QLabel(APP_NAME)
        wordmark.setStyleSheet(
            f"font-size: 15.5pt; font-weight: 800; letter-spacing: -0.3px; color: {THEME_COLORS['text_main']};"
        )
        sub = QLabel(APP_SUBTITLE)
        sub.setStyleSheet(
            f"font-size: 8pt; font-weight: 600; color: {THEME_COLORS['text_secondary']};"
        )
        brand_col.addWidget(wordmark)
        brand_col.addWidget(sub)
        brand_row.addLayout(brand_col)
        brand_row.addStretch()
        layout.addLayout(brand_row)

        divider = QFrame()
        divider.setFrameShape(QFrame.Shape.HLine)
        divider.setStyleSheet(f"background-color: {THEME_COLORS['border']}; max-height: 1px; margin: 10px 0 6px 0;")
        layout.addWidget(divider)

        nav_lbl = QLabel("NAVIGATION")
        nav_lbl.setStyleSheet(
            f"font-size: 7.5pt; font-weight: 700; color: {THEME_COLORS['text_muted']}; "
            "letter-spacing: 0.9px; padding: 3px 6px;"
        )
        layout.addWidget(nav_lbl)

        for key, label, icon_name in NAV_ITEMS:
            btn = QPushButton(f"  {label}")
            btn.setObjectName("NavButton")
            btn.setIconSize(QSize(16, 16))
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(lambda _chk=False, k=key: self.select_page(k))
            self._buttons[key] = btn
            self._icon_keys[key] = icon_name
            layout.addWidget(btn)

        layout.addStretch()

        # Bottom: Dataset connection status, Application version, Settings
        bottom_div = QFrame()
        bottom_div.setFrameShape(QFrame.Shape.HLine)
        bottom_div.setStyleSheet(f"background-color: {THEME_COLORS['border']}; max-height: 1px; margin: 6px 0;")
        layout.addWidget(bottom_div)

        self.status_box = QFrame()
        self.status_box.setStyleSheet(
            f"background-color: {THEME_COLORS['bg_card_alt']}; border: 1px solid {THEME_COLORS['border']}; border-radius: 6px;"
        )
        sb_layout = QVBoxLayout(self.status_box)
        sb_layout.setContentsMargins(10, 8, 10, 8)
        sb_layout.setSpacing(2)

        st_hdr = QLabel("DATASET CONNECTION")
        st_hdr.setStyleSheet(f"font-size: 7.2pt; font-weight: 700; color: {THEME_COLORS['text_muted']}; letter-spacing: 0.6px;")
        self.status_value = QLabel("Checking...")
        self.status_value.setWordWrap(True)
        self.status_value.setStyleSheet(f"font-size: 8.3pt; font-weight: 600; color: {THEME_COLORS['success']};")
        sb_layout.addWidget(st_hdr)
        sb_layout.addWidget(self.status_value)
        layout.addWidget(self.status_box)

        foot_row = QHBoxLayout()
        foot_row.setContentsMargins(2, 6, 2, 0)
        ver_lbl = QLabel(f"{APP_NAME} {APP_VERSION}")
        ver_lbl.setStyleSheet(f"font-size: 8pt; font-weight: 600; color: {THEME_COLORS['text_muted']};")
        foot_row.addWidget(ver_lbl)
        foot_row.addStretch()

        self.settings_btn = QPushButton("Settings")
        self.settings_btn.setIcon(get_icon("settings", color=THEME_COLORS["text_secondary"], size=14))
        self.settings_btn.setIconSize(QSize(14, 14))
        self.settings_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.settings_btn.setStyleSheet(
            f"QPushButton {{ background: transparent; border: 1px solid {THEME_COLORS['border']}; "
            f"border-radius: 5px; padding: 3px 8px; font-size: 8pt; color: {THEME_COLORS['text_secondary']}; }}"
            f"QPushButton:hover {{ background: {THEME_COLORS['bg_card_alt']}; color: {THEME_COLORS['text_main']}; }}"
        )
        self.settings_btn.clicked.connect(self.settings_clicked.emit)
        foot_row.addWidget(self.settings_btn)
        layout.addLayout(foot_row)

        self.select_page("overview", emit=False)

    def select_page(self, key: str, emit: bool = True) -> None:
        for k, btn in self._buttons.items():
            is_active = k == key
            btn.setProperty("active", is_active)
            icon_color = THEME_COLORS["primary"] if is_active else THEME_COLORS["text_secondary"]
            btn.setIcon(get_icon(self._icon_keys[k], color=icon_color, size=16))
            btn.style().unpolish(btn)
            btn.style().polish(btn)
        if emit:
            self.page_selected.emit(key)

    def set_dataset_status(self, available: bool, text: str) -> None:
        color = THEME_COLORS["success"] if available else THEME_COLORS["danger"]
        self.status_value.setStyleSheet(f"font-size: 8.3pt; font-weight: 600; color: {color};")
        self.status_value.setText(text)
