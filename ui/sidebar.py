"""White left navigation sidebar with medical logo, Lucide-style icons, and dataset status."""

from __future__ import annotations

from typing import Dict, List, Tuple

from PyQt6.QtCore import QSize, Qt, pyqtSignal
from PyQt6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QVBoxLayout

from config import APP_NAME, THEME_COLORS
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
    """Fixed white sidebar with ESTra branding, 7 icon navigation items, and status."""

    page_selected = pyqtSignal(str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("Sidebar")
        self.setFixedWidth(240)
        self._buttons: Dict[str, QPushButton] = {}
        self._icon_keys: Dict[str, str] = {}

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 18, 16, 16)
        layout.setSpacing(6)

        # Brand Header with Medical Pulse Icon
        brand_row = QHBoxLayout()
        brand_row.setSpacing(10)

        logo_badge = QLabel()
        logo_badge.setFixedSize(38, 38)
        logo_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        logo_badge.setPixmap(draw_icon_pixmap("pulse", color=THEME_COLORS["primary"], size=22))
        logo_badge.setStyleSheet(
            f"background-color: {THEME_COLORS['light_blue']}; border: 1px solid #DBEAFE; border-radius: 10px;"
        )
        brand_row.addWidget(logo_badge)

        brand_text = QVBoxLayout()
        brand_text.setSpacing(1)
        brand = QLabel(APP_NAME)
        brand.setStyleSheet(
            f"font-size: 16pt; font-weight: 800; color: {THEME_COLORS['text_main']}; background: transparent;"
        )
        tag = QLabel("Early Sepsis Detection")
        tag.setStyleSheet(
            f"font-size: 8.5pt; font-weight: 500; color: {THEME_COLORS['text_secondary']}; background: transparent;"
        )
        brand_text.addWidget(brand)
        brand_text.addWidget(tag)
        brand_row.addLayout(brand_text)
        brand_row.addStretch()
        layout.addLayout(brand_row)

        divider = QFrame()
        divider.setFrameShape(QFrame.Shape.HLine)
        divider.setStyleSheet(f"background-color: {THEME_COLORS['border']}; max-height: 1px; margin: 10px 0 6px 0;")
        layout.addWidget(divider)

        nav_lbl = QLabel("ANALYTICS WORKFLOW")
        nav_lbl.setStyleSheet(
            f"font-size: 7.5pt; font-weight: 700; color: {THEME_COLORS['text_muted']}; "
            "letter-spacing: 0.8px; background: transparent; padding: 4px 6px;"
        )
        layout.addWidget(nav_lbl)

        for key, label, icon_name in NAV_ITEMS:
            btn = QPushButton(f"  {label}")
            btn.setObjectName("NavButton")
            btn.setIconSize(QSize(17, 17))
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(lambda _chk=False, k=key: self.select_page(k))
            self._buttons[key] = btn
            self._icon_keys[key] = icon_name
            layout.addWidget(btn)

        layout.addStretch()

        # Subtle Dataset Status Box
        self.status_box = QFrame()
        self.status_box.setStyleSheet(
            f"background-color: #F8FAFC; border: 1px solid {THEME_COLORS['border']}; border-radius: 10px;"
        )
        sb_layout = QVBoxLayout(self.status_box)
        sb_layout.setContentsMargins(12, 10, 12, 10)
        sb_layout.setSpacing(3)

        self.status_title = QLabel("DATASET STATUS")
        self.status_title.setStyleSheet(
            f"font-size: 7.5pt; font-weight: 700; color: {THEME_COLORS['text_muted']}; background: transparent;"
        )
        self.status_value = QLabel("Checking dataset...")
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
            is_active = k == key
            btn.setProperty("active", is_active)
            icon_color = THEME_COLORS["primary"] if is_active else THEME_COLORS["text_secondary"]
            btn.setIcon(get_icon(self._icon_keys[k], color=icon_color, size=17))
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
