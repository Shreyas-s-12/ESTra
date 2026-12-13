"""Clean white rounded clinical KPI card widget with icon badge and soft shadow."""

from __future__ import annotations

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QFrame, QHBoxLayout, QLabel, QVBoxLayout

from config import THEME_COLORS
from ui.icons import draw_icon_pixmap
from ui.styles import apply_card_shadow


class MetricCard(QFrame):
    """Elevated white metric card with subtle border, icon pill, value, and supporting label."""

    def __init__(
        self,
        title: str,
        value: str = "--",
        subtitle: str = "",
        accent_color: str = THEME_COLORS["primary"],
        icon_name: str = "pulse",
        icon_bg: str = THEME_COLORS["light_blue"],
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("Card")
        self.setMinimumHeight(102)
        apply_card_shadow(self)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(16, 14, 16, 14)
        outer.setSpacing(6)

        # Top row: Metric title + icon badge
        top_row = QHBoxLayout()
        top_row.setSpacing(8)

        self.title_label = QLabel(title)
        self.title_label.setStyleSheet(
            f"color: {THEME_COLORS['text_secondary']}; font-size: 9.5pt; font-weight: 600; background: transparent;"
        )
        top_row.addWidget(self.title_label, 1)

        self.icon_badge = QLabel()
        self.icon_badge.setFixedSize(32, 32)
        self.icon_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.icon_badge.setPixmap(draw_icon_pixmap(icon_name, color=accent_color, size=17))
        self.icon_badge.setStyleSheet(
            f"background-color: {icon_bg}; border-radius: 8px; border: none;"
        )
        top_row.addWidget(self.icon_badge)
        outer.addLayout(top_row)

        self.value_label = QLabel(value)
        self.value_label.setStyleSheet(
            f"color: {THEME_COLORS['text_main']}; font-size: 19pt; font-weight: 700; background: transparent;"
        )
        outer.addWidget(self.value_label)

        self.sub_label = QLabel(subtitle)
        self.sub_label.setStyleSheet(
            f"color: {THEME_COLORS['text_muted']}; font-size: 8.5pt; font-weight: 500; background: transparent;"
        )
        self.sub_label.setWordWrap(True)
        outer.addWidget(self.sub_label)
        outer.addStretch()

    def set_value(self, value: str, subtitle: str | None = None) -> None:
        """Update displayed primary value and optional supporting label."""
        self.value_label.setText(value)
        if subtitle is not None:
            self.sub_label.setText(subtitle)
