"""Compact futuristic clinical metric panel with subtle top accent line and icon badge."""

from __future__ import annotations

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QFrame, QHBoxLayout, QLabel, QVBoxLayout

from config import THEME_COLORS
from ui.icons import draw_icon_pixmap
from ui.theme.light_theme import apply_panel_shadow


class MetricCard(QFrame):
    """Precision white metric panel with top accent line, large numeric readout, and icon."""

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
        self.setMinimumHeight(92)
        apply_panel_shadow(self)

        # Subtle 2px clinical accent bar at top
        self.setStyleSheet(
            f"""
            QFrame#Card {{
                background-color: {THEME_COLORS['bg_card']};
                border: 1px solid {THEME_COLORS['border']};
                border-top: 2px solid {accent_color};
                border-radius: 8px;
            }}
            """
        )

        outer = QVBoxLayout(self)
        outer.setContentsMargins(14, 11, 14, 11)
        outer.setSpacing(4)

        top_row = QHBoxLayout()
        top_row.setSpacing(6)

        self.title_label = QLabel(title)
        self.title_label.setStyleSheet(
            f"color: {THEME_COLORS['text_secondary']}; font-size: 8.8pt; font-weight: 600; background: transparent;"
        )
        top_row.addWidget(self.title_label, 1)

        self.icon_badge = QLabel()
        self.icon_badge.setFixedSize(26, 26)
        self.icon_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.icon_badge.setPixmap(draw_icon_pixmap(icon_name, color=accent_color, size=14))
        self.icon_badge.setStyleSheet(
            f"background-color: {icon_bg}; border-radius: 6px; border: none;"
        )
        top_row.addWidget(self.icon_badge)
        outer.addLayout(top_row)

        self.value_label = QLabel(value)
        self.value_label.setStyleSheet(
            f"color: {THEME_COLORS['text_main']}; font-size: 20pt; font-weight: 700; background: transparent;"
        )
        outer.addWidget(self.value_label)

        self.sub_label = QLabel(subtitle)
        self.sub_label.setStyleSheet(
            f"color: {THEME_COLORS['text_muted']}; font-size: 8.2pt; font-weight: 500; background: transparent;"
        )
        self.sub_label.setWordWrap(True)
        outer.addWidget(self.sub_label)
        outer.addStretch()

    def set_value(self, value: str, subtitle: str | None = None) -> None:
        """Update displayed numeric value and optional supporting statistic."""
        self.value_label.setText(value)
        if subtitle is not None:
            self.sub_label.setText(subtitle)
