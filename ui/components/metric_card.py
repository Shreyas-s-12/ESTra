"""Rounded clinical metric card widget."""

from __future__ import annotations

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QFrame, QLabel, QVBoxLayout

from config import THEME_COLORS


class MetricCard(QFrame):
    """Dark rounded KPI card with colored accent strip, value, and subtitle."""

    def __init__(
        self,
        title: str,
        value: str = "--",
        subtitle: str = "",
        accent_color: str = THEME_COLORS["primary"],
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("Card")
        self.setMinimumHeight(96)
        self.setStyleSheet(
            f"""
            QFrame#Card {{
                background-color: {THEME_COLORS['bg_card']};
                border: 1px solid {THEME_COLORS['border']};
                border-top: 3px solid {accent_color};
                border-radius: 10px;
            }}
            """
        )

        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(4)

        self.title_label = QLabel(title)
        self.title_label.setStyleSheet(
            f"color: {THEME_COLORS['text_secondary']}; font-size: 9pt; font-weight: 600; background: transparent;"
        )
        self.value_label = QLabel(value)
        self.value_label.setStyleSheet(
            f"color: {THEME_COLORS['text_main']}; font-size: 18pt; font-weight: 700; background: transparent;"
        )
        self.sub_label = QLabel(subtitle)
        self.sub_label.setStyleSheet(
            f"color: {THEME_COLORS['text_secondary']}; font-size: 8.5pt; background: transparent;"
        )
        self.sub_label.setWordWrap(True)

        layout.addWidget(self.title_label)
        layout.addWidget(self.value_label)
        layout.addWidget(self.sub_label)
        layout.addStretch()

    def set_value(self, value: str, subtitle: str | None = None) -> None:
        """Update displayed primary value and optional subtitle."""
        self.value_label.setText(value)
        if subtitle is not None:
            self.sub_label.setText(subtitle)
