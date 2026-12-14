"""Reusable futuristic clinical intelligence PyQt6 UI primitives."""

from __future__ import annotations

from typing import List, Tuple

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from config import THEME_COLORS
from ui.icons import draw_icon_pixmap
from ui.theme.light_theme import apply_panel_shadow


class SectionHeader(QWidget):
    """Structured futuristic page/section header with optional right-side controls."""

    def __init__(
        self,
        title: str,
        subtitle: str = "",
        uppercase_kicker: str = "",
        parent=None,
    ) -> None:
        super().__init__(parent)
        outer = QHBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(12)

        col = QVBoxLayout()
        col.setSpacing(2)
        if uppercase_kicker:
            kicker = QLabel(uppercase_kicker)
            kicker.setStyleSheet(
                f"font-size: 7.8pt; font-weight: 700; letter-spacing: 1px; color: {THEME_COLORS['primary']};"
            )
            col.addWidget(kicker)

        self.title_lbl = QLabel(title)
        self.title_lbl.setStyleSheet(
            f"font-size: 19pt; font-weight: 800; letter-spacing: -0.3px; color: {THEME_COLORS['text_main']};"
        )
        col.addWidget(self.title_lbl)

        if subtitle:
            self.sub_lbl = QLabel(subtitle)
            self.sub_lbl.setWordWrap(True)
            self.sub_lbl.setStyleSheet(
                f"font-size: 9.5pt; color: {THEME_COLORS['text_secondary']};"
            )
            col.addWidget(self.sub_lbl)

        outer.addLayout(col, 1)
        self.actions_layout = QHBoxLayout()
        self.actions_layout.setSpacing(8)
        outer.addLayout(self.actions_layout)


class StatusPill(QLabel):
    """Compact semantic status pill (success, info, warning, critical)."""

    STYLES = {
        "success": ("#F0FDF4", "#BBF7D0", THEME_COLORS["success"]),
        "info": (THEME_COLORS["light_blue"], "#DBEAFE", THEME_COLORS["primary"]),
        "cyan": (THEME_COLORS["light_cyan"], "#A5F3FC", "#0891B2"),
        "warning": ("#FFFBEB", "#FDE68A", THEME_COLORS["warning"]),
        "danger": ("#FEF2F2", "#FECACA", THEME_COLORS["danger"]),
        "neutral": ("#F8FAFC", THEME_COLORS["border"], THEME_COLORS["text_secondary"]),
    }

    def __init__(self, text: str = "", kind: str = "neutral", parent=None) -> None:
        super().__init__(text, parent)
        self.setSizePolicy(QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Fixed)
        self.set_state(text, kind)

    def set_state(self, text: str, kind: str = "neutral") -> None:
        bg, brd, fg = self.STYLES.get(kind, self.STYLES["neutral"])
        self.setText(text)
        self.setStyleSheet(
            f"background-color: {bg}; color: {fg}; border: 1px solid {brd}; "
            "border-radius: 12px; padding: 4px 10px; font-size: 8.3pt; font-weight: 700;"
        )
        self.adjustSize()
        self.updateGeometry()


class PipelineStepStrip(QFrame):
    """Horizontal 5-stage pipeline telemetry bar for Data Pipeline Studio."""

    def __init__(self, stages: List[Tuple[str, str]], parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("Card")
        apply_panel_shadow(self)

        self._step_badges: List[StatusPill] = []
        self._step_frames: List[QFrame] = []

        lay = QHBoxLayout(self)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(8)

        for idx, (code, label) in enumerate(stages):
            box = QFrame()
            box.setStyleSheet(
                f"background-color: {THEME_COLORS['bg_card_alt']}; "
                f"border: 1px solid {THEME_COLORS['border']}; border-radius: 6px;"
            )
            bl = QVBoxLayout(box)
            bl.setContentsMargins(10, 8, 10, 8)
            bl.setSpacing(4)

            top = QHBoxLayout()
            c_lbl = QLabel(code)
            c_lbl.setStyleSheet(
                f"font-size: 7.8pt; font-weight: 800; color: {THEME_COLORS['primary']}; border: none;"
            )
            pill = StatusPill("Pending", "neutral")
            top.addWidget(c_lbl)
            top.addStretch()
            top.addWidget(pill)
            bl.addLayout(top)

            t_lbl = QLabel(label)
            t_lbl.setStyleSheet(
                f"font-size: 9pt; font-weight: 700; color: {THEME_COLORS['text_main']}; border: none;"
            )
            bl.addWidget(t_lbl)

            self._step_badges.append(pill)
            self._step_frames.append(box)
            lay.addWidget(box, 1)

            if idx < len(stages) - 1:
                arrow = QLabel("→")
                arrow.setAlignment(Qt.AlignmentFlag.AlignCenter)
                arrow.setStyleSheet(
                    f"color: {THEME_COLORS['text_muted']}; font-size: 12pt; font-weight: 700;"
                )
                lay.addWidget(arrow)

    def set_step_state(self, index: int, text: str, kind: str) -> None:
        if 0 <= index < len(self._step_badges):
            self._step_badges[index].set_state(text, kind)
            border_col = {
                "success": "#86EFAC",
                "info": "#93C5FD",
                "danger": "#FCA5A5",
            }.get(kind, THEME_COLORS["border"])
            bg_col = {
                "info": THEME_COLORS["light_blue"],
                "success": "#F0FDF4",
                "danger": "#FEF2F2",
            }.get(kind, THEME_COLORS["bg_card_alt"])
            self._step_frames[index].setStyleSheet(
                f"background-color: {bg_col}; border: 1px solid {border_col}; border-radius: 6px;"
            )


class TelemetryBanner(QFrame):
    """Compact icon-paired notification banner (info, warning, success, critical)."""

    def __init__(self, text: str, kind: str = "info", parent=None) -> None:
        super().__init__(parent)
        self.lay = QHBoxLayout(self)
        self.lay.setContentsMargins(12, 8, 12, 8)
        self.lay.setSpacing(10)

        self.icon_lbl = QLabel()
        self.icon_lbl.setFixedSize(20, 20)
        self.text_lbl = QLabel(text)
        self.text_lbl.setWordWrap(True)
        self.lay.addWidget(self.icon_lbl)
        self.lay.addWidget(self.text_lbl, 1)
        self.set_message(text, kind)

    def set_message(self, text: str, kind: str = "info") -> None:
        styles = {
            "info": (THEME_COLORS["light_blue"], "#BFDBFE", THEME_COLORS["primary"], "pulse"),
            "warning": ("#FFFBEB", "#FDE68A", "#92400E", "alert"),
            "success": ("#F0FDF4", "#BBF7D0", "#166534", "check"),
            "danger": ("#FEF2F2", "#FECACA", "#991B1B", "alert"),
        }
        bg, brd, fg, icon = styles.get(kind, styles["info"])
        self.setStyleSheet(
            f"background-color: {bg}; border: 1px solid {brd}; border-left: 3px solid {fg}; border-radius: 6px;"
        )
        self.icon_lbl.setPixmap(draw_icon_pixmap(icon, color=fg, size=16))
        self.text_lbl.setText(text)
        self.text_lbl.setStyleSheet(f"color: {fg}; font-size: 9pt; font-weight: 600;")
