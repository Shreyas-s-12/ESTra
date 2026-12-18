"""Reusable plain-language chart & comparison explanation cards with collapsible Advanced Details."""

from __future__ import annotations

from typing import List, Optional, Tuple

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ui.styles import apply_card_shadow


class _BaseExplanationCard(QFrame):
    """Clean white explanation box with clear sections and a collapsed-by-default Advanced Details drawer."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setObjectName("Card")
        apply_card_shadow(self)

        self._root = QVBoxLayout(self)
        self._root.setContentsMargins(14, 12, 14, 12)
        self._root.setSpacing(8)

        self._grid = QGridLayout()
        self._grid.setHorizontalSpacing(14)
        self._grid.setVerticalSpacing(8)
        self._root.addLayout(self._grid)

        # Collapsible Advanced Details footer
        adv_bar = QHBoxLayout()
        self._adv_btn = QPushButton("▸ Advanced Details (Technical Values)")
        self._adv_btn.setCheckable(True)
        self._adv_btn.setChecked(False)
        self._adv_btn.setStyleSheet(
            "QPushButton { background: transparent; border: none; color: #475569; font-size: 11px; "
            "font-weight: 600; text-align: left; padding: 2px 4px; }"
            "QPushButton:hover { color: #2563EB; }"
        )
        self._adv_btn.toggled.connect(self._toggle_advanced)
        adv_bar.addWidget(self._adv_btn)
        adv_bar.addStretch(1)
        self._root.addLayout(adv_bar)

        self._adv_box = QLabel("")
        self._adv_box.setWordWrap(True)
        self._adv_box.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self._adv_box.setStyleSheet(
            "background: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 6px; padding: 8px 10px; "
            "color: #334155; font-size: 11px;"
        )
        self._adv_box.setVisible(False)
        self._root.addWidget(self._adv_box)

    def _toggle_advanced(self, checked: bool) -> None:
        self._adv_box.setVisible(checked)
        self._adv_btn.setText(
            "▾ Hide Advanced Details (Technical Values)" if checked else "▸ Advanced Details (Technical Values)"
        )

    def _make_section(self, title: str, accent_bg: str, border_col: str, title_col: str) -> tuple[QFrame, QLabel]:
        box = QFrame()
        box.setStyleSheet(
            f"QFrame {{ background: {accent_bg}; border: 1px solid {border_col}; border-radius: 8px; }}"
        )
        lay = QVBoxLayout(box)
        lay.setContentsMargins(10, 8, 10, 8)
        lay.setSpacing(4)

        t_lbl = QLabel(title)
        t_lbl.setStyleSheet(f"border: none; background: transparent; color: {title_col}; font-size: 12px; font-weight: 700;")
        lay.addWidget(t_lbl)

        body_lbl = QLabel("—")
        body_lbl.setWordWrap(True)
        body_lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        body_lbl.setStyleSheet("border: none; background: transparent; color: #0F172A; font-size: 12px;")
        lay.addWidget(body_lbl)
        return box, body_lbl

    def set_advanced_details(self, text: str) -> None:
        clean = (text or "").strip()
        self._adv_box.setText(clean or "No additional technical metrics available.")


class PlainExplanationPanel(_BaseExplanationCard):
    """3-block explanation panel: What am I looking at? | What happened? | Why does it matter?"""

    def __init__(
        self,
        why_title: str = "Why does it matter?",
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        b1, self._looking_lbl = self._make_section("What am I looking at?", "#F8FAFC", "#E2E8F0", "#1E40AF")
        b2, self._happened_lbl = self._make_section("What happened?", "#EFF6FF", "#BFDBFE", "#1D4ED8")
        b3, self._why_lbl = self._make_section(why_title, "#FFFBEB", "#FDE68A", "#B45309")

        # Optional 4-metric strip at the top of "What happened?" (Starting, Lowest, Highest, Final)
        self._metrics_host = QWidget()
        self._metrics_host.setStyleSheet("background: transparent; border: none;")
        m_grid = QGridLayout(self._metrics_host)
        m_grid.setContentsMargins(0, 2, 0, 4)
        m_grid.setSpacing(6)
        self._metric_boxes: List[Tuple[QLabel, QLabel]] = []
        for idx in range(4):
            tile = QFrame()
            tile.setStyleSheet(
                "QFrame { background: #FFFFFF; border: 1px solid #93C5FD; border-radius: 6px; }"
            )
            tl = QVBoxLayout(tile)
            tl.setContentsMargins(8, 5, 8, 5)
            tl.setSpacing(1)
            k_lbl = QLabel("--")
            k_lbl.setStyleSheet("border: none; background: transparent; color: #475569; font-size: 10px; font-weight: 600;")
            v_lbl = QLabel("--")
            v_lbl.setStyleSheet("border: none; background: transparent; color: #0F172A; font-size: 12px; font-weight: 700;")
            tl.addWidget(k_lbl)
            tl.addWidget(v_lbl)
            m_grid.addWidget(tile, 0, idx)
            self._metric_boxes.append((k_lbl, v_lbl))
        self._metrics_host.setVisible(False)
        b2_layout = b2.layout()
        if b2_layout is not None:
            b2_layout.insertWidget(1, self._metrics_host)

        self._grid.addWidget(b1, 0, 0)
        self._grid.addWidget(b2, 0, 1)
        self._grid.addWidget(b3, 0, 2)
        self._grid.setColumnStretch(0, 1)
        self._grid.setColumnStretch(1, 2)
        self._grid.setColumnStretch(2, 1)

    def set_explanation(
        self,
        what_looking: str,
        what_happened: str,
        why_matters: str,
        advanced_details: str = "",
        happened_metrics: Optional[List[Tuple[str, str]]] = None,
    ) -> None:
        if happened_metrics and len(happened_metrics) >= 4:
            for (k_lbl, v_lbl), (m_title, m_val) in zip(self._metric_boxes, happened_metrics[:4]):
                k_lbl.setText(m_title)
                v_lbl.setText(m_val)
            self._metrics_host.setVisible(True)
        else:
            self._metrics_host.setVisible(False)
        self._looking_lbl.setText(what_looking or "—")
        self._happened_lbl.setText(what_happened or "—")
        self._why_lbl.setText(why_matters or "—")
        self.set_advanced_details(advanced_details)


class ComparisonExplanationPanel(_BaseExplanationCard):
    """4-block comparison panel: Patient 1 | Patient 2 | Main difference | What should I understand?"""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        b1, self._p1_lbl = self._make_section("Patient 1", "#EFF6FF", "#BFDBFE", "#1D4ED8")
        b2, self._p2_lbl = self._make_section("Patient 2", "#FEF2F2", "#FECACA", "#B91C1C")
        b3, self._diff_lbl = self._make_section("Main difference", "#F8FAFC", "#CBD5E1", "#0F172A")
        b4, self._under_lbl = self._make_section("What should I understand?", "#FFFBEB", "#FDE68A", "#B45309")

        self._grid.addWidget(b1, 0, 0)
        self._grid.addWidget(b2, 0, 1)
        self._grid.addWidget(b3, 1, 0)
        self._grid.addWidget(b4, 1, 1)
        self._grid.setColumnStretch(0, 1)
        self._grid.setColumnStretch(1, 1)

    def set_comparison(
        self,
        patient_1: str,
        patient_2: str,
        main_difference: str,
        what_understand: str,
        advanced_details: str = "",
    ) -> None:
        self._p1_lbl.setText(patient_1 or "—")
        self._p2_lbl.setText(patient_2 or "—")
        self._diff_lbl.setText(main_difference or "—")
        self._under_lbl.setText(what_understand or "—")
        self.set_advanced_details(advanced_details)
