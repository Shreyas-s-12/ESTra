"""Futuristic Clinical Intelligence light-theme design tokens and global QSS."""

from __future__ import annotations

from PyQt6.QtGui import QColor
from PyQt6.QtWidgets import QGraphicsDropShadowEffect, QWidget

from config import THEME_COLORS

PALETTE = THEME_COLORS


def apply_panel_shadow(widget: QWidget, blur: int = 12, y_offset: int = 2) -> None:
    """Apply a crisp, restrained elevation shadow to white clinical panels."""
    shadow = QGraphicsDropShadowEffect(widget)
    shadow.setBlurRadius(blur)
    shadow.setOffset(0, y_offset)
    shadow.setColor(QColor(15, 23, 42, 12))
    widget.setGraphicsEffect(shadow)


def build_light_stylesheet() -> str:
    """Return the centralized PyQt6 stylesheet for the futuristic clinical light UI."""
    c = PALETTE
    return f"""
    QMainWindow, QWidget {{
        background-color: {c['bg_main']};
        color: {c['text_main']};
        font-family: "Segoe UI", "Inter", "Arial", sans-serif;
        font-size: 9.8pt;
    }}

    QDialog, QMessageBox {{
        background-color: {c['bg_card']};
        color: {c['text_main']};
    }}

    QFrame#Sidebar {{
        background-color: {c['bg_sidebar']};
        border-right: 1px solid {c['border']};
    }}

    QFrame#HeaderBar {{
        background-color: {c['bg_sidebar']};
        border-bottom: 1px solid {c['border']};
    }}

    QFrame#Card, QFrame#Panel, QGroupBox {{
        background-color: {c['bg_card']};
        border: 1px solid {c['border']};
        border-radius: 8px;
    }}

    QFrame#SubtlePanel {{
        background-color: {c['bg_card_alt']};
        border: 1px solid {c['border']};
        border-radius: 8px;
    }}

    QGroupBox {{
        margin-top: 10px;
        padding-top: 14px;
        font-size: 10pt;
        font-weight: 700;
        color: {c['text_main']};
    }}
    QGroupBox::title {{
        subcontrol-origin: margin;
        subcontrol-position: top left;
        left: 12px;
        padding: 0 6px;
        background-color: {c['bg_card']};
        color: {c['primary']};
    }}

    QLabel {{
        background: transparent;
    }}

    QPushButton {{
        background-color: {c['bg_card']};
        color: {c['text_main']};
        border: 1px solid {c['border']};
        border-radius: 6px;
        padding: 6px 13px;
        font-size: 9.2pt;
        font-weight: 600;
    }}
    QPushButton:hover {{
        background-color: {c['bg_card_alt']};
        border-color: #CBD5E1;
    }}
    QPushButton:pressed {{
        background-color: #EEF2F6;
    }}
    QPushButton:disabled {{
        color: {c['text_muted']};
        background-color: {c['bg_card_alt']};
        border-color: {c['border']};
    }}

    QPushButton#PrimaryBtn {{
        background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 {c['primary']}, stop:1 {c['secondary']});
        border: 1px solid {c['primary']};
        color: #FFFFFF;
    }}
    QPushButton#PrimaryBtn:hover {{
        background: {c['primary_hover']};
        border-color: {c['primary_hover']};
    }}
    QPushButton#PrimaryBtn:pressed {{
        background: #1E40AF;
    }}
    QPushButton#PrimaryBtn:disabled {{
        background: #93C5FD;
        border-color: #93C5FD;
        color: #FFFFFF;
    }}

    QPushButton#DangerBtn {{
        background-color: #FEF2F2;
        border: 1px solid #FECACA;
        color: {c['danger']};
    }}
    QPushButton#DangerBtn:hover {{
        background-color: #FEE2E2;
        border-color: {c['danger']};
    }}
    QPushButton#DangerBtn:disabled {{
        background-color: {c['bg_card_alt']};
        border-color: {c['border']};
        color: {c['text_muted']};
    }}

    QPushButton#NavButton {{
        background-color: transparent;
        border: 1px solid transparent;
        border-left: 3px solid transparent;
        border-radius: 6px;
        text-align: left;
        padding: 8px 11px;
        color: {c['text_secondary']};
        font-size: 9.5pt;
        font-weight: 600;
    }}
    QPushButton#NavButton:hover {{
        background-color: {c['bg_card_alt']};
        color: {c['text_main']};
    }}
    QPushButton#NavButton[active="true"] {{
        background-color: {c['light_blue']};
        border-left: 3px solid {c['primary']};
        color: {c['primary']};
        font-weight: 700;
    }}

    QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QTextEdit {{
        background-color: #FFFFFF;
        color: {c['text_main']};
        border: 1px solid {c['border']};
        border-radius: 6px;
        padding: 5px 9px;
        selection-background-color: #DBEAFE;
        selection-color: {c['text_main']};
    }}
    QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus, QTextEdit:focus {{
        border: 1.5px solid {c['primary']};
    }}

    QComboBox::drop-down {{
        border: none;
        width: 22px;
    }}
    QComboBox QAbstractItemView {{
        background-color: #FFFFFF;
        color: {c['text_main']};
        selection-background-color: {c['light_blue']};
        selection-color: {c['primary']};
        border: 1px solid {c['border']};
        outline: 0;
    }}

    QCheckBox {{
        spacing: 8px;
        color: {c['text_main']};
        background: transparent;
    }}

    QTableView {{
        background-color: #FFFFFF;
        alternate-background-color: {c['bg_card_alt']};
        color: {c['text_main']};
        gridline-color: {c['border']};
        border: 1px solid {c['border']};
        border-radius: 6px;
        selection-background-color: #DBEAFE;
        selection-color: {c['text_main']};
    }}
    QHeaderView::section {{
        background-color: #F1F5F9;
        color: {c['text_secondary']};
        padding: 6px 8px;
        border: none;
        border-right: 1px solid {c['border']};
        border-bottom: 1px solid {c['border']};
        font-weight: 700;
        font-size: 8.8pt;
    }}
    QTableCornerButton::section {{
        background-color: #F1F5F9;
        border: none;
        border-right: 1px solid {c['border']};
        border-bottom: 1px solid {c['border']};
    }}

    QProgressBar {{
        background-color: {c['bg_card_alt']};
        border: 1px solid {c['border']};
        border-radius: 6px;
        text-align: center;
        color: {c['text_main']};
        font-weight: 600;
        font-size: 8.5pt;
        height: 18px;
    }}
    QProgressBar::chunk {{
        background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 {c['primary']}, stop:1 {c['cyan']});
        border-radius: 5px;
    }}

    QTabWidget::pane {{
        border: 1px solid {c['border']};
        background-color: {c['bg_card']};
        border-radius: 8px;
        top: -1px;
    }}
    QTabBar::tab {{
        background-color: {c['bg_card_alt']};
        color: {c['text_secondary']};
        padding: 7px 15px;
        margin-right: 4px;
        border-top-left-radius: 6px;
        border-top-right-radius: 6px;
        border: 1px solid {c['border']};
        font-weight: 600;
        font-size: 9pt;
    }}
    QTabBar::tab:hover {{
        color: {c['text_main']};
    }}
    QTabBar::tab:selected {{
        background-color: #FFFFFF;
        color: {c['primary']};
        border-bottom-color: #FFFFFF;
        font-weight: 700;
    }}

    QStatusBar {{
        background-color: #FFFFFF;
        color: {c['text_secondary']};
        border-top: 1px solid {c['border']};
        padding: 2px 12px;
        font-size: 8.8pt;
    }}

    QScrollArea {{
        background-color: {c['bg_main']};
        border: none;
    }}

    QScrollBar:vertical, QScrollBar:horizontal {{
        background: #F1F5F9;
        width: 9px;
        height: 9px;
        border-radius: 4px;
    }}
    QScrollBar::handle:vertical, QScrollBar::handle:horizontal {{
        background: #CBD5E1;
        border-radius: 4px;
        min-height: 24px;
        min-width: 24px;
    }}
    QScrollBar::handle:hover {{
        background: #94A3B8;
    }}
    """
