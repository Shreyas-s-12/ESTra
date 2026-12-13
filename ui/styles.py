"""Centralized PyQt6 Premium Light Healthcare Analytics stylesheet & shadow helper."""

from __future__ import annotations

from PyQt6.QtGui import QColor
from PyQt6.QtWidgets import QGraphicsDropShadowEffect, QWidget

from config import THEME_COLORS


def apply_card_shadow(widget: QWidget, blur: int = 16, y_offset: int = 2) -> None:
    """Apply a subtle, restrained shadow to elevated white cards."""
    shadow = QGraphicsDropShadowEffect(widget)
    shadow.setBlurRadius(blur)
    shadow.setOffset(0, y_offset)
    shadow.setColor(QColor(15, 23, 42, 16))
    widget.setGraphicsEffect(shadow)


def get_app_stylesheet() -> str:
    c = THEME_COLORS
    return f"""
    QMainWindow, QWidget {{
        background-color: {c['bg_main']};
        color: {c['text_main']};
        font-family: "Segoe UI", "Inter", "Arial", sans-serif;
        font-size: 10pt;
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

    QFrame#Card, QGroupBox {{
        background-color: {c['bg_card']};
        border: 1px solid {c['border']};
        border-radius: 12px;
    }}

    QGroupBox {{
        margin-top: 12px;
        padding-top: 16px;
        font-size: 10.5pt;
        font-weight: 700;
        color: {c['text_main']};
    }}
    QGroupBox::title {{
        subcontrol-origin: margin;
        subcontrol-position: top left;
        left: 14px;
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
        border-radius: 8px;
        padding: 7px 14px;
        font-size: 9.5pt;
        font-weight: 600;
    }}
    QPushButton:hover {{
        background-color: #F8FAFC;
        border-color: #CBD5E1;
    }}
    QPushButton:pressed {{
        background-color: {c['bg_card_alt']};
    }}
    QPushButton:disabled {{
        color: {c['text_muted']};
        background-color: #F8FAFC;
        border-color: {c['border']};
    }}

    QPushButton#PrimaryBtn {{
        background-color: {c['primary']};
        border: 1px solid {c['primary']};
        color: #FFFFFF;
    }}
    QPushButton#PrimaryBtn:hover {{
        background-color: {c['primary_hover']};
        border-color: {c['primary_hover']};
    }}
    QPushButton#PrimaryBtn:pressed {{
        background-color: #1E40AF;
    }}
    QPushButton#PrimaryBtn:disabled {{
        background-color: #93C5FD;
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
    QPushButton#DangerBtn:pressed {{
        background-color: #FECACA;
    }}
    QPushButton#DangerBtn:disabled {{
        background-color: #F8FAFC;
        border-color: {c['border']};
        color: {c['text_muted']};
    }}

    QPushButton#NavButton {{
        background-color: transparent;
        border: 1px solid transparent;
        border-radius: 8px;
        text-align: left;
        padding: 10px 12px;
        color: {c['text_secondary']};
        font-size: 10pt;
        font-weight: 600;
    }}
    QPushButton#NavButton:hover {{
        background-color: #F8FAFC;
        color: {c['text_main']};
    }}
    QPushButton#NavButton[active="true"] {{
        background-color: {c['light_blue']};
        border: 1px solid #DBEAFE;
        color: {c['primary']};
        font-weight: 700;
    }}

    QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QTextEdit {{
        background-color: #FFFFFF;
        color: {c['text_main']};
        border: 1px solid {c['border']};
        border-radius: 8px;
        padding: 6px 10px;
        selection-background-color: #DBEAFE;
        selection-color: {c['text_main']};
    }}
    QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus, QTextEdit:focus {{
        border-color: {c['primary']};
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
        alternate-background-color: #F8FAFC;
        color: {c['text_main']};
        gridline-color: {c['border']};
        border: 1px solid {c['border']};
        border-radius: 8px;
        selection-background-color: #DBEAFE;
        selection-color: #1E3A8A;
    }}
    QHeaderView::section {{
        background-color: #F1F5F9;
        color: #475569;
        padding: 7px 8px;
        border: none;
        border-right: 1px solid {c['border']};
        border-bottom: 1px solid {c['border']};
        font-weight: 700;
        font-size: 9pt;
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
        border-radius: 8px;
        text-align: center;
        color: {c['text_main']};
        font-weight: 600;
        height: 20px;
    }}
    QProgressBar::chunk {{
        background-color: {c['primary']};
        border-radius: 7px;
    }}

    QTabWidget::pane {{
        border: 1px solid {c['border']};
        background-color: {c['bg_card']};
        border-radius: 10px;
        top: -1px;
    }}
    QTabBar::tab {{
        background-color: #F1F5F9;
        color: {c['text_secondary']};
        padding: 8px 16px;
        margin-right: 4px;
        border-top-left-radius: 8px;
        border-top-right-radius: 8px;
        border: 1px solid {c['border']};
        font-weight: 600;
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
        padding: 2px 10px;
    }}

    QScrollArea {{
        background-color: {c['bg_main']};
        border: none;
    }}

    QScrollBar:vertical, QScrollBar:horizontal {{
        background: #F1F5F9;
        width: 10px;
        height: 10px;
        border-radius: 5px;
    }}
    QScrollBar::handle:vertical, QScrollBar::handle:horizontal {{
        background: #CBD5E1;
        border-radius: 5px;
        min-height: 24px;
        min-width: 24px;
    }}
    QScrollBar::handle:hover {{
        background: #94A3B8;
    }}
    """
