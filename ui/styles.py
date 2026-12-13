"""Global PyQt6 dark-navy clinical analytics stylesheet for ESTra."""

from config import THEME_COLORS


def get_app_stylesheet() -> str:
    c = THEME_COLORS
    return f"""
    QMainWindow, QWidget {{
        background-color: {c['bg_main']};
        color: {c['text_main']};
        font-family: "Segoe UI", "Calibri", sans-serif;
        font-size: 10pt;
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
        border-radius: 10px;
    }}

    QGroupBox {{
        margin-top: 12px;
        padding-top: 14px;
        font-weight: bold;
        color: {c['text_main']};
    }}
    QGroupBox::title {{
        subcontrol-origin: margin;
        subcontrol-position: top left;
        left: 12px;
        padding: 0 6px;
        color: {c['secondary']};
    }}

    QPushButton {{
        background-color: {c['bg_card_alt']};
        color: {c['text_main']};
        border: 1px solid {c['border']};
        border-radius: 6px;
        padding: 7px 14px;
        font-weight: 600;
    }}
    QPushButton:hover {{
        background-color: #243754;
        border-color: {c['primary']};
    }}
    QPushButton:pressed {{
        background-color: #162235;
    }}
    QPushButton:disabled {{
        color: {c['text_secondary']};
        background-color: #121B2B;
        border-color: #1E293B;
    }}

    QPushButton#PrimaryBtn {{
        background-color: {c['primary']};
        border-color: {c['primary']};
        color: #FFFFFF;
    }}
    QPushButton#PrimaryBtn:hover {{
        background-color: {c['primary_hover']};
    }}

    QPushButton#DangerBtn {{
        background-color: #7F1D1D;
        border-color: {c['danger']};
        color: #FFFFFF;
    }}
    QPushButton#DangerBtn:hover {{
        background-color: {c['danger']};
    }}

    QPushButton#NavButton {{
        background-color: transparent;
        border: none;
        border-left: 3px solid transparent;
        border-radius: 6px;
        text-align: left;
        padding: 10px 14px;
        color: {c['text_secondary']};
        font-size: 10pt;
        font-weight: 600;
    }}
    QPushButton#NavButton:hover {{
        background-color: {c['bg_card']};
        color: {c['text_main']};
    }}
    QPushButton#NavButton[active="true"] {{
        background-color: {c['bg_card']};
        border-left: 3px solid {c['primary']};
        color: {c['text_main']};
    }}

    QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QTextEdit {{
        background-color: #0F172A;
        color: {c['text_main']};
        border: 1px solid {c['border']};
        border-radius: 6px;
        padding: 5px 8px;
        selection-background-color: {c['primary']};
    }}
    QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {{
        border-color: {c['primary']};
    }}

    QComboBox QAbstractItemView {{
        background-color: {c['bg_card']};
        color: {c['text_main']};
        selection-background-color: {c['primary']};
        border: 1px solid {c['border']};
    }}

    QCheckBox {{
        spacing: 8px;
        color: {c['text_main']};
        background: transparent;
    }}

    QTableView {{
        background-color: #0E1726;
        alternate-background-color: #131F33;
        color: {c['text_main']};
        gridline-color: #1E2D45;
        border: 1px solid {c['border']};
        border-radius: 6px;
        selection-background-color: #1D4ED8;
        selection-color: #FFFFFF;
    }}
    QHeaderView::section {{
        background-color: {c['bg_sidebar']};
        color: {c['secondary']};
        padding: 6px 8px;
        border: none;
        border-right: 1px solid {c['border']};
        border-bottom: 1px solid {c['border']};
        font-weight: bold;
    }}

    QProgressBar {{
        background-color: #0F172A;
        border: 1px solid {c['border']};
        border-radius: 6px;
        text-align: center;
        color: {c['text_main']};
        height: 20px;
    }}
    QProgressBar::chunk {{
        background-color: {c['primary']};
        border-radius: 5px;
    }}

    QTabWidget::pane {{
        border: 1px solid {c['border']};
        background-color: {c['bg_card']};
        border-radius: 8px;
    }}
    QTabBar::tab {{
        background-color: {c['bg_sidebar']};
        color: {c['text_secondary']};
        padding: 8px 16px;
        margin-right: 4px;
        border-top-left-radius: 6px;
        border-top-right-radius: 6px;
        border: 1px solid {c['border']};
    }}
    QTabBar::tab:selected {{
        background-color: {c['bg_card']};
        color: {c['text_main']};
        border-bottom-color: {c['bg_card']};
    }}

    QStatusBar {{
        background-color: {c['bg_sidebar']};
        color: {c['text_secondary']};
        border-top: 1px solid {c['border']};
    }}

    QScrollBar:vertical, QScrollBar:horizontal {{
        background: #0F172A;
        width: 10px;
        height: 10px;
    }}
    QScrollBar::handle:vertical, QScrollBar::handle:horizontal {{
        background: #334155;
        border-radius: 5px;
        min-height: 24px;
        min-width: 24px;
    }}
    QScrollBar::handle:hover {{
        background: {c['primary']};
    }}
    """
