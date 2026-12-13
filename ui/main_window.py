"""Main desktop window with white header bar, fixed white sidebar, and 7 stacked pages."""

from __future__ import annotations

from typing import Dict, Tuple

from PyQt6.QtCore import QSize
from PyQt6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QStackedWidget,
    QStatusBar,
    QVBoxLayout,
    QWidget,
)

from backend.dataset_manager import get_dataset_status
from config import (
    APP_TITLE,
    PREPROCESSING_PIPELINE_PATH,
    RESEARCH_DISCLAIMER,
    THEME_COLORS,
    XGBOOST_MODEL_PATH,
)
from ui.clinical_analysis import ClinicalAnalysisPage
from ui.dashboard import DashboardPage
from ui.dataset_viewer import DatasetViewerWidget
from ui.icons import get_icon
from ui.model_evaluation import ModelEvaluationPage
from ui.model_training import ModelTrainingPage
from ui.patient_prediction import PatientPredictionPage
from ui.preprocessing_view import PreprocessingPage
from ui.sidebar import SidebarWidget


class MainWindow(QMainWindow):
    """Primary ESTra PyQt6 desktop application window (Premium Light Theme)."""

    PAGE_META: Dict[str, Tuple[str, str]] = {
        "overview": ("Overview", "Clinical Intelligence Dashboard and cohort-level metrics"),
        "explorer": ("Dataset Explorer", "Inspect patient CSV files, search records, and export cohorts"),
        "clinical": ("Clinical Analysis", "Explore 40 clinical predictors, distributions, and correlations"),
        "preprocessing": ("Preprocessing", "Validate data, configure patient-safe imputation, and split cohorts"),
        "training": ("Model Training", "Configure and train the baseline XGBoost early sepsis model"),
        "evaluation": ("Model Evaluation", "Assess performance strictly on the untouched patient-level test set"),
        "prediction": ("Patient Prediction", "Run hourly retrospective risk probability scoring per patient"),
    }

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle(APP_TITLE)
        self.resize(1440, 900)
        self.setMinimumSize(1120, 720)

        central = QWidget(self)
        self.setCentralWidget(central)
        outer = QHBoxLayout(central)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # Left White Sidebar
        self.sidebar = SidebarWidget(self)
        outer.addWidget(self.sidebar)

        # Right Area: White Header Bar + Light-Grey Main Content
        right_wrap = QWidget(self)
        right_layout = QVBoxLayout(right_wrap)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(0)

        header = QFrame()
        header.setObjectName("HeaderBar")
        header.setFixedHeight(64)
        h_layout = QHBoxLayout(header)
        h_layout.setContentsMargins(22, 8, 22, 8)
        h_layout.setSpacing(12)

        title_col = QVBoxLayout()
        title_col.setSpacing(1)
        self.page_title_lbl = QLabel("Overview")
        self.page_title_lbl.setStyleSheet(
            f"font-size: 13pt; font-weight: 700; color: {THEME_COLORS['text_main']}; background: transparent;"
        )
        self.page_desc_lbl = QLabel("Clinical Intelligence Dashboard and cohort-level metrics")
        self.page_desc_lbl.setStyleSheet(
            f"font-size: 8.5pt; color: {THEME_COLORS['text_secondary']}; background: transparent;"
        )
        title_col.addWidget(self.page_title_lbl)
        title_col.addWidget(self.page_desc_lbl)
        h_layout.addLayout(title_col)
        h_layout.addStretch()

        self.header_dataset_pill = QLabel("Checking Dataset...")
        self.header_dataset_pill.setStyleSheet(
            f"background-color: {THEME_COLORS['light_blue']}; color: {THEME_COLORS['primary']}; "
            "border: 1px solid #DBEAFE; border-radius: 14px; padding: 5px 12px; font-size: 8.5pt; font-weight: 600;"
        )
        h_layout.addWidget(self.header_dataset_pill)

        proto_lbl = QLabel("Research Prototype")
        proto_lbl.setToolTip(RESEARCH_DISCLAIMER)
        proto_lbl.setStyleSheet(
            f"color: {THEME_COLORS['warning']}; font-size: 8.5pt; font-weight: 600; "
            "background-color: #FFFBEB; border: 1px solid #FDE68A; border-radius: 14px; padding: 5px 12px;"
        )
        h_layout.addWidget(proto_lbl)

        self.info_btn = QPushButton()
        self.info_btn.setToolTip("Workspace Paths & Research Info")
        self.info_btn.setIcon(get_icon("settings", color=THEME_COLORS["text_secondary"], size=17))
        self.info_btn.setIconSize(QSize(17, 17))
        self.info_btn.setFixedSize(36, 36)
        self.info_btn.clicked.connect(self._show_workspace_info)
        h_layout.addWidget(self.info_btn)

        right_layout.addWidget(header)

        self.stack = QStackedWidget()
        right_layout.addWidget(self.stack, 1)
        outer.addWidget(right_wrap, 1)

        # Status Bar
        self.status_bar = QStatusBar(self)
        self.status_bar.showMessage("ESTra ready.")
        self.setStatusBar(self.status_bar)

        # Instantiate all 7 pages once
        self.pages: Dict[str, QWidget] = {
            "overview": DashboardPage(self),
            "explorer": DatasetViewerWidget(self),
            "clinical": ClinicalAnalysisPage(self),
            "preprocessing": PreprocessingPage(self),
            "training": ModelTrainingPage(self),
            "evaluation": ModelEvaluationPage(self),
            "prediction": PatientPredictionPage(self),
        }

        for page in self.pages.values():
            self.stack.addWidget(page)
            if hasattr(page, "status_message"):
                page.status_message.connect(self.status_bar.showMessage)

        self.pages["overview"].dataset_status_updated.connect(self._on_dataset_status)
        self.sidebar.page_selected.connect(self._switch_page)
        self._switch_page("overview")

    def _on_dataset_status(self, available: bool, sidebar_text: str) -> None:
        self.sidebar.set_dataset_status(available, sidebar_text)
        if available:
            self.header_dataset_pill.setText("Dataset Connected")
            self.header_dataset_pill.setStyleSheet(
                f"background-color: #F0FDF4; color: {THEME_COLORS['success']}; "
                "border: 1px solid #BBF7D0; border-radius: 14px; padding: 5px 12px; font-size: 8.5pt; font-weight: 600;"
            )
        else:
            self.header_dataset_pill.setText("Dataset Unavailable")
            self.header_dataset_pill.setStyleSheet(
                f"background-color: #FEF2F2; color: {THEME_COLORS['danger']}; "
                "border: 1px solid #FECACA; border-radius: 14px; padding: 5px 12px; font-size: 8.5pt; font-weight: 600;"
            )

    def _switch_page(self, key: str) -> None:
        widget = self.pages.get(key)
        if widget is None:
            return
        self.stack.setCurrentWidget(widget)
        title, desc = self.PAGE_META.get(key, ("ESTra", ""))
        self.page_title_lbl.setText(title)
        self.page_desc_lbl.setText(desc)

    def _show_workspace_info(self) -> None:
        st = get_dataset_status()
        prep_ok = "Available" if PREPROCESSING_PIPELINE_PATH.is_file() else "Not generated yet"
        model_ok = "Available" if XGBOOST_MODEL_PATH.is_file() else "Not trained yet"
        QMessageBox.information(
            self,
            "ESTra Workspace & Dataset Status",
            f"Training Set A CSVs: {st['set_a_csv_count']:,}\n"
            f"Training Set B CSVs: {st['set_b_csv_count']:,}\n"
            f"Preprocessing Pipeline: {prep_ok}\n"
            f"Saved XGBoost Model: {model_ok}\n\n"
            f"{RESEARCH_DISCLAIMER}",
        )
