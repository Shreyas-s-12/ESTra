"""Main desktop window orchestrating sidebar navigation and all 7 ESTra pages."""

from __future__ import annotations

from typing import Dict

from PyQt6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QStackedWidget,
    QStatusBar,
    QVBoxLayout,
    QWidget,
)

from config import APP_TITLE, RESEARCH_DISCLAIMER, THEME_COLORS
from ui.clinical_analysis import ClinicalAnalysisPage
from ui.dashboard import DashboardPage
from ui.dataset_viewer import DatasetViewerWidget
from ui.model_evaluation import ModelEvaluationPage
from ui.model_training import ModelTrainingPage
from ui.patient_prediction import PatientPredictionPage
from ui.preprocessing_view import PreprocessingPage
from ui.sidebar import SidebarWidget


class MainWindow(QMainWindow):
    """Primary ESTra PyQt6 desktop application window."""

    PAGE_TITLES: Dict[str, str] = {
        "overview": "Overview Dashboard",
        "explorer": "Dataset Explorer",
        "clinical": "Clinical Variable Analysis",
        "preprocessing": "Data Preprocessing & Splitting",
        "training": "XGBoost Model Training",
        "evaluation": "Model Evaluation (Test Set)",
        "prediction": "Patient-Level Prediction",
    }

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle(APP_TITLE)
        self.resize(1420, 880)
        self.setMinimumSize(1120, 700)

        central = QWidget(self)
        self.setCentralWidget(central)
        outer = QHBoxLayout(central)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # Left Persistent Sidebar
        self.sidebar = SidebarWidget(self)
        outer.addWidget(self.sidebar)

        # Right Area: Header Bar + Stacked Pages
        right_wrap = QWidget(self)
        right_layout = QVBoxLayout(right_wrap)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(0)

        header = QFrame()
        header.setObjectName("HeaderBar")
        header.setFixedHeight(50)
        h_layout = QHBoxLayout(header)
        h_layout.setContentsMargins(18, 6, 18, 6)

        self.page_title_lbl = QLabel("Overview Dashboard")
        self.page_title_lbl.setStyleSheet(
            f"font-size: 12pt; font-weight: 700; color: {THEME_COLORS['text_main']}; background: transparent;"
        )
        h_layout.addWidget(self.page_title_lbl)
        h_layout.addStretch()

        proto_lbl = QLabel("Academic Research Prototype — Not for Clinical Diagnosis")
        proto_lbl.setToolTip(RESEARCH_DISCLAIMER)
        proto_lbl.setStyleSheet(
            f"color: {THEME_COLORS['warning']}; font-size: 8.5pt; font-weight: 600; "
            "background-color: #1E293B; border-radius: 10px; padding: 4px 10px;"
        )
        h_layout.addWidget(proto_lbl)
        right_layout.addWidget(header)

        self.stack = QStackedWidget()
        right_layout.addWidget(self.stack, 1)
        outer.addWidget(right_wrap, 1)

        # Status Bar
        self.status_bar = QStatusBar(self)
        self.status_bar.showMessage("ESTra initialized.")
        self.setStatusBar(self.status_bar)

        # Instantiate all 7 pages once (cached cleanly, no redundant reloading on switch)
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

        self.pages["overview"].dataset_status_updated.connect(self.sidebar.set_dataset_status)
        self.sidebar.page_selected.connect(self._switch_page)
        self._switch_page("overview")

    def _switch_page(self, key: str) -> None:
        widget = self.pages.get(key)
        if widget is None:
            return
        self.stack.setCurrentWidget(widget)
        self.page_title_lbl.setText(self.PAGE_TITLES.get(key, "ESTra"))
