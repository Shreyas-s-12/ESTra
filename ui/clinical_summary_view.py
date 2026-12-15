"""Clinical Summary Report view and PDF/CSV export controls for ESTra."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import (
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from config import RESULTS_DIR, ensure_app_directories
from backend.clinical_summary import generate_clinical_summary
from backend.export_manager import export_dataframe_csv
from backend.plain_language_explainer import generate_plain_summary_report
from backend.report_generator import export_patient_analysis_pdf
from backend.xgboost_model import get_centralized_model_status
from ui.styles import apply_card_shadow
from ui.theme.components import TelemetryBanner


class ClinicalSummaryViewWidget(QWidget):
    """Tab 7: Grounded 13-Section Clinical Summary Report with PDF & CSV Export."""

    status_message = pyqtSignal(str)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._pred_res: Optional[Dict[str, Any]] = None
        self._var_trends: Dict[str, Any] = {}
        self._curve_info: Optional[Dict[str, Any]] = None
        self._window_12h: Optional[Dict[str, Any]] = None
        self._patient_shap: Optional[Dict[str, Any]] = None
        self._population_shap: Optional[Dict[str, Any]] = None
        self._organ_summary: Optional[Dict[str, Any]] = None
        self._comparison_res: Optional[Dict[str, Any]] = None
        self._summary_res: Optional[Dict[str, Any]] = None
        self._plain_summary_res: Optional[Dict[str, Any]] = None
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(12)

        self.disclaimer = TelemetryBanner(
            "ESTra is an academic research prototype. All summary statements are derived strictly from observed patient values, "
            "processed XGBoost outputs, and SHAP attributions — not medical diagnoses or clinical treatment advice.",
            kind="warning",
        )
        root.addWidget(self.disclaimer)

        # Toolbar card
        bar = QFrame()
        bar.setObjectName("Card")
        apply_card_shadow(bar)
        bl = QHBoxLayout(bar)
        bl.setContentsMargins(14, 10, 14, 10)
        bl.setSpacing(10)

        self.title_lbl = QLabel("Plain-Language Patient Summary Report (13 Sections)")
        self.title_lbl.setObjectName("CardTitle")
        bl.addWidget(self.title_lbl)
        bl.addStretch(1)

        self.refresh_btn = QPushButton("Regenerate Summary")
        self.refresh_btn.setObjectName("SecondaryBtn")
        self.refresh_btn.clicked.connect(self.rebuild_summary)
        bl.addWidget(self.refresh_btn)

        self.csv_btn = QPushButton("Export Hourly CSV")
        self.csv_btn.setObjectName("SecondaryBtn")
        self.csv_btn.clicked.connect(self.export_csv)
        bl.addWidget(self.csv_btn)

        self.pdf_btn = QPushButton("Export Patient Analysis PDF")
        self.pdf_btn.clicked.connect(self.export_pdf)
        bl.addWidget(self.pdf_btn)

        root.addWidget(bar)

        # Structured summary display card
        card = QFrame()
        card.setObjectName("Card")
        apply_card_shadow(card)
        cl = QVBoxLayout(card)
        cl.setContentsMargins(16, 14, 16, 14)
        cl.setSpacing(8)

        self.coverage_lbl = QLabel("Run patient prediction to generate an easy-to-read patient explanation report.")
        self.coverage_lbl.setStyleSheet("color: #475569; font-size: 11px; font-weight: 600;")
        cl.addWidget(self.coverage_lbl)

        self.report_text = QTextEdit()
        self.report_text.setReadOnly(True)
        self.report_text.setStyleSheet(
            "QTextEdit { background: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 8px; "
            "padding: 14px; font-family: 'Segoe UI', Arial; font-size: 13px; color: #0F172A; line-height: 1.5; }"
        )
        cl.addWidget(self.report_text, 1)

        adv_row = QHBoxLayout()
        self.adv_btn = QPushButton("▸ Advanced Details (Technical Clinical Summary A–M)")
        self.adv_btn.setCheckable(True)
        self.adv_btn.setChecked(False)
        self.adv_btn.setStyleSheet(
            "QPushButton { background: transparent; border: none; color: #475569; font-size: 11px; font-weight: 600; text-align: left; }"
            "QPushButton:hover { color: #2563EB; }"
        )
        self.adv_btn.toggled.connect(self._toggle_advanced)
        adv_row.addWidget(self.adv_btn)
        adv_row.addStretch(1)
        cl.addLayout(adv_row)

        self.adv_report_text = QTextEdit()
        self.adv_report_text.setReadOnly(True)
        self.adv_report_text.setMinimumHeight(200)
        self.adv_report_text.setMaximumHeight(280)
        self.adv_report_text.setStyleSheet(
            "QTextEdit { background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 6px; padding: 10px; font-size: 11px; color: #334155; }"
        )
        self.adv_report_text.setVisible(False)
        cl.addWidget(self.adv_report_text)
        root.addWidget(card, 1)

    def _toggle_advanced(self, checked: bool) -> None:
        self.adv_report_text.setVisible(checked)
        self.adv_btn.setText(
            "▾ Hide Advanced Details (Technical Clinical Summary A–M)"
            if checked
            else "▸ Advanced Details (Technical Clinical Summary A–M)"
        )

    def update_state(
        self,
        pred_res: Optional[Dict[str, Any]] = None,
        var_trends: Optional[Dict[str, Any]] = None,
        curve_info: Optional[Dict[str, Any]] = None,
        window_12h: Optional[Dict[str, Any]] = None,
        patient_shap: Optional[Dict[str, Any]] = None,
        population_shap: Optional[Dict[str, Any]] = None,
        organ_summary: Optional[Dict[str, Any]] = None,
        comparison: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        if pred_res is not None:
            self._pred_res = pred_res
        if var_trends is not None:
            self._var_trends = var_trends
        if curve_info is not None:
            self._curve_info = curve_info
        if window_12h is not None:
            self._window_12h = window_12h
        if patient_shap is not None:
            self._patient_shap = patient_shap
        if population_shap is not None:
            self._population_shap = population_shap
        if organ_summary is not None:
            self._organ_summary = organ_summary
        if comparison is not None:
            self._comparison_res = comparison
        return self.rebuild_summary()

    def rebuild_summary(self) -> Optional[Dict[str, Any]]:
        if self._pred_res is None:
            self.report_text.setPlainText("No patient prediction loaded yet.")
            self.adv_report_text.setPlainText("")
            return None
        self._summary_res = generate_clinical_summary(
            pred_res=self._pred_res,
            var_trends=self._var_trends or {},
            curve_info=self._curve_info,
            window_12h=self._window_12h,
            patient_shap=self._patient_shap,
            population_shap=self._population_shap,
            organ_summary=self._organ_summary,
            comparison=self._comparison_res,
        )
        self._plain_summary_res = generate_plain_summary_report(
            pred_res=self._pred_res,
            var_trends=self._var_trends or {},
            curve_info=self._curve_info,
            window_12h=self._window_12h,
            patient_shap=self._patient_shap,
            population_shap=self._population_shap,
            organ_summary=self._organ_summary,
            comparison=self._comparison_res,
        )
        self._summary_res["plain_sections"] = self._plain_summary_res["sections"]
        self._summary_res["plain_text"] = self._plain_summary_res["text"]

        self.report_text.setPlainText(str(self._plain_summary_res.get("text", "")))
        self.adv_report_text.setPlainText(str(self._summary_res.get("text", "")))

        pid = self._pred_res.get("patient_id", "Unknown")
        flags = [
            f"12h: {'Yes' if self._window_12h else 'No'}",
            f"SHAP: {'Yes' if self._patient_shap else 'Pending'}",
            f"Organ Systems: {'Yes' if self._organ_summary else 'No'}",
            f"P1 vs P2 Comparison: {'Yes' if self._comparison_res else 'No'}",
        ]
        self.coverage_lbl.setText(f"Plain-language report for {pid}  |  " + "  •  ".join(flags))
        return self._summary_res

    def export_csv(self) -> Optional[Path]:
        if self._pred_res is None:
            QMessageBox.information(self, "Nothing to Export", "Load a patient and run prediction first.")
            return None
        pid = self._pred_res.get("patient_id", "patient")
        df = self._pred_res["predictions_df"]
        default_path = RESULTS_DIR / "predictions" / f"{pid}_hourly_analysis.csv"
        path, _ = QFileDialog.getSaveFileName(self, "Export Hourly Analysis CSV", str(default_path), "CSV Files (*.csv)")
        if not path:
            return None
        out = export_dataframe_csv(df, Path(path))
        self.status_message.emit(f"Exported hourly analysis CSV to {out}")
        return out

    def export_pdf(self, target_path: Optional[Path] = None) -> Optional[Path]:
        if self._pred_res is None:
            QMessageBox.information(self, "Nothing to Export", "Load a patient and run prediction first.")
            return None
        if self._summary_res is None:
            self.rebuild_summary()

        ensure_app_directories()
        pid = self._pred_res.get("patient_id", "patient")
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        default_path = RESULTS_DIR / "reports" / f"ESTra_Patient_Analysis_{pid}_{stamp}.pdf"
        if target_path is None:
            chosen, _ = QFileDialog.getSaveFileName(
                self, "Export Patient Analysis PDF", str(default_path), "PDF Files (*.pdf)"
            )
            if not chosen:
                return None
            out_path = Path(chosen)
        else:
            out_path = Path(target_path)

        try:
            meta = get_centralized_model_status().get("metadata") or {}
            saved_path = export_patient_analysis_pdf(
                output_path=out_path,
                pred_res=self._pred_res,
                curve_info=self._curve_info or {},
                window_12h=self._window_12h,
                patient_shap=self._patient_shap,
                organ_summary=self._organ_summary,
                summary_res=self._summary_res or {},
                model_metadata=meta,
                comparison=self._comparison_res,
            )
            self.status_message.emit(f"Exported Patient Analysis PDF to {saved_path}")
            if target_path is None:
                QMessageBox.information(
                    self,
                    "PDF Report Exported",
                    f"Patient Analysis PDF generated successfully:\n{saved_path}",
                )
            return saved_path
        except Exception as exc:
            self.status_message.emit(f"PDF export failed: {exc}")
            if target_path is None:
                QMessageBox.critical(self, "PDF Export Failed", str(exc))
            return None
