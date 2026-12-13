"""Model Evaluation page operating strictly on the untouched test set (Light Theme)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd
from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import (
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from backend.evaluation import evaluate_on_test_set
from backend.export_manager import (
    export_dataframe_csv,
    export_evaluation_excel,
    export_evaluation_report_md,
)
from backend.utils import WorkerThread
from backend.xgboost_model import load_saved_xgboost_model
from config import METRICS_DIR, REPORTS_DIR, THEME_COLORS
from ui.components.chart_widget import ChartWidget
from ui.components.metric_card import MetricCard
from ui.styles import apply_card_shadow


class ModelEvaluationPage(QWidget):
    """Evaluate trained XGBoost model on the untouched test split with exportable charts/reports."""

    status_message = pyqtSignal(str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._eval_result: Optional[Dict[str, Any]] = None
        self._worker: Optional[WorkerThread] = None
        self._build_ui()

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        outer.addWidget(scroll)

        content = QWidget()
        scroll.setWidget(content)
        root = QVBoxLayout(content)
        root.setContentsMargins(24, 18, 24, 24)
        root.setSpacing(14)

        # Header
        title = QLabel("Model Evaluation")
        title.setStyleSheet(f"font-size: 19pt; font-weight: 700; color: {THEME_COLORS['text_main']};")
        sub = QLabel(
            "Evaluates final performance strictly on the untouched patient-level test split. "
            "Feature importance reflects model-specific predictive gain, not clinical causation."
        )
        sub.setWordWrap(True)
        sub.setStyleSheet(f"color: {THEME_COLORS['text_secondary']}; font-size: 9.5pt;")
        root.addWidget(title)
        root.addWidget(sub)

        # Controls Bar
        ctrl = QFrame()
        ctrl.setObjectName("Card")
        apply_card_shadow(ctrl)
        ctrl_layout = QHBoxLayout(ctrl)
        ctrl_layout.setContentsMargins(14, 10, 14, 10)
        ctrl_layout.setSpacing(10)

        ctrl_layout.addWidget(QLabel("Classification Threshold:"))
        self.thresh_spin = QDoubleSpinBox()
        self.thresh_spin.setRange(0.05, 0.95)
        self.thresh_spin.setSingleStep(0.05)
        self.thresh_spin.setValue(0.50)
        ctrl_layout.addWidget(self.thresh_spin)

        self.eval_btn = QPushButton("Evaluate on Test Set")
        self.eval_btn.setObjectName("PrimaryBtn")
        self.eval_btn.clicked.connect(self.run_evaluation)
        ctrl_layout.addWidget(self.eval_btn)

        ctrl_layout.addStretch()

        self.exp_csv_btn = QPushButton("Export Metrics CSV")
        self.exp_csv_btn.clicked.connect(self._on_export_csv)
        self.exp_xlsx_btn = QPushButton("Export Metrics Excel")
        self.exp_xlsx_btn.clicked.connect(self._on_export_excel)
        self.exp_cm_btn = QPushButton("Export Confusion Matrix PNG")
        self.exp_cm_btn.clicked.connect(self._on_export_cm_png)
        self.exp_rep_btn = QPushButton("Export Evaluation Report")
        self.exp_rep_btn.clicked.connect(self._on_export_report)

        for b in (self.exp_csv_btn, self.exp_xlsx_btn, self.exp_cm_btn, self.exp_rep_btn):
            ctrl_layout.addWidget(b)
        root.addWidget(ctrl)

        # Metric Cards (7 required metrics + Test Set Size card = clean 4x2 grid)
        cards_grid = QGridLayout()
        cards_grid.setSpacing(12)
        self.c_acc = MetricCard("Accuracy", "--", "Imbalanced caveat", THEME_COLORS["primary"], "check", THEME_COLORS["light_blue"])
        self.c_prec = MetricCard("Precision", "--", "Positive predictive value", THEME_COLORS["primary"], "evaluation", THEME_COLORS["light_blue"])
        self.c_rec = MetricCard("Recall", "--", "Sensitivity / detection rate", THEME_COLORS["warning"], "pulse", "#FFFBEB")
        self.c_spec = MetricCard("Specificity", "--", "True negative rate", THEME_COLORS["success"], "check", "#F0FDF4")
        self.c_f1 = MetricCard("F1-Score", "--", "Harmonic mean P & R", THEME_COLORS["secondary"], "evaluation", THEME_COLORS["light_blue"])
        self.c_auroc = MetricCard("AUROC", "--", "Area under ROC curve", THEME_COLORS["primary"], "pulse", THEME_COLORS["light_blue"])
        self.c_auprc = MetricCard("AUPRC", "--", "Imbalanced PR summary", THEME_COLORS["danger"], "alert", "#FEF2F2")
        self.c_test = MetricCard("Test Split Size", "--", "Untouched test cohort", THEME_COLORS["secondary"], "database", THEME_COLORS["light_blue"])

        all_cards = [
            self.c_acc, self.c_prec, self.c_rec, self.c_spec,
            self.c_f1, self.c_auroc, self.c_auprc, self.c_test,
        ]
        for idx, card in enumerate(all_cards):
            cards_grid.addWidget(card, idx // 4, idx % 4)
        root.addLayout(cards_grid)

        # Charts Grid (white containers)
        charts_grid = QGridLayout()
        charts_grid.setSpacing(14)
        self.chart_cm = ChartWidget((5.4, 3.8))
        self.chart_roc = ChartWidget((5.4, 3.8))
        self.chart_pr = ChartWidget((5.4, 3.8))
        self.chart_fi = ChartWidget((5.4, 3.8))
        self.chart_metrics_bar = ChartWidget((10.8, 3.1))

        charts_grid.addWidget(self.chart_cm, 0, 0)
        charts_grid.addWidget(self.chart_roc, 0, 1)
        charts_grid.addWidget(self.chart_pr, 1, 0)
        charts_grid.addWidget(self.chart_fi, 1, 1)
        charts_grid.addWidget(self.chart_metrics_bar, 2, 0, 1, 2)
        root.addLayout(charts_grid)

    def run_evaluation(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        self.eval_btn.setEnabled(False)
        self.status_message.emit("Evaluating saved XGBoost model on untouched test set...")

        thresh = self.thresh_spin.value()
        self._worker = WorkerThread(evaluate_on_test_set, threshold=thresh)
        self._worker.finished_result.connect(self._on_evaluated)
        self._worker.failed.connect(self._on_failed)
        self._worker.start()

    def _on_evaluated(self, res: Dict[str, Any]) -> None:
        self.eval_btn.setEnabled(True)
        self._eval_result = res
        m = res["metrics"]

        self.c_acc.set_value(f"{m['accuracy']:.4f}", f"Threshold = {m['threshold']:.2f}")
        self.c_prec.set_value(f"{m['precision']:.4f}", f"TP={m['confusion_matrix']['tp']:,} / FP={m['confusion_matrix']['fp']:,}")
        self.c_rec.set_value(f"{m['recall_sensitivity']:.4f}", f"FN={m['confusion_matrix']['fn']:,}")
        self.c_spec.set_value(f"{m['specificity']:.4f}", f"TN={m['confusion_matrix']['tn']:,}")
        self.c_f1.set_value(f"{m['f1_score']:.4f}", "Balanced P/R score")
        self.c_auroc.set_value(f"{m['auroc']:.4f}", "Area under ROC")
        self.c_auprc.set_value(f"{m['auprc']:.4f}", f"Baseline={m['test_positive_obs']/m['test_observations']:.4f}")
        self.c_test.set_value(f"{m['test_patients']:,} pts", f"{m['test_observations']:,} obs ({m['test_positive_obs']:,} pos)")

        self._render_charts(res)
        self.status_message.emit(f"Test evaluation complete — AUROC={m['auroc']:.4f}, AUPRC={m['auprc']:.4f}.")

    def _on_failed(self, err: str) -> None:
        self.eval_btn.setEnabled(True)
        first = err.strip().splitlines()[0]
        QMessageBox.warning(self, "Evaluation Error", first)

    def _render_charts(self, res: Dict[str, Any]) -> None:
        m = res["metrics"]
        cm = res["cm_matrix"]

        # 1. Confusion Matrix
        ax_cm = self.chart_cm.clear_and_get_axes()
        ax_cm.grid(False)
        ax_cm.imshow(cm, cmap="Blues", aspect="auto")
        ax_cm.set_xticks([0, 1])
        ax_cm.set_yticks([0, 1])
        ax_cm.set_xticklabels(["Predicted 0", "Predicted 1"])
        ax_cm.set_yticklabels(["Actual 0", "Actual 1"])
        thresh_c = cm.max() / 2.0 if cm.max() > 0 else 0.5
        for i in range(2):
            for j in range(2):
                txt_col = "#FFFFFF" if cm[i, j] > thresh_c else THEME_COLORS["text_main"]
                ax_cm.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", color=txt_col, fontsize=11, fontweight="bold")
        ax_cm.set_title(f"Confusion Matrix (Threshold = {m['threshold']:.2f})")
        self.chart_cm.draw()

        # 2. ROC Curve
        ax_roc = self.chart_roc.clear_and_get_axes()
        roc = res["roc_curve"]
        ax_roc.plot(roc["fpr"], roc["tpr"], color=THEME_COLORS["primary"], linewidth=2.2, label=f"XGBoost (AUROC = {roc['auroc']:.4f})")
        ax_roc.plot([0, 1], [0, 1], linestyle="--", color=THEME_COLORS["text_muted"], linewidth=1.2, label="Random Baseline")
        ax_roc.set_title("ROC Curve (Untouched Test Set)")
        ax_roc.set_xlabel("False Positive Rate")
        ax_roc.set_ylabel("True Positive Rate (Sensitivity)")
        ChartWidget.style_legend(ax_roc, loc="lower right")
        self.chart_roc.draw()

        # 3. Precision-Recall Curve
        ax_pr = self.chart_pr.clear_and_get_axes()
        pr = res["pr_curve"]
        ax_pr.plot(pr["recall"], pr["precision"], color=THEME_COLORS["primary"], linewidth=2.2, label=f"XGBoost (AUPRC = {pr['auprc']:.4f})")
        pos_rate = m["test_positive_obs"] / max(1, m["test_observations"])
        ax_pr.axhline(pos_rate, linestyle="--", color=THEME_COLORS["warning"], linewidth=1.2, label=f"Prevalence = {pos_rate:.4f}")
        ax_pr.set_title("Precision-Recall Curve (Untouched Test Set)")
        ax_pr.set_xlabel("Recall (Sensitivity)")
        ax_pr.set_ylabel("Precision")
        ChartWidget.style_legend(ax_pr, loc="upper right")
        self.chart_pr.draw()

        # 4. Feature Importance
        ax_fi = self.chart_fi.clear_and_get_axes()
        fi_top = res["feature_importance_df"].head(15).iloc[::-1]
        ax_fi.barh(fi_top["feature"], fi_top["importance_gain"], color=THEME_COLORS["primary"])
        ax_fi.set_title("Top 15 Model-Specific Feature Importances (Gain)")
        ax_fi.set_xlabel("XGBoost Gain (Not Clinical Causation)")
        self.chart_fi.draw()

        # 5. Evaluation Metric Comparison
        ax_bar = self.chart_metrics_bar.clear_and_get_axes()
        names = ["Accuracy", "Precision", "Recall", "Specificity", "F1-Score", "AUROC", "AUPRC"]
        vals = [
            m["accuracy"], m["precision"], m["recall_sensitivity"],
            m["specificity"], m["f1_score"], m["auroc"], m["auprc"],
        ]
        bar_cols = [
            THEME_COLORS["primary"], THEME_COLORS["secondary"], THEME_COLORS["warning"],
            THEME_COLORS["success"], "#6366F1", THEME_COLORS["primary"], THEME_COLORS["danger"],
        ]
        bars = ax_bar.bar(names, vals, color=bar_cols, width=0.48)
        for b, v in zip(bars, vals):
            ax_bar.text(
                b.get_x() + b.get_width() / 2,
                v + 0.02,
                f"{v:.3f}",
                ha="center",
                va="bottom",
                color=THEME_COLORS["text_main"],
                fontsize=8.5,
                fontweight="bold",
            )
        ax_bar.set_ylim(0, 1.15)
        ax_bar.set_title("Evaluation Metric Comparison (Untouched Test Set)")
        ax_bar.set_ylabel("Score")
        self.chart_metrics_bar.draw()

    def _require_eval(self) -> bool:
        if self._eval_result is None:
            QMessageBox.information(self, "No Evaluation Yet", "Click 'Evaluate on Test Set' first.")
            return False
        return True

    def _on_export_csv(self) -> None:
        if not self._require_eval():
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Export Evaluation Metrics CSV", str(METRICS_DIR / "test_evaluation_metrics.csv"), "CSV Files (*.csv)"
        )
        if path:
            m = self._eval_result["metrics"]
            cm = m["confusion_matrix"]
            rows = [{"Metric": k, "Value": v} for k, v in m.items() if k != "confusion_matrix"] + [
                {"Metric": "TN", "Value": cm["tn"]},
                {"Metric": "FP", "Value": cm["fp"]},
                {"Metric": "FN", "Value": cm["fn"]},
                {"Metric": "TP", "Value": cm["tp"]},
            ]
            export_dataframe_csv(pd.DataFrame(rows), Path(path))
            QMessageBox.information(self, "Export Complete", f"Saved metrics CSV to:\n{path}")

    def _on_export_excel(self) -> None:
        if not self._require_eval():
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Export Evaluation Metrics Excel", str(METRICS_DIR / "test_evaluation_metrics.xlsx"), "Excel Files (*.xlsx)"
        )
        if path:
            export_evaluation_excel(self._eval_result, Path(path))
            QMessageBox.information(self, "Export Complete", f"Saved evaluation Excel to:\n{path}")

    def _on_export_cm_png(self) -> None:
        if not self._require_eval():
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Export Confusion Matrix PNG", str(REPORTS_DIR / "confusion_matrix.png"), "PNG Images (*.png)"
        )
        if path:
            self.chart_cm.save_to_file(Path(path))
            QMessageBox.information(self, "Export Complete", f"Saved confusion matrix image to:\n{path}")

    def _on_export_report(self) -> None:
        if not self._require_eval():
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Export Evaluation Report", str(REPORTS_DIR / "ESTra_Model_Evaluation_Report.md"), "Markdown Files (*.md)"
        )
        if path:
            try:
                _, model_meta = load_saved_xgboost_model()
            except Exception:  # noqa: BLE001
                model_meta = {}
            export_evaluation_report_md(self._eval_result, model_meta, Path(path))
            QMessageBox.information(self, "Export Complete", f"Saved evaluation report to:\n{path}")
