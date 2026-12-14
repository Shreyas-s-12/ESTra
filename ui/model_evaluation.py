"""PERFORMANCE INTELLIGENCE — Untouched patient-level test-set evaluation page."""

from __future__ import annotations

from datetime import datetime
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

from backend.dataset_manager import get_system_status_checks
from backend.evaluation import evaluate_on_test_set, load_saved_evaluation_metrics
from backend.export_manager import (
    export_dataframe_csv,
    export_evaluation_excel,
    export_evaluation_report_md,
)
from backend.preprocessing import load_preprocessing_pipeline
from backend.utils import WorkerThread
from backend.xgboost_model import get_centralized_model_status, load_saved_xgboost_model
from config import DEFAULT_SPLIT_RATIOS, METRICS_DIR, REPORTS_DIR, THEME_COLORS
from ui.components.chart_widget import ChartWidget
from ui.components.metric_card import MetricCard
from ui.theme.components import SectionHeader, StatusPill
from ui.theme.light_theme import apply_panel_shadow


class ModelEvaluationPage(QWidget):
    """Analytical performance reporting page operating strictly on the untouched test split."""

    status_message = pyqtSignal(str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._eval_result: Optional[Dict[str, Any]] = None
        self._worker: Optional[WorkerThread] = None
        self._build_ui()
        self.refresh_status()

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
        root.setContentsMargins(20, 16, 20, 20)
        root.setSpacing(12)

        hdr = SectionHeader(
            title="PERFORMANCE INTELLIGENCE",
            subtitle="Final test-set evaluation strictly separated from validation tuning. Feature importance reflects model gain, not clinical causation.",
            uppercase_kicker="MODEL EVALUATION (UNTOUCHED TEST SPLIT)",
        )
        root.addWidget(hdr)

        # Controls Bar
        ctrl = QFrame()
        ctrl.setObjectName("Card")
        apply_panel_shadow(ctrl)
        ctrl_layout = QHBoxLayout(ctrl)
        ctrl_layout.setContentsMargins(14, 9, 14, 9)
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

        self.exp_csv_btn = QPushButton("Export CSV")
        self.exp_csv_btn.clicked.connect(self._on_export_csv)
        self.exp_xlsx_btn = QPushButton("Export Excel")
        self.exp_xlsx_btn.clicked.connect(self._on_export_excel)
        self.exp_cm_btn = QPushButton("Confusion Matrix PNG")
        self.exp_cm_btn.clicked.connect(self._on_export_cm_png)
        self.exp_rep_btn = QPushButton("Evaluation Report")
        self.exp_rep_btn.clicked.connect(self._on_export_report)

        for b in (self.exp_csv_btn, self.exp_xlsx_btn, self.exp_cm_btn, self.exp_rep_btn):
            ctrl_layout.addWidget(b)
        root.addWidget(ctrl)

        # Evaluation Metadata Strip (Dataset, Observations, Eval Date, Model Version, Patient Split)
        meta_strip = QFrame()
        meta_strip.setObjectName("SubtlePanel")
        ms_lay = QHBoxLayout(meta_strip)
        ms_lay.setContentsMargins(14, 8, 14, 8)
        ms_lay.setSpacing(10)
        self.pill_split = StatusPill("Dataset: Untouched Test Split (30%)", "info")
        self.pill_obs = StatusPill("Observations: --", "neutral")
        self.pill_date = StatusPill("Evaluated: Pending", "neutral")
        self.pill_ver = StatusPill("Model Version: --", "neutral")
        def_txt = (
            f"{int(round(DEFAULT_SPLIT_RATIOS['train'] * 100))}/"
            f"{int(round(DEFAULT_SPLIT_RATIOS['test'] * 100))}"
        )
        self.pill_ratio = StatusPill(f"Patient Split: {def_txt}", "cyan")
        for p in (self.pill_split, self.pill_obs, self.pill_date, self.pill_ver, self.pill_ratio):
            ms_lay.addWidget(p)
        ms_lay.addStretch()
        root.addWidget(meta_strip)

        # 7 Metric Panels + Test Cohort Panel (4x2 grid)
        cards_grid = QGridLayout()
        cards_grid.setSpacing(12)
        self.c_acc = MetricCard("Accuracy", "--", "Imbalanced caveat", THEME_COLORS["primary"], "check", THEME_COLORS["light_blue"])
        self.c_prec = MetricCard("Precision", "--", "Positive predictive value", THEME_COLORS["primary"], "evaluation", THEME_COLORS["light_blue"])
        self.c_rec = MetricCard("Recall", "--", "Sensitivity / detection rate", THEME_COLORS["warning"], "pulse", "#FFFBEB")
        self.c_spec = MetricCard("Specificity", "--", "True negative rate", THEME_COLORS["success"], "check", "#F0FDF4")
        self.c_f1 = MetricCard("F1-Score", "--", "Harmonic mean P & R", THEME_COLORS["cyan"], "evaluation", THEME_COLORS["light_cyan"])
        self.c_auroc = MetricCard("AUROC", "--", "Area under ROC curve", THEME_COLORS["primary"], "pulse", THEME_COLORS["light_blue"])
        self.c_auprc = MetricCard("AUPRC", "--", "Imbalanced PR summary", THEME_COLORS["danger"], "alert", "#FEF2F2")
        self.c_test = MetricCard("Test Split Size", "--", "Patient-level holdout", THEME_COLORS["secondary"], "database", THEME_COLORS["light_blue"])

        all_cards = [
            self.c_acc, self.c_prec, self.c_rec, self.c_spec,
            self.c_f1, self.c_auroc, self.c_auprc, self.c_test,
        ]
        for idx, card in enumerate(all_cards):
            cards_grid.addWidget(card, idx // 4, idx % 4)
        root.addLayout(cards_grid)

        # Structured Visualization Area (2x2 + Bottom Comparison)
        charts_grid = QGridLayout()
        charts_grid.setSpacing(12)
        self.chart_cm = ChartWidget((5.4, 3.6))
        self.chart_roc = ChartWidget((5.4, 3.6))
        self.chart_pr = ChartWidget((5.4, 3.6))
        self.chart_fi = ChartWidget((5.4, 3.6))
        self.chart_metrics_bar = ChartWidget((10.8, 2.9))

        charts_grid.addWidget(self.chart_cm, 0, 0)
        charts_grid.addWidget(self.chart_roc, 0, 1)
        charts_grid.addWidget(self.chart_pr, 1, 0)
        charts_grid.addWidget(self.chart_fi, 1, 1)
        charts_grid.addWidget(self.chart_metrics_bar, 2, 0, 1, 2)
        root.addLayout(charts_grid)

    def refresh_status(self) -> None:
        """Load actual saved evaluation metrics/status when model + artifacts pass centralized verification."""
        ms = get_centralized_model_status()
        checks = get_system_status_checks()
        self.pill_ver.set_state(ms["header_text"], ms["badge_kind"])
        self.pill_ver.setToolTip(ms["detail"])
        if not ms["verified"]:
            self.pill_date.set_state(ms["status"], ms["badge_kind"])
            self.eval_btn.setEnabled(False)
            return

        self.eval_btn.setEnabled(True)
        if checks["evaluation_completed"]:
            saved_m = load_saved_evaluation_metrics()
            if saved_m:
                self._apply_metric_cards(saved_m)
                self.pill_obs.set_state(
                    f"Test Obs: {saved_m['test_observations']:,} ({saved_m['test_patients']:,} pts)", "neutral"
                )
                self.pill_date.set_state(f"Evaluation Completed ({saved_m.get('evaluated_at', '--')})", "success")
                return
        self.pill_date.set_state("Ready to Evaluate", "info")

    def run_evaluation(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        ms = get_centralized_model_status()
        if not ms["verified"]:
            QMessageBox.warning(
                self,
                ms["status"],
                f"Cannot run test-set evaluation ({ms['status']}):\n\n{ms['detail']}",
            )
            return
        self.eval_btn.setEnabled(False)
        self.status_message.emit("Evaluating saved XGBoost model on untouched 30% test set...")

        thresh = self.thresh_spin.value()
        self._worker = WorkerThread(evaluate_on_test_set, threshold=thresh)
        self._worker.finished_result.connect(self._on_evaluated)
        self._worker.failed.connect(self._on_failed)
        self._worker.start()

    def _apply_metric_cards(self, m: Dict[str, Any]) -> None:
        cm = m["confusion_matrix"]
        self.c_acc.set_value(f"{m['accuracy']:.4f}", f"Threshold = {m['threshold']:.2f}")
        self.c_prec.set_value(f"{m['precision']:.4f}", f"TP={cm['tp']:,} / FP={cm['fp']:,}")
        self.c_rec.set_value(f"{m['recall_sensitivity']:.4f}", f"FN={cm['fn']:,}")
        self.c_spec.set_value(f"{m['specificity']:.4f}", f"TN={cm['tn']:,}")
        self.c_f1.set_value(f"{m['f1_score']:.4f}", "Balanced P/R score")
        auroc_v = m.get("auroc")
        auprc_v = m.get("auprc")
        self.c_auroc.set_value(f"{auroc_v:.4f}" if auroc_v is not None else "N/A", "Area under ROC")
        self.c_auprc.set_value(
            f"{auprc_v:.4f}" if auprc_v is not None else "N/A",
            f"Baseline={m['test_positive_obs'] / max(1, m['test_observations']):.4f}",
        )
        self.c_test.set_value(f"{m['test_patients']:,} pts", f"{m['test_observations']:,} obs ({m['test_positive_obs']:,} pos)")

    def _on_evaluated(self, res: Dict[str, Any]) -> None:
        self.eval_btn.setEnabled(True)
        self._eval_result = res
        m = res["metrics"]
        self._apply_metric_cards(m)

        # Update evaluation metadata strip
        model_ver = str(m.get("model_version", "1.0.0"))
        split_txt = (
            f"{int(round(DEFAULT_SPLIT_RATIOS['train'] * 100))}% / "
            f"{int(round(DEFAULT_SPLIT_RATIOS['test'] * 100))}%"
        )
        try:
            _, model_meta = load_saved_xgboost_model()
            model_ver = str(model_meta.get("model_version", model_ver))
            _, prep_meta = load_preprocessing_pipeline()
            sr = prep_meta.get("split_ratios", {})
            if sr and "test" in sr:
                split_txt = (
                    f"{int(round(sr['train'] * 100))}% / "
                    f"{int(round(sr['test'] * 100))}%"
                )
        except Exception:  # noqa: BLE001
            pass

        self.pill_obs.set_state(f"Test Obs: {m['test_observations']:,} ({m['test_patients']:,} pts)", "neutral")
        self.pill_date.set_state(f"Evaluation Completed ({m.get('evaluated_at', datetime.now().strftime('%Y-%m-%d %H:%M'))})", "success")
        self.pill_ver.set_state(f"Model v{model_ver}", "info")
        self.pill_ratio.set_state(f"Patient Split: {split_txt}", "cyan")

        self._render_charts(res)
        self.status_message.emit(f"Test evaluation completed — AUROC={m['auroc']}, AUPRC={m['auprc']}.")

    def _on_failed(self, err: str) -> None:
        self.eval_btn.setEnabled(True)
        first = err.strip().splitlines()[0]
        self.pill_date.set_state("Evaluation Failed", "danger")
        QMessageBox.warning(self, "Model Evaluation Error", f"{first}\n\nDetails written to logs/estra_errors.log.")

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
        if len(roc["fpr"]) > 0 and roc["auroc"] is not None:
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
        if len(pr["recall"]) > 0 and pr["auprc"] is not None:
            ax_pr.plot(pr["recall"], pr["precision"], color=THEME_COLORS["cyan"], linewidth=2.2, label=f"XGBoost (AUPRC = {pr['auprc']:.4f})")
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

        # 5. Metric Comparison Bar
        ax_bar = self.chart_metrics_bar.clear_and_get_axes()
        names = ["Accuracy", "Precision", "Recall", "Specificity", "F1-Score", "AUROC", "AUPRC"]
        vals = [
            float(m["accuracy"] or 0.0), float(m["precision"] or 0.0), float(m["recall_sensitivity"] or 0.0),
            float(m["specificity"] or 0.0), float(m["f1_score"] or 0.0), float(m["auroc"] or 0.0), float(m["auprc"] or 0.0),
        ]
        bar_cols = [
            THEME_COLORS["primary"], THEME_COLORS["secondary"], THEME_COLORS["warning"],
            THEME_COLORS["success"], THEME_COLORS["cyan"], THEME_COLORS["primary"], THEME_COLORS["danger"],
        ]
        bars = ax_bar.bar(names, vals, color=bar_cols, width=0.45)
        for b, v in zip(bars, vals):
            ax_bar.text(
                b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.3f}",
                ha="center", va="bottom", color=THEME_COLORS["text_main"], fontsize=8.5, fontweight="bold",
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
