"""Synchronized Hourly Prediction Explainability & Raw Clinical Observation Change Workspace."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSplitter,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from backend.export_manager import export_dataframe_csv
from backend.hourly_explainability import explain_hour_detail
from config import PREDICTIONS_DIR, THEME_COLORS
from ui.components.chart_widget import ChartWidget
from ui.components.data_table import DataTableView, PandasTableModel
from ui.styles import apply_card_shadow
from ui.theme.components import TelemetryBanner


class HourlyExplainabilityWidget(QWidget):
    """Linked Raw Clinical Observations (Table A) + Hourly Explainability (Table B) + Hour Detail Inspector."""

    hour_selected = pyqtSignal(int)
    status_message = pyqtSignal(str)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._bundle: Optional[Dict[str, Any]] = None
        self._last_detail: Optional[Dict[str, Any]] = None
        self._selected_hour: Optional[int] = None
        self._syncing_selection = False
        self._imputed_lookup: Dict[Tuple[int, str], bool] = {}
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(4, 6, 4, 6)
        root.setSpacing(10)

        # Toolbar: Hour Selector + Prev/Next + Filter + Raw/Preprocessed Toggle + Top 5/10 + CSV Export
        ctrl = QFrame()
        ctrl.setObjectName("Card")
        apply_card_shadow(ctrl)
        cl = QHBoxLayout(ctrl)
        cl.setContentsMargins(12, 8, 12, 8)
        cl.setSpacing(8)

        cl.addWidget(QLabel("Inspect ICU Hour:"))
        self.hour_combo = QComboBox()
        self.hour_combo.setMinimumWidth(175)
        self.hour_combo.currentIndexChanged.connect(self._on_hour_combo_changed)
        cl.addWidget(self.hour_combo)

        self.prev_btn = QPushButton("◀ Prev")
        self.prev_btn.setObjectName("SecondaryBtn")
        self.prev_btn.clicked.connect(lambda: self._step_hour(-1))
        cl.addWidget(self.prev_btn)

        self.next_btn = QPushButton("Next ▶")
        self.next_btn.setObjectName("SecondaryBtn")
        self.next_btn.clicked.connect(lambda: self._step_hour(1))
        cl.addWidget(self.next_btn)

        cl.addWidget(QLabel("Filter Hour/Label:"))
        self.search_edit = QLineEdit()
        self.search_edit.setPlaceholderText("e.g. 25 or pos")
        self.search_edit.setFixedWidth(110)
        self.search_edit.textChanged.connect(self._apply_table_filter)
        cl.addWidget(self.search_edit)

        cl.addWidget(QLabel("Table A View:"))
        self.raw_mode_combo = QComboBox()
        self.raw_mode_combo.addItems([
            "Original Raw Values",
            "Model-Ready Preprocessed Values",
        ])
        self.raw_mode_combo.currentIndexChanged.connect(self._refresh_table_a_mode)
        cl.addWidget(self.raw_mode_combo)

        cl.addWidget(QLabel("SHAP Rank:"))
        self.topn_combo = QComboBox()
        self.topn_combo.addItems(["Top 5 Features", "Top 10 Features"])
        self.topn_combo.currentIndexChanged.connect(self._refresh_selected_hour_detail)
        cl.addWidget(self.topn_combo)

        cl.addStretch()

        self.export_btn = QPushButton("Export Hourly Explainability CSV")
        self.export_btn.setObjectName("SecondaryBtn")
        self.export_btn.clicked.connect(self._export_table_b)
        cl.addWidget(self.export_btn)
        root.addWidget(ctrl)

        # Dual Linked Tables Split: Table A (Raw/Preprocessed Observations) | Table B (Hourly Explainability)
        tables_split = QSplitter(Qt.Orientation.Horizontal)

        card_a = QFrame()
        card_a.setObjectName("Card")
        apply_card_shadow(card_a)
        la = QVBoxLayout(card_a)
        la.setContentsMargins(10, 10, 10, 10)
        la.setSpacing(6)
        self.title_a = QLabel("TABLE A: Raw Clinical Observations (Original NaNs Preserved)")
        self.title_a.setObjectName("CardTitle")
        la.addWidget(self.title_a)
        self.legend_a = QLabel("Amber = Missing (NaN) | Rose = SepsisLabel=1 | Click any hour row to sync & explain.")
        self.legend_a.setStyleSheet("color: #64748B; font-size: 11px;")
        self.legend_a.setWordWrap(True)
        la.addWidget(self.legend_a)

        self.model_a = PandasTableModel(highlight_missing=True, highlight_sepsis=True)
        self.table_a = DataTableView()
        self.table_a.setModel(self.model_a)
        self.table_a.setMinimumHeight(230)
        self.table_a.selectionModel().selectionChanged.connect(lambda *_: self._on_table_row_clicked("A"))
        la.addWidget(self.table_a)
        tables_split.addWidget(card_a)

        card_b = QFrame()
        card_b.setObjectName("Card")
        apply_card_shadow(card_b)
        lb = QVBoxLayout(card_b)
        lb.setContentsMargins(10, 10, 10, 10)
        lb.setSpacing(6)
        title_b = QLabel("TABLE B: Hourly Model Explainability & Key Clinical Vitals")
        title_b.setObjectName("CardTitle")
        lb.addWidget(title_b)
        legend_b = QLabel("Includes Previous Probability, Δ Probability, Hour Gap, Actual SepsisLabel & core vitals.")
        legend_b.setStyleSheet("color: #64748B; font-size: 11px;")
        legend_b.setWordWrap(True)
        lb.addWidget(legend_b)

        self.model_b = PandasTableModel(highlight_missing=True, highlight_sepsis=True)
        self.table_b = DataTableView()
        self.table_b.setModel(self.model_b)
        self.table_b.setMinimumHeight(230)
        self.table_b.selectionModel().selectionChanged.connect(lambda *_: self._on_table_row_clicked("B"))
        lb.addWidget(self.table_b)
        tables_split.addWidget(card_b)
        tables_split.setSizes([520, 620])
        root.addWidget(tables_split)

        # Selected-Hour Explanation Banner & "Why did the model's prediction change?" Card
        self.hour_banner = TelemetryBanner(
            "Select an hourly row above (or click a point on the probability chart) to inspect raw clinical changes and SHAP explanations.",
            kind="info",
        )
        root.addWidget(self.hour_banner)

        why_card = QFrame()
        why_card.setObjectName("Card")
        apply_card_shadow(why_card)
        wl = QVBoxLayout(why_card)
        wl.setContentsMargins(14, 10, 14, 10)
        wl.setSpacing(6)
        why_hdr = QLabel("Why did the model's prediction change? (Consecutive Observation & SHAP Delta Analysis)")
        why_hdr.setStyleSheet("font-size: 13px; font-weight: 700; color: #1E3A8A;")
        wl.addWidget(why_hdr)

        self.why_text = QLabel("Waiting for hourly explainability bundle...")
        self.why_text.setWordWrap(True)
        self.why_text.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.why_text.setStyleSheet(
            "background: #EFF6FF; border: 1px solid #BFDBFE; border-radius: 6px; padding: 10px; color: #0F172A; font-size: 12px;"
        )
        wl.addWidget(self.why_text)

        self.prob_change_text = QLabel("")
        self.prob_change_text.setWordWrap(True)
        self.prob_change_text.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.prob_change_text.setStyleSheet(
            "background: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 6px; padding: 8px 10px; color: #1E293B; font-size: 11.5px;"
        )
        wl.addWidget(self.prob_change_text)

        self.auto_summary_text = QLabel("")
        self.auto_summary_text.setWordWrap(True)
        self.auto_summary_text.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.auto_summary_text.setStyleSheet(
            "background: #FFFBEB; border: 1px solid #FDE68A; border-radius: 6px; padding: 8px 10px; color: #78350F; font-size: 11.5px;"
        )
        wl.addWidget(self.auto_summary_text)
        root.addWidget(why_card)

        # Lower Split: Raw Clinical Observation Changes Table | SHAP Hourly + Delta Charts & Ranked Tables
        detail_split = QSplitter(Qt.Orientation.Horizontal)

        chg_card = QFrame()
        chg_card.setObjectName("Card")
        apply_card_shadow(chg_card)
        chgl = QVBoxLayout(chg_card)
        chgl.setContentsMargins(10, 10, 10, 10)
        chgl.setSpacing(6)
        self.chg_title = QLabel("Raw Clinical Observation Change Analysis (Previous vs Current Hour)")
        self.chg_title.setObjectName("CardTitle")
        chgl.addWidget(self.chg_title)
        self.model_chg = PandasTableModel(highlight_missing=False, highlight_sepsis=False)
        self.table_chg = DataTableView()
        self.table_chg.setModel(self.model_chg)
        self.table_chg.setMinimumHeight(290)
        chgl.addWidget(self.table_chg)
        detail_split.addWidget(chg_card)

        shap_card = QFrame()
        shap_card.setObjectName("Card")
        apply_card_shadow(shap_card)
        shl = QVBoxLayout(shap_card)
        shl.setContentsMargins(10, 10, 10, 10)
        shl.setSpacing(6)
        self.shap_title = QLabel("SHAP Positive-Class Contributions (Raw Log-Odds Margin Space)")
        self.shap_title.setObjectName("CardTitle")
        shl.addWidget(self.shap_title)

        self.delta_chart = ChartWidget((5.6, 2.7))
        self.delta_chart.setMinimumHeight(225)
        shl.addWidget(self.delta_chart)

        self.shap_sub_tabs = QTabWidget()
        self.model_topn = PandasTableModel(highlight_missing=False, highlight_sepsis=False)
        self.table_topn = DataTableView()
        self.table_topn.setModel(self.model_topn)
        self.table_topn.setMinimumHeight(170)
        self.shap_sub_tabs.addTab(self.table_topn, "Top Ranked Features")

        self.model_pos = PandasTableModel(highlight_missing=False, highlight_sepsis=False)
        self.table_pos = DataTableView()
        self.table_pos.setModel(self.model_pos)
        self.table_pos.setMinimumHeight(170)
        self.shap_sub_tabs.addTab(self.table_pos, "A. Pushes Positive (+)")

        self.model_neg = PandasTableModel(highlight_missing=False, highlight_sepsis=False)
        self.table_neg = DataTableView()
        self.table_neg.setModel(self.model_neg)
        self.table_neg.setMinimumHeight(170)
        self.shap_sub_tabs.addTab(self.table_neg, "B. Pushes Negative (-)")

        self.model_delta = PandasTableModel(highlight_missing=False, highlight_sepsis=False)
        self.table_delta = DataTableView()
        self.table_delta.setModel(self.model_delta)
        self.table_delta.setMinimumHeight(170)
        self.shap_sub_tabs.addTab(self.table_delta, "Δ SHAP (H vs H-1)")

        shl.addWidget(self.shap_sub_tabs)
        detail_split.addWidget(shap_card)
        detail_split.setSizes([540, 600])
        root.addWidget(detail_split)

    def set_bundle(self, bundle: Dict[str, Any], initial_hour: Optional[int] = None) -> Optional[Dict[str, Any]]:
        """Populate tables and select either initial_hour or the peak probability hour."""
        self._bundle = bundle
        mask_df: pd.DataFrame = bundle["imputed_mask_df"]
        raw_df: pd.DataFrame = bundle["raw_df"]
        lookup: Dict[Tuple[int, str], bool] = {}
        hours_arr = raw_df["Hour"].to_numpy(dtype=int)
        for col in mask_df.columns:
            col_flags = mask_df[col].to_numpy(dtype=bool)
            for idx_r, flg in enumerate(col_flags):
                if flg:
                    lookup[(int(hours_arr[idx_r]), str(col))] = True
        self._imputed_lookup = lookup

        self.hour_combo.blockSignals(True)
        self.hour_combo.clear()
        probs = bundle["probs"]
        peak_pos = int(np.argmax(probs)) if len(probs) else 0
        sel_idx = peak_pos
        for idx, (hr, pr) in enumerate(zip(bundle["hours"], probs)):
            tag = " [Peak]" if idx == peak_pos else ""
            self.hour_combo.addItem(f"Hour {int(hr)} (p={float(pr):.3f}){tag}", userData=int(hr))
            if initial_hour is not None and int(hr) == int(initial_hour):
                sel_idx = idx
        self.hour_combo.setCurrentIndex(sel_idx)
        self.hour_combo.blockSignals(False)

        self.search_edit.blockSignals(True)
        self.search_edit.clear()
        self.search_edit.blockSignals(False)

        self._refresh_table_a_mode()
        self.model_b.set_dataframe(bundle["table_b_explain"])

        chosen_hr = int(self.hour_combo.currentData()) if self.hour_combo.count() > 0 else int(bundle["hours"][0])
        return self.select_hour(chosen_hr, emit_signal=False)

    def _refresh_table_a_mode(self) -> None:
        if self._bundle is None:
            return
        use_prep = "Preprocessed" in self.raw_mode_combo.currentText()
        if use_prep:
            df_show = self._bundle["table_a_preprocessed"]
            self.model_a.set_highlight_missing(False)
            self.model_a.set_dataframe(df_show)
            self.model_a.set_imputed_lookup(self._imputed_lookup)
            self.title_a.setText("TABLE A: Model-Ready Preprocessed Values (Unscaled Input Before Standardization)")
            self.legend_a.setText(
                "Violet = Imputed value (patient forward-fill + training median; missing in raw chart) | Unhighlighted = Observed raw."
            )
        else:
            df_show = self._bundle["table_a_raw"]
            self.model_a.set_highlight_missing(True)
            self.model_a.set_dataframe(df_show)
            self.model_a.set_imputed_lookup(None)
            self.title_a.setText("TABLE A: Original Raw Clinical Observations (Original NaNs Preserved)")
            self.legend_a.setText(
                "Amber = Originally Missing (NaN, NOT replaced) | Rose = Actual SepsisLabel=1 | Click any row to sync."
            )
        self._apply_table_filter()

    def _apply_table_filter(self) -> None:
        if self._bundle is None:
            return
        q = self.search_edit.text().strip().lower()
        use_prep = "Preprocessed" in self.raw_mode_combo.currentText()
        df_a = self._bundle["table_a_preprocessed"] if use_prep else self._bundle["table_a_raw"]
        df_b = self._bundle["table_b_explain"]

        if q:
            if q in ("pos", "sepsis", "positive", "1") and "Actual SepsisLabel" in df_b.columns:
                mask = (df_b["Actual SepsisLabel"] == 1) | (df_b["Predicted Class"] == 1)
            else:
                mask = df_b["ICU Hour"].astype(str).str.contains(q, na=False)
            df_a = df_a[mask.to_numpy()].reset_index(drop=True)
            df_b = df_b[mask.to_numpy()].reset_index(drop=True)

        self.model_a.set_dataframe(df_a)
        if use_prep:
            self.model_a.set_imputed_lookup(self._imputed_lookup)
        self.model_b.set_dataframe(df_b)

    def _step_hour(self, delta: int) -> None:
        if self.hour_combo.count() == 0:
            return
        nxt = max(0, min(self.hour_combo.count() - 1, self.hour_combo.currentIndex() + delta))
        if nxt != self.hour_combo.currentIndex():
            self.hour_combo.setCurrentIndex(nxt)

    def _on_hour_combo_changed(self) -> None:
        if self._syncing_selection or self._bundle is None:
            return
        hr = self.hour_combo.currentData()
        if hr is not None:
            self.select_hour(int(hr), emit_signal=True)

    def _on_table_row_clicked(self, source: str) -> None:
        if self._syncing_selection or self._bundle is None:
            return
        tbl, mdl, col_name = (
            (self.table_a, self.model_a, "Hour") if source == "A" else (self.table_b, self.model_b, "ICU Hour")
        )
        sel = tbl.selectionModel().selectedRows()
        if not sel:
            return
        r = sel[0].row()
        df = mdl.dataframe()
        if col_name in df.columns and 0 <= r < len(df):
            hr = int(df.iloc[r][col_name])
            self.select_hour(hr, emit_signal=True)

    def select_hour(self, target_hour: int, emit_signal: bool = True) -> Optional[Dict[str, Any]]:
        """Synchronize Table A, Table B, dropdown, and all detailed explainability panels to target_hour."""
        if self._bundle is None:
            return None
        self._syncing_selection = True
        try:
            self._selected_hour = int(target_hour)
            # Sync combo
            for idx in range(self.hour_combo.count()):
                if int(self.hour_combo.itemData(idx)) == int(target_hour):
                    self.hour_combo.setCurrentIndex(idx)
                    break
            # Sync Table A row highlight
            df_a = self.model_a.dataframe()
            if "Hour" in df_a.columns:
                m_a = np.where(df_a["Hour"].to_numpy(dtype=int) == int(target_hour))[0]
                if len(m_a) > 0:
                    self.table_a.selectRow(int(m_a[0]))
            # Sync Table B row highlight
            df_b = self.model_b.dataframe()
            if "ICU Hour" in df_b.columns:
                m_b = np.where(df_b["ICU Hour"].to_numpy(dtype=int) == int(target_hour))[0]
                if len(m_b) > 0:
                    self.table_b.selectRow(int(m_b[0]))
        finally:
            self._syncing_selection = False

        detail = self._refresh_selected_hour_detail()
        if emit_signal and detail is not None:
            self.hour_selected.emit(int(detail["hour"]))
        return detail

    def _refresh_selected_hour_detail(self) -> Optional[Dict[str, Any]]:
        if self._bundle is None:
            return None
        hr = self._selected_hour if self._selected_hour is not None else int(self._bundle["hours"][0])
        top_n = 10 if "10" in self.topn_combo.currentText() else 5
        detail = explain_hour_detail(self._bundle, target_hour=hr, top_n=top_n)
        self._last_detail = detail

        pinfo = detail["prob_change_info"]
        prev_str = f"{pinfo['prev_prob']:.4f} (Hr {detail['prev_hour']})" if pinfo["prev_prob"] is not None else "N/A (First Hour)"
        delta_str = f"{pinfo['abs_change']:+.4f} ({pinfo['pct_point_change']:+.1f} pp)" if pinfo["abs_change"] is not None else "N/A"
        act_str = str(pinfo["actual_label"]) if pinfo["actual_label"] is not None else "N/A"
        gap_warn = f"  |  TIME GAP: {detail['hour_gap']} hrs" if detail["hour_gap"] and detail["hour_gap"] > 1 else ""

        self.hour_banner.set_message(
            f"Hour {detail['hour']}  |  Pred Prob: {pinfo['current_prob']:.4f} (Prev: {prev_str}, Δ: {delta_str})  |  "
            f"Pred Class: {pinfo['predicted_class']}  |  Actual SepsisLabel: {act_str}{gap_warn}",
            "warning" if pinfo["predicted_class"] == 1 else "info",
        )

        self.why_text.setText(detail["why_changed_text"])
        self.prob_change_text.setText(f"Probability Change Context: {detail['prob_explanation_text']}")
        self.auto_summary_text.setText(f"Conditional Hourly Summary: {detail['auto_summary_text']}")

        prev_hdr = f"Hour {detail['prev_hour']}" if detail["prev_hour"] is not None else "None"
        self.chg_title.setText(f"Raw Clinical Observation Changes ({prev_hdr} -> Hour {detail['hour']})")
        self.model_chg.set_dataframe(detail["raw_change_df"])

        self.shap_title.setText(
            f"SHAP Positive-Class Attribution at Hour {detail['hour']} (Log-Odds Base={pinfo['base_value']:+.3f} -> Margin={pinfo['cur_margin']:+.3f})"
        )
        self.model_topn.set_dataframe(detail["shap_topn_df"])
        self.model_pos.set_dataframe(detail["shap_pos_df"].head(15))
        self.model_neg.set_dataframe(detail["shap_neg_df"].head(15))
        if not detail["delta_shap_df"].empty:
            self.model_delta.set_dataframe(detail["delta_shap_df"].head(15))
        else:
            self.model_delta.set_dataframe(pd.DataFrame({"Note": ["First observation — no previous hour SHAP delta."]}))

        self._render_shap_delta_chart(detail)
        return detail

    def _render_shap_delta_chart(self, detail: Dict[str, Any]) -> None:
        axes = self.delta_chart.clear_and_get_axes(1, 2)
        ax1, ax2 = axes[0], axes[1]

        top_cur = detail["shap_topn_df"].iloc[::-1]
        if not top_cur.empty:
            vals1 = top_cur["SHAP Contribution (Log-Odds)"].to_numpy(dtype=float)
            cols1 = [THEME_COLORS["danger"] if v > 0 else THEME_COLORS["primary"] for v in vals1]
            y1 = np.arange(len(top_cur))
            ax1.barh(y1, vals1, color=cols1, height=0.62)
            ax1.plot([0.0, 0.0], [-0.5, len(y1) - 0.5], color="#334155", linewidth=0.9)
            ax1.set_yticks(y1)
            ax1.set_yticklabels(top_cur["Feature"].astype(str).tolist(), fontsize=7.5)
        ax1.set_title(f"Top SHAP at Hr {detail['hour']} (Log-Odds)", fontsize=8.8)
        ax1.set_xlabel("SHAP Value", fontsize=8)

        ddf = detail["delta_shap_df"]
        if not ddf.empty:
            top_d = ddf.head(6).iloc[::-1]
            vals2 = top_d["SHAP Change (Δ Log-Odds)"].to_numpy(dtype=float)
            cols2 = [THEME_COLORS["danger"] if v > 0 else THEME_COLORS["primary"] for v in vals2]
            y2 = np.arange(len(top_d))
            ax2.barh(y2, vals2, color=cols2, height=0.62)
            ax2.plot([0.0, 0.0], [-0.5, len(y2) - 0.5], color="#334155", linewidth=0.9)
            ax2.set_yticks(y2)
            ax2.set_yticklabels(top_d["Feature"].astype(str).tolist(), fontsize=7.5)
            ax2.set_title(f"Δ SHAP (Hr {detail['prev_hour']} → {detail['hour']})", fontsize=8.8)
        else:
            ax2.text(0.5, 0.5, "First Hour\n(No Δ SHAP)", transform=ax2.transAxes, ha="center", va="center", color="#64748B", fontsize=8.5)
            ax2.set_title("Δ SHAP vs Previous Hour", fontsize=8.8)
        ax2.set_xlabel("Δ SHAP (Log-Odds)", fontsize=8)
        self.delta_chart.draw()

    def _export_table_b(self) -> None:
        if self._bundle is None:
            QMessageBox.information(self, "No Data", "Load a patient and run prediction first.")
            return
        pid = self._bundle["patient_id"]
        default_p = PREDICTIONS_DIR / f"{pid}_hourly_explainability.csv"
        path, _ = QFileDialog.getSaveFileName(
            self, "Export Hourly Explainability Table CSV", str(default_p), "CSV Files (*.csv)"
        )
        if path:
            out = export_dataframe_csv(self._bundle["table_b_explain"], Path(path))
            self.status_message.emit(f"Exported hourly explainability CSV to {out}")
            QMessageBox.information(self, "Export Complete", f"Saved hourly explainability CSV to:\n{out}")
