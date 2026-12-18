"""Explainable AI (SHAP) and Organ System Analysis views for ESTra."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QColor, QFont
from PyQt6.QtWidgets import (
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QScrollArea,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from backend.explainability import (
    compute_patient_shap,
    compute_population_shap_importance,
)
from backend.organ_system_analysis import analyze_organ_systems
from backend.plain_language_explainer import (
    explain_comparison_plain,
    explain_organ_systems_plain,
    explain_shap_plain,
)
from backend.utils import WorkerThread
from ui.components.chart_widget import ChartWidget
from ui.components.explanation_panel import ComparisonExplanationPanel, PlainExplanationPanel
from ui.styles import apply_card_shadow
from ui.theme.components import TelemetryBanner


class ExplainabilityViewWidget(QWidget):
    """Tab 5: Model Explainability (Population SHAP + Patient Hour-Level Attribution)."""

    shap_computed = pyqtSignal(dict, dict)
    status_message = pyqtSignal(str)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._pred_res: Optional[Dict[str, Any]] = None
        self._comparison_res: Optional[Dict[str, Any]] = None
        self._patient_shap: Optional[Dict[str, Any]] = None
        self._population_shap: Optional[Dict[str, Any]] = None
        self._worker: Optional[WorkerThread] = None
        self._pop_worker: Optional[WorkerThread] = None
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(12)

        # Disclaimer banner: model attribution vs clinical causation
        self.banner = TelemetryBanner(
            "SHAP attributions quantify how each processed feature shifted the XGBoost model output "
            "relative to the training baseline. They explain model behavior, not biological causation or diagnosis.",
            kind="info",
        )
        root.addWidget(self.banner)

        # Controls card
        ctrl = QFrame()
        ctrl.setObjectName("Card")
        apply_card_shadow(ctrl)
        cl = QHBoxLayout(ctrl)
        cl.setContentsMargins(14, 10, 14, 10)
        cl.setSpacing(10)

        lbl_h = QLabel("Inspect ICU Hour:")
        lbl_h.setObjectName("FormLabel")
        cl.addWidget(lbl_h)

        self.hour_combo = QComboBox()
        self.hour_combo.setMinimumWidth(190)
        self.hour_combo.currentIndexChanged.connect(self._on_hour_changed)
        cl.addWidget(self.hour_combo)

        self.recompute_btn = QPushButton("Compute Patient & Population SHAP")
        self.recompute_btn.clicked.connect(self.compute_all)
        cl.addWidget(self.recompute_btn)

        self.pop_btn = QPushButton("Refresh Population SHAP")
        self.pop_btn.setObjectName("SecondaryBtn")
        self.pop_btn.clicked.connect(self.compute_population_only)
        cl.addWidget(self.pop_btn)

        cl.addStretch(1)

        self.method_lbl = QLabel("SHAP engine: waiting for patient prediction")
        self.method_lbl.setStyleSheet("color: #475569; font-size: 11px; font-weight: 600;")
        cl.addWidget(self.method_lbl)

        root.addWidget(ctrl)

        # Scroll area for structured explainability dashboard
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        body = QWidget()
        bl = QVBoxLayout(body)
        bl.setContentsMargins(0, 0, 4, 8)
        bl.setSpacing(12)

        # Row 1: Charts (Selected hour waterfall + Population Beeswarm / P1 vs P2 SHAP)
        top_splitter = QSplitter(Qt.Orientation.Horizontal)

        wf_card = QFrame()
        wf_card.setObjectName("Card")
        apply_card_shadow(wf_card)
        wfl = QVBoxLayout(wf_card)
        wfl.setContentsMargins(14, 12, 14, 12)
        wf_title = QLabel("Individual Patient Hourly SHAP Attribution (Waterfall-Style Contributions)")
        wf_title.setObjectName("CardTitle")
        wfl.addWidget(wf_title)
        self.hour_info_lbl = QLabel("Load a patient and run prediction to inspect per-hour SHAP attributions.")
        self.hour_info_lbl.setStyleSheet("color: #64748B; font-size: 11px;")
        self.hour_info_lbl.setWordWrap(True)
        wfl.addWidget(self.hour_info_lbl)
        self.waterfall_chart = ChartWidget(figsize=(5.2, 3.6))
        self.waterfall_chart.setMinimumHeight(290)
        self.waterfall_chart.setMinimumWidth(300)
        wfl.addWidget(self.waterfall_chart)
        top_splitter.addWidget(wf_card)

        pop_card = QFrame()
        pop_card.setObjectName("Card")
        apply_card_shadow(pop_card)
        popl = QVBoxLayout(pop_card)
        popl.setContentsMargins(14, 12, 14, 12)
        pop_title = QLabel("Population Global SHAP Impact & Beeswarm Distribution (Training Sample)")
        pop_title.setObjectName("CardTitle")
        popl.addWidget(pop_title)
        self.pop_info_lbl = QLabel("Computed from stratified training patients only (held-out test set remains untouched).")
        self.pop_info_lbl.setStyleSheet("color: #64748B; font-size: 11px;")
        self.pop_info_lbl.setWordWrap(True)
        popl.addWidget(self.pop_info_lbl)
        self.beeswarm_chart = ChartWidget(figsize=(5.2, 3.6))
        self.beeswarm_chart.setMinimumHeight(290)
        self.beeswarm_chart.setMinimumWidth(300)
        popl.addWidget(self.beeswarm_chart)
        top_splitter.addWidget(pop_card)
        top_splitter.setSizes([560, 560])
        bl.addWidget(top_splitter)

        # Plain-language SHAP explanation card directly below the top charts
        self.shap_expl_panel = PlainExplanationPanel(why_title="Why does it matter?")
        bl.addWidget(self.shap_expl_panel)

        # Row 2: Top 10 Tables (Individual w/ P1 vs P2 comparison + Population Top 10)
        tbl_splitter = QSplitter(Qt.Orientation.Horizontal)

        ind_tbl_card = QFrame()
        ind_tbl_card.setObjectName("Card")
        apply_card_shadow(ind_tbl_card)
        itl = QVBoxLayout(ind_tbl_card)
        itl.setContentsMargins(14, 12, 14, 12)
        it_title = QLabel("Individual Patient Top 10 SHAP Contributors (with P1 vs P2 Context)")
        it_title.setObjectName("CardTitle")
        itl.addWidget(it_title)
        self.ind_table = QTableWidget(0, 7)
        self.ind_table.setHorizontalHeaderLabels([
            "Rank", "Feature", "Organ System", "Mean |SHAP|", "Hour SHAP", "Direction", "Patient / P2 Value",
        ])
        self.ind_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.ind_table.horizontalHeader().setStretchLastSection(True)
        self.ind_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.ind_table.setAlternatingRowColors(True)
        self.ind_table.setMinimumHeight(250)
        itl.addWidget(self.ind_table)
        tbl_splitter.addWidget(ind_tbl_card)

        pop_tbl_card = QFrame()
        pop_tbl_card.setObjectName("Card")
        apply_card_shadow(pop_tbl_card)
        ptl = QVBoxLayout(pop_tbl_card)
        ptl.setContentsMargins(14, 12, 14, 12)
        pt_title = QLabel("Population Top 10 Global SHAP Features")
        pt_title.setObjectName("CardTitle")
        ptl.addWidget(pt_title)
        self.pop_table = QTableWidget(0, 5)
        self.pop_table.setHorizontalHeaderLabels([
            "Rank", "Feature", "Organ System", "Mean |SHAP|", "Avg Direction",
        ])
        self.pop_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.pop_table.horizontalHeader().setStretchLastSection(True)
        self.pop_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.pop_table.setAlternatingRowColors(True)
        self.pop_table.setMinimumHeight(250)
        ptl.addWidget(self.pop_table)
        tbl_splitter.addWidget(pop_tbl_card)
        tbl_splitter.setSizes([600, 520])
        bl.addWidget(tbl_splitter)

        # Row 3: Optional P1 vs P2 SHAP comparison chart
        cmp_card = QFrame()
        cmp_card.setObjectName("Card")
        apply_card_shadow(cmp_card)
        cmpl = QVBoxLayout(cmp_card)
        cmpl.setContentsMargins(14, 12, 14, 12)
        cmp_title = QLabel("Patient 1 vs Patient 2 Top Feature Attribution Comparison")
        cmp_title.setObjectName("CardTitle")
        cmpl.addWidget(cmp_title)
        self.cmp_info_lbl = QLabel("Run a Patient Comparison in Tab 2 to contrast feature attributions between Patient 1 and Patient 2.")
        self.cmp_info_lbl.setStyleSheet("color: #64748B; font-size: 11px;")
        cmpl.addWidget(self.cmp_info_lbl)
        self.cmp_shap_chart = ChartWidget(figsize=(8.6, 3.0))
        self.cmp_shap_chart.setMinimumHeight(260)
        cmpl.addWidget(self.cmp_shap_chart)
        self.cmp_shap_panel = ComparisonExplanationPanel()
        self.cmp_shap_panel.setVisible(False)
        cmpl.addWidget(self.cmp_shap_panel)
        bl.addWidget(cmp_card)

        scroll.setWidget(body)
        root.addWidget(scroll, 1)

    def set_patient_prediction(self, pred_res: Dict[str, Any], auto_compute: bool = True) -> None:
        self._pred_res = pred_res
        self._patient_shap = None
        df = pred_res.get("predictions_df")
        self.hour_combo.blockSignals(True)
        self.hour_combo.clear()
        if df is not None and not df.empty and "Hour" in df.columns:
            max_idx = int(df["PredictedProbability"].astype(float).idxmax())
            best_pos = 0
            for idx, (_, row) in enumerate(df.iterrows()):
                h = float(row["Hour"])
                p = float(row["PredictedProbability"])
                tag = " [Peak]" if _ == max_idx else ""
                self.hour_combo.addItem(f"Hour {h:g} (p={p:.3f}){tag}", userData=h)
                if _ == max_idx:
                    best_pos = idx
            self.hour_combo.setCurrentIndex(best_pos)
        self.hour_combo.blockSignals(False)
        if auto_compute:
            self.compute_all()

    def set_comparison_result(self, cmp_res: Dict[str, Any]) -> None:
        self._comparison_res = cmp_res
        self._render_individual_table()
        self._render_comparison_shap_chart()

    def set_computed_results(
        self,
        patient_shap: Optional[Dict[str, Any]],
        population_shap: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Apply externally computed SHAP payloads without duplicating work."""
        if patient_shap is not None:
            self._patient_shap = patient_shap
        if population_shap is not None:
            self._population_shap = population_shap
        self._refresh_all_views()

    def select_hour(self, hour: int) -> None:
        """Sync Explainability tab inspection to the selected ICU hour."""
        for idx in range(self.hour_combo.count()):
            val = self.hour_combo.itemData(idx)
            if val is not None and int(float(val)) == int(hour):
                if self.hour_combo.currentIndex() != idx:
                    self.hour_combo.setCurrentIndex(idx)
                break

    def _selected_hour(self) -> Optional[float]:
        val = self.hour_combo.currentData()
        return float(val) if val is not None else None

    def _on_hour_changed(self) -> None:
        if self._pred_res is None:
            return
        hour = self._selected_hour()
        try:
            self._patient_shap = compute_patient_shap(self._pred_res, target_hour=hour)
            self._refresh_all_views()
        except Exception as exc:
            self.status_message.emit(f"Hour SHAP update failed: {exc}")

    def compute_population_only(self) -> None:
        if self._pop_worker is not None and self._pop_worker.isRunning():
            return
        self.pop_btn.setEnabled(False)
        self.method_lbl.setText("Computing population SHAP...")
        self._pop_worker = WorkerThread(compute_population_shap_importance, 1200)
        self._pop_worker.finished_result.connect(self._on_pop_finished)
        self._pop_worker.failed.connect(self._on_worker_failed)
        self._pop_worker.start()

    def _on_pop_finished(self, pop_res: Dict[str, Any]) -> None:
        self.pop_btn.setEnabled(True)
        self._population_shap = pop_res
        self._refresh_all_views()
        if self._patient_shap is not None:
            self.shap_computed.emit(self._patient_shap, self._population_shap)

    def compute_all(self) -> None:
        if self._pred_res is None:
            self.status_message.emit("Load a patient and run prediction first.")
            return
        if self._worker is not None and self._worker.isRunning():
            return
        target_h = self._selected_hour()
        cached_pop = self._population_shap
        pred_res = self._pred_res

        def _task() -> Dict[str, Any]:
            pat = compute_patient_shap(pred_res, target_hour=target_h)
            pop = cached_pop if cached_pop is not None else compute_population_shap_importance(max_rows=1200)
            return {"patient": pat, "population": pop}

        self.recompute_btn.setEnabled(False)
        self.pop_btn.setEnabled(False)
        self.method_lbl.setText("Computing SHAP attributions...")
        self._worker = WorkerThread(_task)
        self._worker.finished_result.connect(self._on_all_finished)
        self._worker.failed.connect(self._on_worker_failed)
        self._worker.start()

    def _on_all_finished(self, payload: Dict[str, Any]) -> None:
        self.recompute_btn.setEnabled(True)
        self.pop_btn.setEnabled(True)
        self._patient_shap = payload.get("patient")
        self._population_shap = payload.get("population")
        self._refresh_all_views()
        if self._patient_shap is not None and self._population_shap is not None:
            self.shap_computed.emit(self._patient_shap, self._population_shap)

    def _on_worker_failed(self, msg: str) -> None:
        self.recompute_btn.setEnabled(True)
        self.pop_btn.setEnabled(True)
        self.method_lbl.setText("SHAP computation failed")
        self.banner.set_message(f"SHAP error: {msg.splitlines()[-1] if msg else 'Unknown error'}", "danger")
        self.status_message.emit(f"SHAP computation error: {msg}")

    def _refresh_all_views(self) -> None:
        if self._patient_shap:
            m = self._patient_shap.get("method", "TreeExplainer")
            bv = self._patient_shap.get("base_value", 0.0)
            self.method_lbl.setText(f"Engine: {m} | Baseline log-odds: {bv:+.3f}")
        self._render_waterfall_chart()
        self._render_beeswarm_chart()
        if self._pred_res is not None:
            sp = explain_shap_plain(self._pred_res, self._patient_shap, self._population_shap)
            self.shap_expl_panel.set_explanation(
                sp["what_am_i_looking_at"],
                sp["what_happened"],
                sp["why_does_it_matter"],
                sp["advanced_details"],
            )
        self._render_individual_table()
        self._render_population_table()
        self._render_comparison_shap_chart()

    def _render_waterfall_chart(self) -> None:
        ax = self.waterfall_chart.clear_and_get_axes()
        self.waterfall_chart.style_axes(ax)
        res = self._patient_shap
        if not res or "ranking_df" not in res or res["ranking_df"].empty:
            ax.text(0.5, 0.5, "No patient SHAP data available.", ha="center", va="center", color="#64748B")
            self.waterfall_chart.draw()
            return

        df = res["ranking_df"].copy()
        df["abs_h"] = df["hour_shap"].abs()
        top = df.sort_values("abs_h", ascending=False).head(10).iloc[::-1]

        feats = top["feature"].astype(str).tolist()
        vals = top["hour_shap"].astype(float).tolist()
        colors = ["#DC2626" if v > 0 else "#2563EB" for v in vals]

        y = np.arange(len(feats))
        ax.barh(y, vals, color=colors, alpha=0.88, height=0.65)
        ax.plot([0.0, 0.0], [-0.6, len(feats) - 0.4], color="#334155", linewidth=1.0, zorder=1)
        ax.set_yticks(y)
        ax.set_yticklabels(feats, fontsize=8.5)
        ax.set_xlabel("SHAP Contribution at Selected Hour (log-odds shift)")

        h = res.get("selected_hour", 0.0)
        p = res.get("selected_hour_probability", 0.0)
        pid = res.get("patient_id", "")
        ax.set_title(f"{pid} | Hour {h:g} (Pred Prob = {p:.3f})", fontsize=10, fontweight="bold")

        for yi, v in zip(y, vals):
            offset = 0.015 * max(0.2, max(abs(x) for x in vals))
            ha = "left" if v >= 0 else "right"
            ax.text(v + (offset if v >= 0 else -offset), yi, f"{v:+.3f}", va="center", ha=ha, fontsize=7.5, color="#0F172A")

        self.hour_info_lbl.setText(
            f"Red bars pushed model risk UP at Hour {h:g}; blue bars pushed risk DOWN relative to expected baseline ({res.get('base_value', 0.0):+.3f})."
        )
        self.waterfall_chart.draw()

    def _render_beeswarm_chart(self) -> None:
        ax = self.beeswarm_chart.clear_and_get_axes()
        self.beeswarm_chart.style_axes(ax)
        pop = self._population_shap
        if not pop or "ranking_df" not in pop or pop["ranking_df"].empty:
            ax.text(0.5, 0.5, "Population SHAP not computed yet.", ha="center", va="center", color="#64748B")
            self.beeswarm_chart.draw()
            return

        rdf = pop["ranking_df"].head(10).iloc[::-1]
        feat_names = list(pop.get("feature_names", []))
        shap_vals = pop.get("shap_values")
        X_sample = pop.get("X_sample")

        if shap_vals is not None and X_sample is not None and len(feat_names) > 0:
            rng = np.random.default_rng(42)
            top_feats = rdf["feature"].astype(str).tolist()
            for row_i, fname in enumerate(top_feats):
                if fname not in feat_names:
                    continue
                cidx = feat_names.index(fname)
                sv = np.asarray(shap_vals[:, cidx], dtype=float)
                xv = np.asarray(X_sample[:, cidx], dtype=float)
                # Normalize feature value to [0, 1] via 5th-95th percentiles for coloring
                lo, hi = np.nanpercentile(xv, 5), np.nanpercentile(xv, 95)
                if hi > lo:
                    norm_x = np.clip((xv - lo) / (hi - lo), 0.0, 1.0)
                else:
                    norm_x = np.full_like(xv, 0.5)
                if len(sv) > 350:
                    sel = rng.choice(len(sv), size=350, replace=False)
                    sv, norm_x = sv[sel], norm_x[sel]
                jitter = rng.uniform(-0.24, 0.24, size=len(sv))
                ax.scatter(
                    sv,
                    np.full_like(sv, row_i) + jitter,
                    c=norm_x,
                    cmap="coolwarm",
                    s=11,
                    alpha=0.72,
                    edgecolors="none",
                )
            ax.plot([0.0, 0.0], [-0.6, len(top_feats) - 0.4], color="#334155", linewidth=0.9, zorder=1)
            ax.set_yticks(np.arange(len(top_feats)))
            ax.set_yticklabels(top_feats, fontsize=8.5)
            ax.set_xlabel("SHAP Value (Low feature = Blue, High feature = Red)")
            ax.set_title(f"Top 10 Global Features ({len(shap_vals)} training rows)", fontsize=10, fontweight="bold")
            self.pop_info_lbl.setText(
                f"Stratified sample of {len(shap_vals)} training-split observations ({pop.get('method', 'TreeExplainer')}). Blue = low feature value, Red = high value."
            )
        else:
            ax.barh(rdf["feature"].astype(str), rdf["mean_abs_shap"].astype(float), color="#2563EB")
            ax.set_xlabel("Mean |SHAP|")
        self.beeswarm_chart.draw()

    @staticmethod
    def _fmt_pat_val(raw_val: Any) -> str:
        if raw_val is None:
            return "N/A"
        if isinstance(raw_val, (int, float, np.integer, np.floating)):
            fv = float(raw_val)
            return f"{fv:.3g}" if np.isfinite(fv) else "N/A"
        s = str(raw_val).strip()
        if not s:
            return "N/A"
        try:
            fv = float(s)
            return f"{fv:.3g}" if np.isfinite(fv) else "N/A"
        except (TypeError, ValueError):
            return s

    def _render_individual_table(self) -> None:
        self.ind_table.setRowCount(0)
        res = self._patient_shap
        if not res or res["ranking_df"].empty:
            return
        p2_shap_map: Dict[str, float] = {}
        p2_val_map: Dict[str, Any] = {}
        p2_shap_obj = None
        if self._comparison_res:
            p2_shap_obj = self._comparison_res.get("shap_p2") or self._comparison_res.get("patient2", {}).get("shap")
        if p2_shap_obj:
            rdf2 = p2_shap_obj.get("ranking_df")
            if rdf2 is not None and not rdf2.empty:
                for _, r2 in rdf2.iterrows():
                    p2_shap_map[str(r2["feature"])] = float(r2["mean_abs_shap"])
                    p2_val_map[str(r2["feature"])] = r2["patient_value_at_hour"]

        top = res["ranking_df"].head(10)
        self.ind_table.setRowCount(len(top))
        for i, (_, r) in enumerate(top.iterrows()):
            feat = str(r["feature"])
            val_txt = f"P1={self._fmt_pat_val(r['patient_value_at_hour'])}"
            if feat in p2_val_map:
                val_txt += f" | P2={self._fmt_pat_val(p2_val_map[feat])} (|SHAP| {p2_shap_map[feat]:.3f})"
            row_vals = [
                str(int(r["rank"])),
                feat,
                str(r["system"]),
                f"{float(r['mean_abs_shap']):.4f}",
                f"{float(r['hour_shap']):+.4f}",
                str(r["direction"]),
                val_txt,
            ]
            for c, val in enumerate(row_vals):
                item = QTableWidgetItem(val)
                if c == 4:
                    item.setForeground(QColor("#DC2626" if float(r["hour_shap"]) > 0 else "#2563EB"))
                self.ind_table.setItem(i, c, item)

    def _render_population_table(self) -> None:
        self.pop_table.setRowCount(0)
        pop = self._population_shap
        if not pop or pop["ranking_df"].empty:
            return
        top = pop["ranking_df"].head(10)
        self.pop_table.setRowCount(len(top))
        for i, (_, r) in enumerate(top.iterrows()):
            vals = [
                str(int(r["rank"])),
                str(r["feature"]),
                str(r["system"]),
                f"{float(r['mean_abs_shap']):.4f}",
                str(r["direction"]),
            ]
            for c, val in enumerate(vals):
                self.pop_table.setItem(i, c, QTableWidgetItem(val))

    def _render_comparison_shap_chart(self) -> None:
        ax = self.cmp_shap_chart.clear_and_get_axes()
        self.cmp_shap_chart.style_axes(ax)
        cmp_res = self._comparison_res
        shap_p1 = (cmp_res.get("shap_p1") or cmp_res.get("patient1", {}).get("shap")) if cmp_res else None
        shap_p2 = (cmp_res.get("shap_p2") or cmp_res.get("patient2", {}).get("shap")) if cmp_res else None
        if not cmp_res or not shap_p1 or not shap_p2:
            self.cmp_shap_panel.setVisible(False)
            ax.text(0.5, 0.5, "Run Patient Comparison (Tab 2) to compare P1 vs P2 SHAP attributions.", ha="center", va="center", color="#64748B")
            self.cmp_shap_chart.draw()
            return

        r1 = shap_p1["ranking_df"].set_index("feature")
        r2 = shap_p2["ranking_df"].set_index("feature")
        combined = pd.DataFrame({
            "p1": r1["mean_abs_shap"],
            "p2": r2["mean_abs_shap"],
        }).fillna(0.0)
        combined["tot"] = combined["p1"] + combined["p2"]
        top = combined.sort_values("tot", ascending=False).head(8)

        x = np.arange(len(top))
        w = 0.36
        p1_id = cmp_res.get("patient1", {}).get("pred", {}).get("patient_id") or cmp_res.get("p1", {}).get("patient_id", "P1")
        p2_id = cmp_res.get("patient2", {}).get("pred", {}).get("patient_id") or cmp_res.get("p2", {}).get("patient_id", "P2")
        ax.bar(x - w / 2, top["p1"].values, width=w, color="#2563EB", label=f"P1 ({p1_id})")
        ax.bar(x + w / 2, top["p2"].values, width=w, color="#06B6D4", label=f"P2 ({p2_id})")
        ax.set_xticks(x)
        ax.set_xticklabels(top.index.tolist(), rotation=20, ha="right", fontsize=8.5)
        ax.set_ylabel("Mean |SHAP|")
        ax.set_title("Top Feature Attributions: Patient 1 vs Patient 2", fontsize=10, fontweight="bold")
        self.cmp_shap_chart.style_legend(ax)
        self.cmp_info_lbl.setText(f"Comparing what drove the model's score across hours for {p1_id} vs {p2_id}.")
        self.cmp_shap_chart.draw()
        plain_c = explain_comparison_plain(cmp_res).get("chart_shap_org_card", {})
        if plain_c:
            self.cmp_shap_panel.setVisible(True)
            self.cmp_shap_panel.set_comparison(
                plain_c["patient_1"],
                plain_c["patient_2"],
                plain_c["main_difference"],
                plain_c["what_should_i_understand"],
                plain_c.get("advanced_details", ""),
            )


class OrganSystemWidget(QWidget):
    """Tab 6: Plain-Language Organ System Analysis grouping physiological measurements without claiming organ failure."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._pred_res: Optional[Dict[str, Any]] = None
        self._organ_p1: Optional[Dict[str, Any]] = None
        self._organ_p2: Optional[Dict[str, Any]] = None
        self._organ_hour_comp: Dict[str, str] = {}
        self._p1_id: str = "Patient 1"
        self._p2_id: str = "Patient 2"
        self._system_cards: Dict[str, Dict[str, QLabel]] = {}
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(12)

        self.strongest_banner = TelemetryBanner(
            "Run patient prediction to compute physiological system summaries. Note: This summarizes observed clinical variables "
            "and model SHAP attribution per system; it does not diagnose organ failure or compute SOFA/qSOFA scores.",
            kind="info",
        )
        root.addWidget(self.strongest_banner)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        body = QWidget()
        bl = QVBoxLayout(body)
        bl.setContentsMargins(0, 0, 4, 8)
        bl.setSpacing(12)

        # 6 Organ System cards in a 3x2 grid
        self.grid_host = QWidget()
        self.cards_grid = QGridLayout(self.grid_host)
        self.cards_grid.setContentsMargins(0, 0, 0, 0)
        self.cards_grid.setSpacing(10)

        system_names = [
            "Cardiovascular",
            "Respiratory",
            "Renal",
            "Hepatic",
            "Inflammatory / Immune",
            "Metabolic / Tissue Perfusion",
        ]
        for idx, sys_name in enumerate(system_names):
            card = QFrame()
            card.setObjectName("Card")
            apply_card_shadow(card)
            cl = QVBoxLayout(card)
            cl.setContentsMargins(14, 12, 14, 12)
            cl.setSpacing(6)

            hdr_row = QHBoxLayout()
            t_lbl = QLabel(sys_name)
            t_lbl.setStyleSheet("font-size: 13px; font-weight: 700; color: #0F172A;")
            hdr_row.addWidget(t_lbl)
            hdr_row.addStretch(1)
            cov_lbl = QLabel("0/0 vars")
            cov_lbl.setStyleSheet(
                "background: #EFF6FF; color: #2563EB; border-radius: 6px; padding: 2px 8px; font-size: 11px; font-weight: 600;"
            )
            hdr_row.addWidget(cov_lbl)
            cl.addLayout(hdr_row)

            status_lbl = QLabel("Insufficient clinical measurements available to assess this organ system.")
            status_lbl.setWordWrap(True)
            status_lbl.setStyleSheet("font-size: 12px; color: #1E293B; font-weight: 600;")
            cl.addWidget(status_lbl)

            meas_lbl = QLabel("Measurements: —")
            meas_lbl.setWordWrap(True)
            meas_lbl.setStyleSheet("font-size: 11px; color: #475569;")
            cl.addWidget(meas_lbl)

            chg_lbl = QLabel("Changes & SHAP: —")
            chg_lbl.setWordWrap(True)
            chg_lbl.setStyleSheet("font-size: 11px; color: #64748B;")
            cl.addWidget(chg_lbl)

            self._system_cards[sys_name] = {
                "cov": cov_lbl,
                "status": status_lbl,
                "meas": meas_lbl,
                "chg": chg_lbl,
            }
            self.cards_grid.addWidget(card, idx // 2, idx % 2)

        bl.addWidget(self.grid_host)

        # Chart + P1/P2 comparison row
        chart_card = QFrame()
        chart_card.setObjectName("Card")
        apply_card_shadow(chart_card)
        chl = QVBoxLayout(chart_card)
        chl.setContentsMargins(14, 12, 14, 12)
        ch_title = QLabel("Organ System Signal Intensity & Model SHAP Attribution")
        ch_title.setObjectName("CardTitle")
        chl.addWidget(ch_title)
        self.organ_chart = ChartWidget(figsize=(8.6, 3.2))
        self.organ_chart.setMinimumHeight(280)
        chl.addWidget(self.organ_chart)
        bl.addWidget(chart_card)

        self.organ_expl_panel = PlainExplanationPanel(why_title="Why does it matter?")
        bl.addWidget(self.organ_expl_panel)

        # System variable table
        tbl_card = QFrame()
        tbl_card.setObjectName("Card")
        apply_card_shadow(tbl_card)
        tl = QVBoxLayout(tbl_card)
        tl.setContentsMargins(14, 12, 14, 12)
        t_title = QLabel("Observed Clinical Variables Grouped by Organ System")
        t_title.setObjectName("CardTitle")
        tl.addWidget(t_title)

        self.var_table = QTableWidget(0, 7)
        self.var_table.setHorizontalHeaderLabels([
            "Organ System", "Variable", "Available Obs", "Mean (Min–Max)", "Latest", "Change", "Mean |SHAP|",
        ])
        self.var_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.var_table.horizontalHeader().setStretchLastSection(True)
        self.var_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.var_table.setAlternatingRowColors(True)
        self.var_table.setMinimumHeight(250)
        tl.addWidget(self.var_table)
        bl.addWidget(tbl_card)

        scroll.setWidget(body)
        root.addWidget(scroll, 1)

    def update_patient(
        self,
        pred_res: Dict[str, Any],
        patient_shap: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        self._p1_id = str(pred_res.get("patient_id", "Patient 1"))
        self._pred_res = pred_res
        self._organ_p1 = analyze_organ_systems(pred_res, patient_shap=patient_shap)
        self._organ_p2 = None
        self._organ_hour_comp = {}
        self._render()
        return self._organ_p1

    def set_organ_hour_comparison(self, hour_comp: Dict[str, str]) -> None:
        """Display selected-hour vs previous-hour comparison inside each physiological system card."""
        self._organ_hour_comp = hour_comp or {}
        if self._organ_p1 is not None:
            self._render()

    def set_comparison_result(self, cmp_res: Dict[str, Any]) -> None:
        if not cmp_res:
            return
        self._p1_id = str(
            cmp_res.get("patient1", {}).get("pred", {}).get("patient_id")
            or cmp_res.get("p1", {}).get("patient_id", self._p1_id)
        )
        self._p2_id = str(
            cmp_res.get("patient2", {}).get("pred", {}).get("patient_id")
            or cmp_res.get("p2", {}).get("patient_id", "Patient 2")
        )
        org1 = cmp_res.get("patient1", {}).get("organs") or cmp_res.get("organ_p1")
        org2 = cmp_res.get("patient2", {}).get("organs") or cmp_res.get("organ_p2")
        if org1:
            self._organ_p1 = org1
        self._organ_p2 = org2
        self._render()

    def _render(self) -> None:
        org = self._organ_p1
        if not org:
            return
        strongest = org.get("strongest_signal_summary", "")
        if strongest:
            self.strongest_banner.set_message(
                f"{strongest}  |  Observed measurements & SHAP contributions only — does not diagnose organ failure or compute SOFA/qSOFA.",
                "info",
            )

        systems = org.get("systems", {})
        sys2 = self._organ_p2.get("systems", {}) if self._organ_p2 else {}
        plain_org = explain_organ_systems_plain(self._pred_res, org) if self._pred_res is not None else None
        plain_groups = (plain_org or {}).get("groups", {})

        for sys_name, widgets in self._system_cards.items():
            info = systems.get(sys_name, {})
            pg = plain_groups.get(sys_name, {})
            avail = int(info.get("available_variables", 0))
            tot = int(info.get("total_variables", 0))
            sufficient = bool(info.get("sufficient_data", False))
            widgets["cov"].setText(f"{avail}/{tot} measured")
            if sufficient:
                widgets["cov"].setStyleSheet(
                    "background: #EFF6FF; color: #2563EB; border-radius: 6px; padding: 2px 8px; font-size: 11px; font-weight: 600;"
                )
            else:
                widgets["cov"].setStyleSheet(
                    "background: #FFFBEB; color: #D97706; border-radius: 6px; padding: 2px 8px; font-size: 11px; font-weight: 600;"
                )

            widgets["status"].setText(str(pg.get("plain_status") or info.get("status_summary", "Not measured in this stay.")))
            meas_txt = f"What it measures: {pg.get('represents', '')}\nWhat happened: {pg.get('what_changed', info.get('measurements_summary', ''))}"
            if sys_name in self._organ_hour_comp:
                meas_txt += f"\nSelected Hour Change: {self._organ_hour_comp[sys_name]}"
            if sys_name in sys2:
                meas_txt += f"\nCompare P2 ({self._p2_id}): {sys2[sys_name].get('measurements_summary', 'No measurements')}"
            widgets["meas"].setText(meas_txt.strip())

            widgets["chg"].setText(f"Why it matters: {pg.get('why_attention', '')}")

        if plain_org and "chart_explanation" in plain_org:
            ce = plain_org["chart_explanation"]
            self.organ_expl_panel.set_explanation(
                ce["what_am_i_looking_at"],
                ce["what_happened"],
                ce["why_does_it_matter"],
                ce["advanced_details"],
            )

        # Render bar chart (signal intensity & SHAP, with P1 vs P2 when available)
        axes = self.organ_chart.clear_and_get_axes(1, 2)
        ax1, ax2 = axes[0], axes[1]
        self.organ_chart.style_axes(ax1)
        self.organ_chart.style_axes(ax2)

        names = list(systems.keys())
        short_names = [n.replace(" / Tissue Perfusion", "").replace(" / Immune", "") for n in names]
        x = np.arange(len(names))
        z1 = [float(systems[n].get("signal_intensity_z", 0.0)) for n in names]
        s1 = [float(systems[n].get("system_shap_abs", 0.0)) for n in names]

        if sys2:
            z2 = [float(sys2.get(n, {}).get("signal_intensity_z", 0.0)) for n in names]
            s2 = [float(sys2.get(n, {}).get("system_shap_abs", 0.0)) for n in names]
            w = 0.36
            ax1.bar(x - w / 2, z1, width=w, color="#2563EB", label=self._p1_id)
            ax1.bar(x + w / 2, z2, width=w, color="#06B6D4", label=self._p2_id)
            ax2.bar(x - w / 2, s1, width=w, color="#2563EB", label=self._p1_id)
            ax2.bar(x + w / 2, s2, width=w, color="#06B6D4", label=self._p2_id)
            self.organ_chart.style_legend(ax1)
            self.organ_chart.style_legend(ax2)
        else:
            ax1.bar(x, z1, color="#2563EB", width=0.52)
            ax2.bar(x, s1, color="#06B6D4", width=0.52)

        ax1.set_xticks(x)
        ax1.set_xticklabels(short_names, rotation=18, ha="right", fontsize=8)
        ax1.set_ylabel("Normalized Deviation Index")
        ax1.set_title("Physiological Signal Intensity by Organ System", fontsize=9.5, fontweight="bold")

        ax2.set_xticks(x)
        ax2.set_xticklabels(short_names, rotation=18, ha="right", fontsize=8)
        ax2.set_ylabel("Sum of Mean |SHAP|")
        ax2.set_title("Model Attribution (SHAP) by Organ System", fontsize=9.5, fontweight="bold")
        self.organ_chart.draw()

        # Populate variable detail table accurately from analyze_organ_systems keys
        rows_flat: List[List[str]] = []
        for sys_name, info in systems.items():
            for vr in info.get("var_rows", []):
                vname = str(vr.get("Variable") or vr.get("variable") or "")
                n_obs = str(vr.get("Measured") or vr.get("available_count") or "—")
                mmm = str(vr.get("Min–Max") or "—")
                latest_s = str(vr.get("Latest") if vr.get("Latest") is not None else "—")
                init_v = vr.get("Initial", "—")
                dir_v = vr.get("Direction", "")
                chg_s = f"{init_v} -> {latest_s} ({dir_v})" if init_v != "Not Measured" else str(dir_v)
                sh_v = vr.get("Mean |SHAP| (value)")
                sh_s = f"{float(sh_v):.4f}" if sh_v is not None else "—"
                rows_flat.append([sys_name, vname, n_obs, mmm, latest_s, chg_s, sh_s])

        self.var_table.setRowCount(len(rows_flat))
        for r_i, r_vals in enumerate(rows_flat):
            for c_i, val in enumerate(r_vals):
                self.var_table.setItem(r_i, c_i, QTableWidgetItem(val))
