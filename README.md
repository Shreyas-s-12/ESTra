# ESTra — Early Sepsis Detection Using Clinical Time-Series Data

ESTra is a modular **PyQt6** desktop application for clinical time-series exploration, preprocessing, statistical analysis, XGBoost-based early sepsis prediction, test-set evaluation, and patient-level prediction on the **PhysioNet 2019 Sepsis Prediction Challenge** dataset (`40,336` ICU patients).

> **Research Disclaimer:** ESTra is an academic research prototype. Its predictions are not a medical diagnosis and must not be used as a substitute for professional clinical assessment.

## Launch Commands (from `C:\ESTra`)

- **Main Application (Full Platform):**
  ```powershell
  py app.py
  ```
- **Standalone Dataset Explorer:**
  ```powershell
  py dataset.py
  ```

## Installation

All dependencies are listed in `requirements.txt`:

```powershell
py -m pip install -r requirements.txt
```

## Architecture

- `config.py` — Centralized `pathlib` directory discovery (`training_setA`, `training_setB`), clinical schema, XGBoost baseline hyperparameters, and UI palette.
- `backend/` — Pure Python data loading, patient indexing, preprocessing (train-only imputation/scaling), patient-level splitting (70/15/15), XGBoost training/evaluation, patient prediction, and CSV/Excel/report exports.
- `ui/` — PyQt6 dark-navy desktop interface (`MainWindow`, persistent `SidebarWidget`, 7 workflow pages, and reusable `MetricCard`, `ChartWidget`, `PandasTableModel`/`DataTableView`, and `LoadingDialog` components).
- `src/` — Preserved dataset conversion and Stage 1/Stage 2 analysis scripts.
