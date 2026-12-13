"""Clinical taxonomy, units, and monitoring priority metadata for ESTra predictors."""

from __future__ import annotations

from config import CLINICAL_COLUMNS

# Category constants
CAT_VITALS = "Vital Signs"
CAT_LABS = "Laboratory Measurements"
CAT_DEMO_ICU = "Demographic & ICU-Related"

# Clinical monitoring priority levels (domain-informed, distinct from ML predictive importance)
PRIORITY_HIGH = "High"
PRIORITY_MEDIUM = "Medium"
PRIORITY_LOWER = "Lower"

VARIABLE_METADATA: dict[str, dict[str, str]] = {
    # --- 1. Vital Signs (8) ---
    "HR": {
        "category": CAT_VITALS,
        "full_name": "Heart Rate",
        "unit": "beats/min",
        "clinical_priority": PRIORITY_HIGH,
        "clinical_rationale": "Core SIRS/hemodynamic marker; tachycardia is a primary early physiological response to systemic infection and distributive shock.",
    },
    "O2Sat": {
        "category": CAT_VITALS,
        "full_name": "Pulse Oximetry (SpO2)",
        "unit": "%",
        "clinical_priority": PRIORITY_HIGH,
        "clinical_rationale": "Continuous respiratory oxygenation indicator; desaturation reflects acute lung injury or sepsis-induced hypoxemia.",
    },
    "Temp": {
        "category": CAT_VITALS,
        "full_name": "Body Temperature",
        "unit": "deg C",
        "clinical_priority": PRIORITY_HIGH,
        "clinical_rationale": "Core SIRS criterion; both hyperthermia (>38.3 C) and hypothermia (<36.0 C) signal dysregulated host response.",
    },
    "SBP": {
        "category": CAT_VITALS,
        "full_name": "Systolic Blood Pressure",
        "unit": "mm Hg",
        "clinical_priority": PRIORITY_HIGH,
        "clinical_rationale": "Key qSOFA criterion (<=100 mm Hg) and primary indicator of sepsis-induced hypotension and hemodynamic instability.",
    },
    "MAP": {
        "category": CAT_VITALS,
        "full_name": "Mean Arterial Pressure",
        "unit": "mm Hg",
        "clinical_priority": PRIORITY_HIGH,
        "clinical_rationale": "Central Sepsis-3 cardiovascular SOFA determinant (MAP < 70 mm Hg or vasopressor need) governing end-organ perfusion.",
    },
    "DBP": {
        "category": CAT_VITALS,
        "full_name": "Diastolic Blood Pressure",
        "unit": "mm Hg",
        "clinical_priority": PRIORITY_MEDIUM,
        "clinical_rationale": "Reflects systemic vascular resistance and vasodilation in distributive septic shock, though secondary to MAP/SBP in guidelines.",
    },
    "Resp": {
        "category": CAT_VITALS,
        "full_name": "Respiration Rate",
        "unit": "breaths/min",
        "clinical_priority": PRIORITY_HIGH,
        "clinical_rationale": "Core qSOFA (>=22/min) and SIRS criterion; tachypnea often precedes overt hypotension in early sepsis.",
    },
    "EtCO2": {
        "category": CAT_VITALS,
        "full_name": "End-Tidal Carbon Dioxide",
        "unit": "mm Hg",
        "clinical_priority": PRIORITY_LOWER,
        "clinical_rationale": "Clinically useful for ventilated/intubated respiratory monitoring and perfusion tracking, but rarely recorded across general ICU cohorts.",
    },
    # --- 2. Laboratory Measurements (26) ---
    "BaseExcess": {
        "category": CAT_LABS,
        "full_name": "Excess Bicarbonate (Base Excess)",
        "unit": "mmol/L",
        "clinical_priority": PRIORITY_MEDIUM,
        "clinical_rationale": "Quantifies metabolic acidosis severity resulting from hypoperfusion and lactic acidosis.",
    },
    "HCO3": {
        "category": CAT_LABS,
        "full_name": "Bicarbonate",
        "unit": "mmol/L",
        "clinical_priority": PRIORITY_MEDIUM,
        "clinical_rationale": "Acid-base buffer marker; depletion reflects metabolic acidosis compensation in severe infection.",
    },
    "FiO2": {
        "category": CAT_LABS,
        "full_name": "Fraction of Inspired Oxygen",
        "unit": "fraction (0-1)",
        "clinical_priority": PRIORITY_HIGH,
        "clinical_rationale": "Essential denominator of the PaO2/FiO2 respiratory SOFA ratio and indicator of escalating oxygen support.",
    },
    "pH": {
        "category": CAT_LABS,
        "full_name": "Arterial Blood pH",
        "unit": "pH units",
        "clinical_priority": PRIORITY_MEDIUM,
        "clinical_rationale": "Direct acid-base balance marker; acidemia reflects severe metabolic or respiratory decompensation.",
    },
    "PaCO2": {
        "category": CAT_LABS,
        "full_name": "Partial Pressure of Arterial CO2",
        "unit": "mm Hg",
        "clinical_priority": PRIORITY_MEDIUM,
        "clinical_rationale": "SIRS criterion (<32 mm Hg via hyperventilation) and respiratory failure indicator on arterial blood gas.",
    },
    "SaO2": {
        "category": CAT_LABS,
        "full_name": "Arterial Oxygen Saturation",
        "unit": "%",
        "clinical_priority": PRIORITY_MEDIUM,
        "clinical_rationale": "Invasive arterial blood gas confirmation of oxygenation alongside FiO2 and SpO2.",
    },
    "AST": {
        "category": CAT_LABS,
        "full_name": "Aspartate Transaminase",
        "unit": "IU/L",
        "clinical_priority": PRIORITY_LOWER,
        "clinical_rationale": "Marker of hepatocellular injury or ischemic hepatitis; selectively ordered when hepatic involvement is suspected.",
    },
    "BUN": {
        "category": CAT_LABS,
        "full_name": "Blood Urea Nitrogen",
        "unit": "mg/dL",
        "clinical_priority": PRIORITY_HIGH,
        "clinical_rationale": "Routinely measured renal perfusion and catabolic marker; elevated BUN signals sepsis-associated acute kidney injury.",
    },
    "Alkalinephos": {
        "category": CAT_LABS,
        "full_name": "Alkaline Phosphatase",
        "unit": "IU/L",
        "clinical_priority": PRIORITY_LOWER,
        "clinical_rationale": "Cholestatic/biliary liver enzyme panel marker; low recording frequency and lower acute specificity than bilirubin.",
    },
    "Calcium": {
        "category": CAT_LABS,
        "full_name": "Serum Calcium",
        "unit": "mg/dL",
        "clinical_priority": PRIORITY_MEDIUM,
        "clinical_rationale": "Frequently measured electrolyte; hypocalcemia is commonly observed in critical illness and septic inflammation.",
    },
    "Chloride": {
        "category": CAT_LABS,
        "full_name": "Serum Chloride",
        "unit": "mmol/L",
        "clinical_priority": PRIORITY_LOWER,
        "clinical_rationale": "Routine electrolyte reflecting fluid resuscitation status and hyperchloremic acidosis, less specific for sepsis onset.",
    },
    "Creatinine": {
        "category": CAT_LABS,
        "full_name": "Serum Creatinine",
        "unit": "mg/dL",
        "clinical_priority": PRIORITY_HIGH,
        "clinical_rationale": "Direct Sepsis-3 renal SOFA organ dysfunction marker for acute kidney injury.",
    },
    "Bilirubin_direct": {
        "category": CAT_LABS,
        "full_name": "Direct Bilirubin",
        "unit": "mg/dL",
        "clinical_priority": PRIORITY_LOWER,
        "clinical_rationale": "Specific conjugated hepatic dysfunction marker, but extremely sparse (<0.5% availability) in routine ICU flowsheets.",
    },
    "Glucose": {
        "category": CAT_LABS,
        "full_name": "Serum Glucose",
        "unit": "mg/dL",
        "clinical_priority": PRIORITY_MEDIUM,
        "clinical_rationale": "Frequently checked metabolic stress marker; stress hyperglycemia occurs in systemic inflammation and catecholamine surge.",
    },
    "Lactate": {
        "category": CAT_LABS,
        "full_name": "Serum Lactate",
        "unit": "mmol/L",
        "clinical_priority": PRIORITY_HIGH,
        "clinical_rationale": "Gold-standard marker of tissue hypoperfusion and cellular dysoxia; central to Sepsis-3 septic shock criteria (>2 mmol/L). Ordered selectively on clinical suspicion.",
    },
    "Magnesium": {
        "category": CAT_LABS,
        "full_name": "Serum Magnesium",
        "unit": "mmol/dL",
        "clinical_priority": PRIORITY_LOWER,
        "clinical_rationale": "Routine ICU electrolyte monitored for arrhythmia prevention rather than sepsis-specific organ dysfunction.",
    },
    "Phosphate": {
        "category": CAT_LABS,
        "full_name": "Serum Phosphate",
        "unit": "mg/dL",
        "clinical_priority": PRIORITY_LOWER,
        "clinical_rationale": "Metabolic electrolyte; alterations occur in severe catabolism or renal dysfunction, secondary to core SOFA labs.",
    },
    "Potassium": {
        "category": CAT_LABS,
        "full_name": "Serum Potassium",
        "unit": "mmol/L",
        "clinical_priority": PRIORITY_MEDIUM,
        "clinical_rationale": "High-frequency electrolyte closely linked to renal failure, acidemia shifts, and hemodynamic safety.",
    },
    "Bilirubin_total": {
        "category": CAT_LABS,
        "full_name": "Total Bilirubin",
        "unit": "mg/dL",
        "clinical_priority": PRIORITY_MEDIUM,
        "clinical_rationale": "Direct Sepsis-3 hepatic SOFA marker, though ordered intermittently when liver panel is clinically indicated.",
    },
    "TroponinI": {
        "category": CAT_LABS,
        "full_name": "Troponin I",
        "unit": "ng/mL",
        "clinical_priority": PRIORITY_LOWER,
        "clinical_rationale": "Cardiac injury biomarker elevated in septic cardiomyopathy, but ordered in <1% of ICU hours.",
    },
    "Hct": {
        "category": CAT_LABS,
        "full_name": "Hematocrit",
        "unit": "%",
        "clinical_priority": PRIORITY_MEDIUM,
        "clinical_rationale": "Routine CBC indicator of hemoconcentration, anemia, or fluid resuscitation dilution.",
    },
    "Hgb": {
        "category": CAT_LABS,
        "full_name": "Hemoglobin",
        "unit": "g/dL",
        "clinical_priority": PRIORITY_MEDIUM,
        "clinical_rationale": "Determinant of oxygen-carrying capacity and anemia of critical illness.",
    },
    "PTT": {
        "category": CAT_LABS,
        "full_name": "Partial Thromboplastin Time",
        "unit": "seconds",
        "clinical_priority": PRIORITY_LOWER,
        "clinical_rationale": "Coagulation pathway marker relevant to sepsis-induced coagulopathy/DIC, but selectively measured.",
    },
    "WBC": {
        "category": CAT_LABS,
        "full_name": "White Blood Cell Count",
        "unit": "10^3/uL",
        "clinical_priority": PRIORITY_HIGH,
        "clinical_rationale": "Core SIRS infection/inflammation criterion (leukocytosis >12 or leukopenia <4).",
    },
    "Fibrinogen": {
        "category": CAT_LABS,
        "full_name": "Fibrinogen",
        "unit": "mg/dL",
        "clinical_priority": PRIORITY_LOWER,
        "clinical_rationale": "Acute-phase reactant and DIC/coagulopathy marker, but very rarely measured (<1% availability).",
    },
    "Platelets": {
        "category": CAT_LABS,
        "full_name": "Platelet Count",
        "unit": "10^3/uL",
        "clinical_priority": PRIORITY_HIGH,
        "clinical_rationale": "Direct Sepsis-3 coagulation SOFA organ dysfunction marker (<150 x 10^3/uL thrombocytopenia).",
    },
    # --- 3. Demographic & ICU-Related Variables (6) ---
    "Age": {
        "category": CAT_DEMO_ICU,
        "full_name": "Patient Age",
        "unit": "years",
        "clinical_priority": PRIORITY_HIGH,
        "clinical_rationale": "Universal baseline risk modifier; advanced age strongly alters baseline physiology and sepsis susceptibility.",
    },
    "Gender": {
        "category": CAT_DEMO_ICU,
        "full_name": "Patient Gender (0=Female, 1=Male)",
        "unit": "binary",
        "clinical_priority": PRIORITY_LOWER,
        "clinical_rationale": "Universal demographic baseline covariate recorded at 100% availability for stratification, not an acute physiological monitor.",
    },
    "Unit1": {
        "category": CAT_DEMO_ICU,
        "full_name": "Medical ICU Indicator (MICU)",
        "unit": "binary",
        "clinical_priority": PRIORITY_LOWER,
        "clinical_rationale": "Administrative ICU unit identifier capturing case-mix differences (medical vs surgical ICU), partially missing across hospitals.",
    },
    "Unit2": {
        "category": CAT_DEMO_ICU,
        "full_name": "Surgical ICU Indicator (SICU)",
        "unit": "binary",
        "clinical_priority": PRIORITY_LOWER,
        "clinical_rationale": "Administrative ICU unit identifier complementary to Unit1 capturing surgical case-mix context.",
    },
    "HospAdmTime": {
        "category": CAT_DEMO_ICU,
        "full_name": "Hours Between Hospital Admit and ICU Admit",
        "unit": "hours",
        "clinical_priority": PRIORITY_MEDIUM,
        "clinical_rationale": "Captures pre-ICU hospitalization duration (ward deterioration vs direct ED admission) with ~100% availability.",
    },
    "ICULOS": {
        "category": CAT_DEMO_ICU,
        "full_name": "ICU Length of Stay (Hour Index)",
        "unit": "hours",
        "clinical_priority": PRIORITY_HIGH,
        "clinical_rationale": "Time-in-ICU trajectory index (100% available); prolonged ICU stay strongly correlates with nosocomial sepsis exposure and temporal risk.",
    },
}

assert set(VARIABLE_METADATA.keys()) == set(CLINICAL_COLUMNS), (
    "Metadata keys must exactly match the 40 clinical predictors."
)


def classify_availability_tier(availability_pct: float) -> str:
    """Classify availability percentage into High, Moderate, or Low availability."""
    if availability_pct >= 80.0:
        return "High (>=80%)"
    if availability_pct >= 40.0:
        return "Moderate (40-79.99%)"
    return "Low (<40%)"
