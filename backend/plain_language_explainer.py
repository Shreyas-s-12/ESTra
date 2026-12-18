"""Plain-language deterministic clinical & AI explanation engine for ESTra.

Architecture separates three responsibilities:
1. Data calculation (statistics, jumps, stable periods, threshold crossings)
2. Clinical interpretation (unit-checked reference context, neutral directional meaning)
3. Plain-language sentence generation (everyday English, strictly data-grounded)
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from backend.clinical_trends import compute_variable_trends, explain_probability_curve
from backend.organ_system_analysis import analyze_organ_systems
from backend.time_window_analysis import analyze_12hour_window

CORE_13_VARIABLES: List[str] = [
    "HR", "Resp", "O2Sat", "SBP", "DBP", "MAP", "Temp",
    "Lactate", "WBC", "Creatinine", "BUN", "Platelets", "Glucose",
]

# Unit-checked informational adult reference context and plain-English descriptions.
# Note: Never used as automated diagnostic rules; always interpreted with clinical context caveats.
VARIABLE_PLAIN_SPECS: Dict[str, Dict[str, Any]] = {
    "HR": {
        "plain_name": "Heart Rate",
        "unit_label": "beats per minute",
        "unit_short": "bpm",
        "what_it_is": "how many times the patient's heart beats in one minute during their ICU stay",
        "low_ref": 60.0,
        "high_ref": 100.0,
        "up_meaning": "A faster heartbeat can happen when the body is stressed, in pain, dehydrated, or fighting an infection.",
        "down_meaning": "A slower heartbeat can reflect rest, recovery from stress, medications, or a drop in heart pacing that clinicians monitor.",
        "high_significance": "Heartbeats above 100 beats per minute (tachycardia) can occur when the body is under stress, including during an infection. Doctors look at this alongside blood pressure and temperature.",
        "low_significance": "Heartbeats below 60 beats per minute can happen during rest or with certain medicines, though sudden drops deserve clinical review.",
        "stable_significance": "Keeping a steady heart rate generally means the heart is not experiencing major rapid swings during this period.",
        "jump_tol": 12.0,
        "stable_tol": 4.0,
    },
    "Resp": {
        "plain_name": "Respiratory Rate (Breathing Rate)",
        "unit_label": "breaths per minute",
        "unit_short": "breaths/min",
        "what_it_is": "how many breaths the patient takes each minute during their ICU stay",
        "low_ref": 12.0,
        "high_ref": 20.0,
        "up_meaning": "Faster breathing can happen when the body needs more oxygen, has a fever, feels anxious, or is responding to inflammation or infection.",
        "down_meaning": "Slower breathing can mean breathing effort calmed down, or can occur with sedation or fatigue, so doctors check it alongside oxygen levels.",
        "high_significance": "Breathing faster than 20 to 22 breaths per minute can be an early sign that the body is working harder, which is often checked closely when infection is suspected.",
        "low_significance": "Very slow breathing below 12 breaths per minute can reduce oxygen intake and may be checked alongside medications or ventilator support.",
        "stable_significance": "A steady breathing rate suggests no sudden shifts in breathing effort during the observed hours.",
        "jump_tol": 4.0,
        "stable_tol": 2.0,
    },
    "O2Sat": {
        "plain_name": "Oxygen Saturation (Blood Oxygen)",
        "unit_label": "percent oxygen saturation (%)",
        "unit_short": "%",
        "what_it_is": "how much oxygen the red blood cells are carrying, measured as a percentage out of 100%",
        "low_ref": 92.0,
        "high_ref": 100.0,
        "up_meaning": "An upward move in oxygen percentage toward the mid-to-high 90s means the blood is carrying more oxygen (sometimes aided by oxygen support).",
        "down_meaning": "A downward drop means less oxygen is reaching the bloodstream, which doctors watch closely because low oxygen strains organs.",
        "high_significance": "Higher oxygen readings near 95%–100% generally show adequate oxygen in the blood at those hours.",
        "low_significance": "Drops below 92% mean blood oxygen fell lower than usual and may need clinical attention alongside breathing rate and oxygen therapy settings.",
        "stable_significance": "Steady oxygen levels in the upper range suggest oxygenation stayed consistent without sudden drops.",
        "jump_tol": 3.0,
        "stable_tol": 1.5,
    },
    "SBP": {
        "plain_name": "Systolic Blood Pressure (Top Number)",
        "unit_label": "millimeters of mercury (blood pressure measurement)",
        "unit_short": "mm Hg",
        "what_it_is": "the peak pressure pushing blood out of the heart with each beat",
        "low_ref": 90.0,
        "high_ref": 140.0,
        "up_meaning": "An increase from low pressure can show blood pressure recovering, while very high rises above 140 mmHg can reflect pain, stress, or existing hypertension.",
        "down_meaning": "A noticeable drop—especially below 90 to 100 mmHg—can mean less pressure is moving blood to vital organs.",
        "high_significance": "Readings above 140 mmHg reflect higher pressure, which doctors interpret using the patient's baseline and medications.",
        "low_significance": "Drops below 90 to 100 mmHg are closely watched in ICU care because low pressure can reduce blood flow to organs during serious illness.",
        "stable_significance": "Steady systolic pressure suggests circulation stayed relatively consistent without major crashes or spikes.",
        "jump_tol": 15.0,
        "stable_tol": 6.0,
    },
    "DBP": {
        "plain_name": "Diastolic Blood Pressure (Bottom Number)",
        "unit_label": "millimeters of mercury (blood pressure measurement)",
        "unit_short": "mm Hg",
        "what_it_is": "the resting pressure in the blood vessels between heartbeats",
        "low_ref": 60.0,
        "high_ref": 90.0,
        "up_meaning": "A rise from low values can mean blood vessels are tightening back toward normal tone, whereas high readings above 90 mmHg show higher resting vessel pressure.",
        "down_meaning": "A drop in bottom pressure can happen when blood vessels relax or widen too much, which can happen during severe inflammation.",
        "high_significance": "Higher resting blood pressure above 90 mmHg is evaluated against the patient's normal baseline.",
        "low_significance": "Readings below 60 mmHg can signal relaxed blood vessels or lower circulation pressure, checked together with overall blood pressure (MAP).",
        "stable_significance": "Steady diastolic pressure indicates resting blood vessel pressure did not swing sharply.",
        "jump_tol": 10.0,
        "stable_tol": 4.0,
    },
    "MAP": {
        "plain_name": "Mean Arterial Pressure (Average Blood Pressure)",
        "unit_label": "millimeters of mercury (blood pressure measurement)",
        "unit_short": "mm Hg",
        "what_it_is": "the average blood pressure pushing blood into the body's organs throughout each heartbeat cycle",
        "low_ref": 65.0,
        "high_ref": 105.0,
        "up_meaning": "An increase from lower values generally helps keep blood reaching the brain, kidneys, and other organs.",
        "down_meaning": "A drop below 65 to 70 mmHg means organs may not be receiving enough blood flow pressure and needs prompt medical review.",
        "high_significance": "Readings above 105 mmHg reflect higher overall blood pressure and are evaluated with the patient's history and medicines.",
        "low_significance": "In ICU care, an average blood pressure dropping below 65 mmHg is carefully monitored because major organs rely on this pressure for steady blood flow.",
        "stable_significance": "Steady average blood pressure above 65 mmHg indicates circulation pressure remained consistent.",
        "jump_tol": 10.0,
        "stable_tol": 4.0,
    },
    "Temp": {
        "plain_name": "Body Temperature",
        "unit_label": "degrees Celsius (°C)",
        "unit_short": "deg C",
        "what_it_is": "how warm the patient's body is during their ICU stay",
        "low_ref": 36.0,
        "high_ref": 38.0,
        "up_meaning": "A rise above 38.0 °C indicates a fever, which commonly occurs when the immune system reacts to an infection or inflammation.",
        "down_meaning": "A drop below 36.0 °C (abnormally low body temperature) can also occur in severe stress or infection, while cooling from a high fever toward 37 °C moves back toward normal.",
        "high_significance": "Temperatures above 38.0 °C signal a fever, a common sign that the body may be fighting infection or inflammation.",
        "low_significance": "Temperatures below 36.0 °C are unusually low and can also occur during severe illness, so doctors check both high and low extremes.",
        "stable_significance": "A steady body temperature near 36.5–37.5 °C shows no fever spikes or sudden chills during those hours.",
        "jump_tol": 0.7,
        "stable_tol": 0.3,
    },
    "Lactate": {
        "plain_name": "Blood Lactate",
        "unit_label": "millimoles per liter (lactate measurement)",
        "unit_short": "mmol/L",
        "what_it_is": "a blood test showing whether the body's tissues are getting enough oxygen and energy",
        "low_ref": 0.5,
        "high_ref": 2.0,
        "up_meaning": "Rising lactate—especially above 2.0 mmol/L—can mean tissues are under physical stress or not receiving enough oxygen from the circulation.",
        "down_meaning": "Falling lactate back toward or below 2.0 mmol/L is often seen as circulation and oxygen delivery improve.",
        "high_significance": "Lactate above 2.0 mmol/L can signal tissue stress or reduced oxygen delivery, so care teams watch it closely alongside blood pressure.",
        "low_significance": "Low lactate levels within normal bounds do not raise tissue-stress concern on their own.",
        "stable_significance": "Stable lactate suggests no abrupt worsening in tissue oxygen stress across the tested samples.",
        "jump_tol": 0.6,
        "stable_tol": 0.3,
    },
    "WBC": {
        "plain_name": "White Blood Cell Count",
        "unit_label": "thousand white blood cells per microliter of blood",
        "unit_short": "10^3/uL",
        "what_it_is": "the number of infection-fighting cells in the blood",
        "low_ref": 4.0,
        "high_ref": 12.0,
        "up_meaning": "An increase above 12 often happens when the immune system ramps up to respond to infection or inflammation.",
        "down_meaning": "A drop below 4 can mean the body's immune cells are depleted or suppressed, while coming down from very high levels toward normal can reflect recovery.",
        "high_significance": "Counts above 12 suggest an active immune or inflammatory response, though other conditions and surgeries can also raise white blood cells.",
        "low_significance": "Counts below 4 are unusually low and can also accompany serious infection or immune suppression.",
        "stable_significance": "Stable white blood cell results show no sharp swings across the lab tests that were taken.",
        "jump_tol": 2.5,
        "stable_tol": 1.0,
    },
    "Creatinine": {
        "plain_name": "Blood Creatinine (Kidney Filter Marker)",
        "unit_label": "milligrams per deciliter",
        "unit_short": "mg/dL",
        "what_it_is": "a waste product filtered out by the kidneys, used to check how well the kidneys are clearing waste",
        "low_ref": 0.5,
        "high_ref": 1.2,
        "up_meaning": "A rising level suggests the kidneys may be filtering waste more slowly under illness stress, dehydration, or low blood pressure.",
        "down_meaning": "A decreasing level toward normal generally suggests kidney waste clearance is improving.",
        "high_significance": "Readings above 1.2 mg/dL (especially rising values) indicate kidney stress and prompt doctors to review hydration, blood pressure, and kidney function.",
        "low_significance": "Lower creatinine values are generally not concerning for acute kidney slowdown.",
        "stable_significance": "Steady creatinine across checks indicates no sharp shift in kidney waste levels during the measured period.",
        "jump_tol": 0.3,
        "stable_tol": 0.15,
    },
    "BUN": {
        "plain_name": "Blood Urea Nitrogen (Kidney & Hydration Marker)",
        "unit_label": "milligrams per deciliter",
        "unit_short": "mg/dL",
        "what_it_is": "a nitrogen waste measurement in blood linked to kidney filtering, hydration, and body protein breakdown",
        "low_ref": 7.0,
        "high_ref": 20.0,
        "up_meaning": "Rising BUN can reflect slower kidney filtering, dehydration, or increased stress on the body.",
        "down_meaning": "Falling BUN toward 20 mg/dL or below suggests improving hydration or kidney clearance.",
        "high_significance": "Readings above 20 mg/dL can accompany dehydration or kidney stress and are reviewed together with Creatinine.",
        "low_significance": "Low BUN on its own is generally not a sign of acute kidney slowdown.",
        "stable_significance": "Steady BUN levels indicate no abrupt rise in blood urea waste across tested samples.",
        "jump_tol": 5.0,
        "stable_tol": 2.0,
    },
    "Platelets": {
        "plain_name": "Platelet Count (Blood Clotting Cells)",
        "unit_label": "thousand platelets per microliter of blood",
        "unit_short": "10^3/uL",
        "what_it_is": "the tiny cells in blood that help stop bleeding by forming clots",
        "low_ref": 150.0,
        "high_ref": 450.0,
        "up_meaning": "Rising platelets from a low point show blood clotting cells recovering; very high values can reflect ongoing inflammation.",
        "down_meaning": "A significant drop—especially below 150—can happen when severe illness or infection uses up platelets faster than the body replaces them.",
        "high_significance": "Counts above 450 can reflect inflammation or recovery and are interpreted by clinicians alongside other blood tests.",
        "low_significance": "Counts dropping below 150 are watched closely because low platelets can increase bleeding risk and can reflect systemic illness stress.",
        "stable_significance": "Steady platelet counts show clotting-cell levels did not fall sharply during tested hours.",
        "jump_tol": 30.0,
        "stable_tol": 15.0,
    },
    "Glucose": {
        "plain_name": "Blood Glucose (Blood Sugar)",
        "unit_label": "milligrams per deciliter",
        "unit_short": "mg/dL",
        "what_it_is": "how much sugar is circulating in the blood for energy",
        "low_ref": 70.0,
        "high_ref": 140.0,
        "up_meaning": "Higher blood sugar often happens during physical stress, infection, nutrition support, or diabetes.",
        "down_meaning": "Drops below 70 mg/dL mean blood sugar is getting too low and can quickly affect energy and brain function; coming down from very high values toward normal is safer.",
        "high_significance": "Elevated blood sugar above 140–180 mg/dL commonly occurs during severe body stress and is often managed carefully in ICU care.",
        "low_significance": "Blood sugar below 70 mg/dL needs prompt attention so the body and brain keep enough fuel.",
        "stable_significance": "Relatively steady blood sugar shows no dangerous lows or sharp spikes across recorded checks.",
        "jump_tol": 35.0,
        "stable_tol": 15.0,
    },
}

DEFAULT_OTHER_SPEC = {
    "up_meaning": "Values moved higher over the observed period.",
    "down_meaning": "Values moved lower over the observed period.",
    "high_significance": "Noticeable increases should be reviewed alongside other vital signs and laboratory tests.",
    "low_significance": "Noticeable decreases should be reviewed alongside other vital signs and laboratory tests.",
    "stable_significance": "Values stayed fairly steady across recorded hours.",
}


def _get_spec(var: str, catalog_entry: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    if var in VARIABLE_PLAIN_SPECS:
        return VARIABLE_PLAIN_SPECS[var]
    full_name = (catalog_entry or {}).get("full_name") or var
    unit = (catalog_entry or {}).get("unit") or ""
    return {
        "plain_name": full_name,
        "unit_label": unit if unit and unit != "binary" else "measured units",
        "unit_short": unit if unit and unit != "binary" else "",
        "what_it_is": f"{full_name.lower()} recorded in the ICU patient chart",
        "low_ref": None,
        "high_ref": None,
        **DEFAULT_OTHER_SPEC,
        "jump_tol": None,
        "stable_tol": None,
    }


def _fmt_num(val: Optional[float], unit_short: str = "", include_unit: bool = True) -> str:
    if val is None or not np.isfinite(float(val)):
        return "not recorded"
    v = float(val)
    num_str = f"{v:.0f}" if abs(v) >= 20 and abs(v - round(v)) < 0.05 else f"{v:.1f}"
    if include_unit and unit_short:
        return f"{num_str} {unit_short}"
    return num_str


# ---------------------------------------------------------------------------
# LAYER 1: Deterministic Data Calculation
# ---------------------------------------------------------------------------
def calculate_variable_facts(
    df_patient: pd.DataFrame,
    var: str,
    trend_entry: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Calculate start/latest/min/max/mean, biggest jump/drop, stable stretches, and reference crossings."""
    hours_col = "Hour" if "Hour" in df_patient.columns else "ICULOS"
    spec = _get_spec(var, trend_entry)

    if var not in df_patient.columns:
        return {
            "variable": var,
            "plain_name": spec["plain_name"],
            "available": False,
            "n_available": 0,
            "n_total": int(len(df_patient)),
            "missing_pct": 100.0,
            "spec": spec,
        }

    sub = df_patient[[hours_col, var]].dropna(subset=[var]).sort_values(hours_col)
    n_total = int(len(df_patient))
    n_avail = int(len(sub))
    missing_pct = round(100.0 * (n_total - n_avail) / n_total, 1) if n_total else 100.0

    if n_avail == 0:
        return {
            "variable": var,
            "plain_name": spec["plain_name"],
            "available": False,
            "n_available": 0,
            "n_total": n_total,
            "missing_pct": missing_pct,
            "spec": spec,
        }

    hrs = sub[hours_col].to_numpy(dtype=int)
    vals = sub[var].to_numpy(dtype=float)

    start_val, start_hr = float(vals[0]), int(hrs[0])
    latest_val, latest_hr = float(vals[-1]), int(hrs[-1])
    min_idx, max_idx = int(np.argmin(vals)), int(np.argmax(vals))
    min_val, min_hr = float(vals[min_idx]), int(hrs[min_idx])
    max_val, max_hr = float(vals[max_idx]), int(hrs[max_idx])
    mean_val = float(np.mean(vals))
    std_val = float(np.std(vals, ddof=1)) if n_avail > 1 else 0.0
    net_change = latest_val - start_val
    span_range = max_val - min_val

    stable_tol = spec.get("stable_tol")
    if stable_tol is None:
        stable_tol = max(0.05, 0.25 * max(std_val, abs(mean_val) * 0.05))
    jump_tol = spec.get("jump_tol")
    if jump_tol is None:
        jump_tol = max(0.1, 2.0 * stable_tol)

    max_inc = 0.0
    inc_from_hr, inc_to_hr = start_hr, start_hr
    max_dec = 0.0
    dec_from_hr, dec_to_hr = start_hr, start_hr
    biggest_step_abs = 0.0
    important_hr = max_hr
    important_desc = ""

    if n_avail > 1:
        diffs = np.diff(vals)
        inc_i = int(np.argmax(diffs))
        dec_i = int(np.argmin(diffs))
        if diffs[inc_i] > 0:
            max_inc = float(diffs[inc_i])
            inc_from_hr, inc_to_hr = int(hrs[inc_i]), int(hrs[inc_i + 1])
        if diffs[dec_i] < 0:
            max_dec = float(diffs[dec_i])
            dec_from_hr, dec_to_hr = int(hrs[dec_i]), int(hrs[dec_i + 1])

        abs_i = int(np.argmax(np.abs(diffs)))
        biggest_step_abs = float(abs(diffs[abs_i]))
        if biggest_step_abs >= abs(net_change) * 0.35 or biggest_step_abs >= jump_tol:
            important_hr = int(hrs[abs_i + 1])
            step_dir = "rose" if diffs[abs_i] > 0 else "dropped"
            important_desc = (
                f"the steepest shift happened around ICU Hour {important_hr}, "
                f"when it {step_dir} from {_fmt_num(vals[abs_i], spec['unit_short'])} (Hour {hrs[abs_i]}) "
                f"to {_fmt_num(vals[abs_i + 1], spec['unit_short'])}"
            )
        else:
            important_hr = max_hr if abs(max_val - start_val) >= abs(min_val - start_val) else min_hr
            peak_val = max_val if important_hr == max_hr else min_val
            important_desc = (
                f"it reached its most notable point at ICU Hour {important_hr} "
                f"({_fmt_num(peak_val, spec['unit_short'])})"
            )

        # Behavior pattern classification: increased / decreased / fluctuated / relatively stable
        if net_change > stable_tol and abs(net_change) >= 0.45 * span_range:
            pattern = "increased"
        elif net_change < -stable_tol and abs(net_change) >= 0.45 * span_range:
            pattern = "decreased"
        elif span_range > stable_tol * 2.0 or biggest_step_abs >= jump_tol:
            pattern = "fluctuated"
        else:
            pattern = "remained relatively stable"

        # Longest consecutive stretch with small hour-to-hour steps
        best_len, best_start, best_end = 1, int(hrs[0]), int(hrs[0])
        cur_start_i = 0
        for idx_d, dval in enumerate(diffs):
            if abs(dval) > stable_tol:
                seg_len = idx_d - cur_start_i + 1
                if seg_len > best_len:
                    best_len, best_start, best_end = seg_len, int(hrs[cur_start_i]), int(hrs[idx_d])
                cur_start_i = idx_d + 1
        if (len(hrs) - cur_start_i) > best_len:
            best_len, best_start, best_end = len(hrs) - cur_start_i, int(hrs[cur_start_i]), int(hrs[-1])
        stable_span = (
            f"Hours {best_start} to {best_end} ({best_len} consecutive readings)"
            if best_len >= 3
            else None
        )
    else:
        pattern = "only recorded once"
        important_hr = start_hr
        important_desc = f"measured once at ICU Hour {start_hr} ({_fmt_num(start_val, spec['unit_short'])})"
        stable_span = None

    # Clinical reference threshold checks (unit-checked!)
    low_ref = spec.get("low_ref")
    high_ref = spec.get("high_ref")
    crossed_high_hr: Optional[int] = None
    crossed_low_hr: Optional[int] = None
    ref_summary = "No specific single cutoff applied for this measurement."

    if low_ref is not None and high_ref is not None:
        above_mask = vals > high_ref
        below_mask = vals < low_ref
        if above_mask.any():
            crossed_high_hr = int(hrs[np.where(above_mask)[0][0]])
        if below_mask.any():
            crossed_low_hr = int(hrs[np.where(below_mask)[0][0]])

        us = spec["unit_short"]
        if crossed_high_hr is not None and crossed_low_hr is not None:
            ref_summary = (
                f"Values moved both above {_fmt_num(high_ref, us)} (first at Hour {crossed_high_hr}) "
                f"and below {_fmt_num(low_ref, us)} (first at Hour {crossed_low_hr})."
            )
        elif crossed_high_hr is not None:
            ref_summary = (
                f"Crossed above the usual {_fmt_num(high_ref, us)} reference level "
                f"(first seen at Hour {crossed_high_hr}; peak {_fmt_num(max_val, us)} at Hour {max_hr})."
            )
        elif crossed_low_hr is not None:
            ref_summary = (
                f"Dropped below the usual {_fmt_num(low_ref, us)} reference level "
                f"(first seen at Hour {crossed_low_hr}; lowest {_fmt_num(min_val, us)} at Hour {min_hr})."
            )
        else:
            ref_summary = (
                f"Stayed within the usual adult reference range of "
                f"{_fmt_num(low_ref, '', False)}–{_fmt_num(high_ref, us)} across all recorded measurements."
            )

    return {
        "variable": var,
        "plain_name": spec["plain_name"],
        "available": True,
        "n_available": n_avail,
        "n_total": n_total,
        "missing_pct": missing_pct,
        "start": start_val,
        "start_hour": start_hr,
        "latest": latest_val,
        "latest_hour": latest_hr,
        "min": min_val,
        "min_hour": min_hr,
        "max": max_val,
        "max_hour": max_hr,
        "mean": mean_val,
        "std": std_val,
        "net_change": net_change,
        "span_range": span_range,
        "pattern": pattern,
        "important_hour": important_hr,
        "important_desc": important_desc,
        "max_increase": max_inc,
        "max_increase_hours": (inc_from_hr, inc_to_hr),
        "max_decrease": max_dec,
        "max_decrease_hours": (dec_from_hr, dec_to_hr),
        "has_sudden_jump": biggest_step_abs >= jump_tol,
        "stable_span": stable_span,
        "crossed_high_hr": crossed_high_hr,
        "crossed_low_hr": crossed_low_hr,
        "ref_summary": ref_summary,
        "spec": spec,
    }


# ---------------------------------------------------------------------------
# LAYER 2 & 3: Plain-Language Generators
# ---------------------------------------------------------------------------
def explain_single_variable(
    df_patient: pd.DataFrame,
    var: str,
    trend_entry: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Return What am I looking at / What happened / Why should I care + Advanced Details for 1 variable."""
    f = calculate_variable_facts(df_patient, var, trend_entry)
    spec = f["spec"]
    pname = f["plain_name"]
    us = spec["unit_short"]
    ulbl = spec["unit_label"]

    what_looking = f"This measurement tracks {pname} ({ulbl}) — {spec['what_it_is']}."

    if not f["available"]:
        what_happened = (
            f"No {pname} measurements were recorded in this patient's ICU chart "
            f"(missing across all {f['n_total']} hours). Missing tests mean we cannot tell from this chart what the patient's {pname.lower()} was."
        )
        why_care = (
            f"In ICU care, some blood tests or measurements are only ordered when doctors suspect a need. "
            f"Because it was not recorded, this measurement alone cannot inform assessment here."
        )
        adv = f"Variable={var} | Available=0/{f['n_total']} (100.0% missing) | Unit={ulbl}"
        return {
            **f,
            "what_am_i_looking_at": what_looking,
            "what_happened": what_happened,
            "why_should_i_care": why_care,
            "advanced_details": adv,
        }

    if f["n_available"] == 1:
        what_happened = (
            f"{pname} was measured once during this stay at ICU Hour {f['start_hour']}, "
            f"showing {_fmt_num(f['start'], us)} ({f['missing_pct']:.1f}% of hours had no measurement). "
            f"{f['ref_summary']}"
        )
    else:
        pat_phrase = {
            "increased": f"started at {_fmt_num(f['start'], us)} (Hour {f['start_hour']}) and increased to {_fmt_num(f['latest'], us)} by Hour {f['latest_hour']}",
            "decreased": f"started at {_fmt_num(f['start'], us)} (Hour {f['start_hour']}) and decreased to {_fmt_num(f['latest'], us)} by Hour {f['latest_hour']}",
            "fluctuated": f"started at {_fmt_num(f['start'], us)} (Hour {f['start_hour']}), fluctuated between {_fmt_num(f['min'], us)} and {_fmt_num(f['max'], us)}, and ended at {_fmt_num(f['latest'], us)} (Hour {f['latest_hour']})",
            "remained relatively stable": f"started at {_fmt_num(f['start'], us)} and remained relatively stable around an average of {_fmt_num(f['mean'], us)} through Hour {f['latest_hour']}",
        }.get(f["pattern"], f"was recorded from Hour {f['start_hour']} to Hour {f['latest_hour']}")

        what_happened = (
            f"Across {f['n_available']} recorded readings (out of {f['n_total']} ICU hours), {pname.lower()} {pat_phrase}. "
            f"Its lowest reading was {_fmt_num(f['min'], us)} (Hour {f['min_hour']}), its highest was {_fmt_num(f['max'], us)} (Hour {f['max_hour']}), "
            f"and {f['important_desc']}. {f['ref_summary']}"
        )
        if f["has_sudden_jump"] and f["max_increase"] >= abs(f["max_decrease"]) and f["max_increase"] > 0:
            what_happened += (
                f" Noticeable jump: rose by +{_fmt_num(f['max_increase'], us)} between Hour {f['max_increase_hours'][0]} and Hour {f['max_increase_hours'][1]}."
            )
        elif f["has_sudden_jump"] and f["max_decrease"] < 0:
            what_happened += (
                f" Noticeable drop: fell by {_fmt_num(f['max_decrease'], us)} between Hour {f['max_decrease_hours'][0]} and Hour {f['max_decrease_hours'][1]}."
            )
        if f["missing_pct"] >= 40.0:
            what_happened += f" Note: {f['missing_pct']:.1f}% of ICU hours did not have a recorded reading."

    # Neutrally interpret why this patient's actual pattern matters
    if f["crossed_high_hr"] is not None and f["crossed_low_hr"] is not None:
        why_care = (
            f"Because readings went both above and below the typical range, doctors pay close attention to both swings alongside other measurements. "
            f"{spec['high_significance']} This measurement alone cannot confirm a condition."
        )
    elif f["crossed_high_hr"] is not None:
        why_care = f"{spec['high_significance']} This measurement alone cannot confirm a condition."
    elif f["crossed_low_hr"] is not None:
        why_care = f"{spec['low_significance']} This measurement alone cannot confirm a condition."
    elif f["pattern"] == "increased":
        why_care = f"{spec['up_meaning']} Doctors always review this change together with the rest of the patient's chart."
    elif f["pattern"] == "decreased":
        why_care = f"{spec['down_meaning']} Doctors always review this change together with the rest of the patient's chart."
    else:
        why_care = f"{spec['stable_significance']} Still, clinicians always look at the full set of vitals and labs together."

    adv = (
        f"{var} ({ulbl}) | Available: {f['n_available']}/{f['n_total']} ({100.0 - f['missing_pct']:.1f}% present) | "
        f"Start={f['start']:.2f} (Hr {f['start_hour']}), Latest={f['latest']:.2f} (Hr {f['latest_hour']}), "
        f"Min={f['min']:.2f} (Hr {f['min_hour']}), Max={f['max']:.2f} (Hr {f['max_hour']}), "
        f"Mean={f['mean']:.2f} ± SD {f['std']:.2f} | Net Δ={f['net_change']:+.2f} | Key change Hr {f['important_hour']}"
    )
    return {
        **f,
        "what_am_i_looking_at": what_looking,
        "what_happened": what_happened,
        "why_should_i_care": why_care,
        "advanced_details": adv,
    }


def explain_all_core_variables(
    df_patient: pd.DataFrame,
    trends_dict: Optional[Dict[str, Any]] = None,
) -> Dict[str, Dict[str, Any]]:
    """Build plain-language explanations for all 13 requested core clinical variables."""
    t_map = trends_dict if trends_dict is not None else compute_variable_trends(df_patient, CORE_13_VARIABLES)
    return {var: explain_single_variable(df_patient, var, t_map.get(var)) for var in CORE_13_VARIABLES}


def explain_probability_graph(
    pred_res: Dict[str, Any],
    curve_info: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Generate 0-100% probability graph explanation with 4 key milestones and chronological narrative."""
    c = curve_info if curve_info is not None else explain_probability_curve(pred_res)
    pred_df: pd.DataFrame = pred_res["predictions_df"].sort_values("Hour").reset_index(drop=True)
    hours = pred_df["Hour"].to_numpy(dtype=int)
    probs = pred_df["PredictedProbability"].to_numpy(dtype=float)

    pid = c["patient_id"]
    n_obs = len(hours)
    h0, h1 = int(hours[0]), int(hours[-1])
    init_p, latest_p = float(probs[0]), float(probs[-1])
    min_idx, max_idx = int(np.argmin(probs)), int(np.argmax(probs))
    min_p, min_hr = float(probs[min_idx]), int(hours[min_idx])
    max_p, max_hr = float(probs[max_idx]), int(hours[max_idx])
    thresh = float(pred_res["threshold"])
    thresh_pct = int(round(thresh * 100))

    what_looking = (
        f"This graph tracks the computer model's hourly sepsis risk estimate for Patient {pid} as a percentage from 0% to 100%. "
        f"The horizontal axis shows ICU Hour ({h0} to {h1}), starting at Hour {h0}. "
        f"The vertical axis shows predicted probability (0%, 20%, 40%, 60%, 80%, 100%). "
        f"The blue line connects each hour's predicted risk, blue dots are below Prediction Threshold ({thresh_pct}%), "
        f"red dots are at or above Prediction Threshold ({thresh_pct}%), the orange dashed line marks the {thresh_pct}% threshold "
        f"(never the patient's prediction itself), and any light red shading marks retrospective Actual SepsisLabel=1 hours from the dataset."
    )

    # Four separate structured values required for What Happened panel
    happened_metrics: List[Tuple[str, str]] = [
        ("Starting Probability", f"{init_p * 100:.1f}% (Hour {h0})"),
        ("Lowest Probability", f"{min_p * 100:.1f}% (Hour {min_hr})"),
        ("Highest Probability", f"{max_p * 100:.1f}% (Hour {max_hr})"),
        ("Final Probability", f"{latest_p * 100:.1f}% (Hour {h1})"),
    ]

    # Chronological timeline of threshold crossings and major probability shifts
    events: List[Tuple[int, str]] = []
    start_state = f"at or above the {thresh_pct}% threshold" if init_p >= thresh else f"below the {thresh_pct}% threshold"
    events.append((h0, f"Hour {h0}: Started at {init_p * 100:.1f}% ({start_state})."))

    if n_obs > 1:
        cross_above_hrs: List[int] = []
        cross_below_hrs: List[int] = []
        diffs = np.diff(probs)
        sig_shifts: List[Tuple[int, float, float, float]] = []

        for idx in range(1, n_obs):
            p_prev, p_cur = float(probs[idx - 1]), float(probs[idx])
            hr_cur = int(hours[idx])
            if p_prev < thresh <= p_cur:
                cross_above_hrs.append(hr_cur)
            elif p_prev >= thresh > p_cur:
                cross_below_hrs.append(hr_cur)
            delta = p_cur - p_prev
            if abs(delta) >= 0.15:
                sig_shifts.append((hr_cur, p_prev, p_cur, delta))

        # Keep up to the 3 largest significant swings + first crossings above/below in chronological order
        milestone_items: List[Tuple[int, str]] = []
        if cross_above_hrs:
            first_up = cross_above_hrs[0]
            p_at = float(probs[np.where(hours == first_up)[0][0]]) * 100.0
            extra_up = f" (and re-crossed above {thresh_pct}% {len(cross_above_hrs) - 1} more time(s), last at Hour {cross_above_hrs[-1]})" if len(cross_above_hrs) > 1 else ""
            milestone_items.append((first_up, f"Hour {first_up}: Crossed ABOVE the {thresh_pct}% prediction threshold to {p_at:.1f}%{extra_up}."))
        if cross_below_hrs:
            first_dn = cross_below_hrs[0]
            p_at = float(probs[np.where(hours == first_dn)[0][0]]) * 100.0
            extra_dn = f" (later crossed below {thresh_pct}% again, last at Hour {cross_below_hrs[-1]})" if len(cross_below_hrs) > 1 else ""
            milestone_items.append((first_dn, f"Hour {first_dn}: Dropped BELOW the {thresh_pct}% prediction threshold to {p_at:.1f}%{extra_dn}."))

        # Add top up to 3 largest single-hour shifts not already at the exact same hour
        used_hrs = {m[0] for m in milestone_items} | {h0, min_hr, max_hr, h1}
        sig_shifts.sort(key=lambda x: abs(x[3]), reverse=True)
        added_shifts = 0
        for hr_s, p0_s, p1_s, d_s in sig_shifts:
            if added_shifts >= 3:
                break
            if hr_s in used_hrs:
                continue
            verb = "jumped" if d_s > 0 else "dropped"
            milestone_items.append((hr_s, f"Hour {hr_s}: Risk {verb} sharply from {p0_s * 100:.1f}% to {p1_s * 100:.1f}% ({d_s * 100:+.1f} percentage points)."))
            used_hrs.add(hr_s)
            added_shifts += 1

        if min_hr not in (h0, h1) and min_hr not in {m[0] for m in milestone_items}:
            milestone_items.append((min_hr, f"Hour {min_hr}: Reached stay lowest predicted risk of {min_p * 100:.1f}%."))
        if max_hr not in (h0, h1) and max_hr not in {m[0] for m in milestone_items}:
            milestone_items.append((max_hr, f"Hour {max_hr}: Reached stay highest predicted risk of {max_p * 100:.1f}%."))

        milestone_items.sort(key=lambda x: x[0])
        events.extend(milestone_items)

        if not cross_above_hrs and not cross_below_hrs:
            stay_msg = (
                f"Across all {n_obs} hours, the predicted risk stayed {'above' if init_p >= thresh else 'below'} the {thresh_pct}% threshold without crossing it."
            )
            events.append((h1, f"Hour {h1}: Ended at {latest_p * 100:.1f}%. {stay_msg}"))
        else:
            events.append((h1, f"Hour {h1}: Final predicted risk in this record was {latest_p * 100:.1f}% ({c['predicted_positive_hours']}/{n_obs} hours >= {thresh_pct}%)."))

    if c["is_sepsis_patient"]:
        label_note = (
            f"Retrospective Dataset Label (separate from model prediction): Actual SepsisLabel became positive (1) at Hour {c['first_sepsis_hour']} "
            f"({c['pos_label_hours']} positive hrs, {c['neg_label_hours']} negative hrs)."
        )
    else:
        label_note = (
            f"Retrospective Dataset Label (separate from model prediction): Non-sepsis record (0 positive SepsisLabel hours across all {n_obs} observations)."
        )

    chronological_text = "\n".join(f"• {txt}" for _, txt in events) + f"\n\n{label_note}"

    why_parts = [
        "When the blue curve rises above the 50% threshold, the model detects vital or lab patterns closer to sepsis cases seen during training; when it drops below, those patterns are weaker.",
        "Always separate model risk percentages from the 50% threshold line and from actual sepsis labels.",
    ]
    cross_hr = c["first_threshold_crossing"]
    if c["is_sepsis_patient"] and cross_hr is None:
        why_parts.append(
            "Caution: Actual SepsisLabel=1 is present in this patient's dataset record, yet the model stayed below 50% (missed alert / false-negative pattern)."
        )
    elif (not c["is_sepsis_patient"]) and cross_hr is not None:
        why_parts.append(
            "Caution: Predicted risk crossed above 50%, even though actual SepsisLabel remained 0 (false-alarm pattern). High risk scores do not confirm sepsis."
        )
    else:
        why_parts.append(
            "This prediction score is a research decision-support indicator only — not a medical diagnosis or measure of illness severity."
        )

    return {
        "what_am_i_looking_at": what_looking,
        "what_happened_metrics": happened_metrics,
        "what_happened": chronological_text,
        "why_does_it_matter": " ".join(why_parts),
        "advanced_details": c["narrative"] + "\n" + c["legend_guide"],
    }


def explain_clinical_trends_panel(
    df_patient: pd.DataFrame,
    selected_vars: List[str],
    trends_dict: Dict[str, Any],
) -> Dict[str, Any]:
    """Plain-language summary for Tab 3 stacked clinical trend charts + individual variable breakdown."""
    var_explanations = {v: explain_single_variable(df_patient, v, trends_dict.get(v)) for v in selected_vars}
    names = [var_explanations[v]["plain_name"] for v in selected_vars]
    what_looking = (
        f"You are looking at {len(selected_vars)} stacked graphs tracking {', '.join(names)} over the same ICU hours. "
        f"The horizontal axis at the bottom shows the patient's ICU stay hour by hour. "
        f"Each graph has its own vertical axis on the left with its own everyday unit so measurements with different scales are never mixed misleadingly. "
        f"Any light pink background shading shows hours where the dataset recorded a positive SepsisLabel."
    )

    happened_lines: List[str] = []
    concern_notes: List[str] = []
    adv_lines: List[str] = []

    for v in selected_vars:
        ex = var_explanations[v]
        if not ex["available"]:
            happened_lines.append(f"• {ex['plain_name']}: No readings were recorded in this patient's stay.")
            adv_lines.append(ex["advanced_details"])
            continue
        line = f"• {ex['plain_name']} ({ex['spec']['unit_label']}): {ex['what_happened']}"
        if ex.get("stable_span"):
            line += f" Most steady period: {ex['stable_span']}."
        happened_lines.append(line)
        if ex.get("crossed_high_hr") is not None or ex.get("crossed_low_hr") is not None or ex.get("has_sudden_jump"):
            concern_notes.append(f"{ex['plain_name']}: {ex['why_should_i_care']}")
        adv_lines.append(ex["advanced_details"])

    if not concern_notes:
        why_matters = (
            "Looking at multiple measurements side by side helps you see whether changes happen together—for example, "
            "whether heart rate rises at the same time blood pressure drops or fever begins. In the selected variables, readings stayed near usual ranges or shifted gradually."
        )
    else:
        why_matters = (
            "Viewing these measurements together shows how different body systems responded at the same hours. "
            + " ".join(concern_notes[:3])
        )

    return {
        "what_am_i_looking_at": what_looking,
        "what_happened": "\n".join(happened_lines),
        "why_does_it_matter": why_matters,
        "per_variable": var_explanations,
        "advanced_details": "\n".join(adv_lines),
    }


def _describe_segment(seg_df: pd.DataFrame, label: str, hours_col: str = "Hour") -> str:
    if seg_df.empty:
        return f"{label}: No hours available."
    h_start, h_end = int(seg_df[hours_col].iloc[0]), int(seg_df[hours_col].iloc[-1])
    clauses: List[str] = []
    for var, noun, unit in (
        ("HR", "heartbeat", "bpm"),
        ("Resp", "breathing rate", "breaths/min"),
        ("O2Sat", "blood oxygen", "%"),
        ("MAP", "average blood pressure (MAP)", "mmHg"),
        ("Temp", "temperature", "°C"),
        ("Lactate", "lactate", "mmol/L"),
    ):
        if var not in seg_df.columns:
            continue
        s = seg_df[var].dropna()
        if s.empty:
            continue
        if len(s) == 1:
            clauses.append(f"{noun} was {_fmt_num(float(s.iloc[0]), unit)}")
        else:
            v0, v1 = float(s.iloc[0]), float(s.iloc[-1])
            spec = VARIABLE_PLAIN_SPECS.get(var, {})
            tol = float(spec.get("stable_tol") or 2.0)
            diff = v1 - v0
            if diff > tol:
                clauses.append(f"{noun} rose from {_fmt_num(v0, unit)} to {_fmt_num(v1, unit)}")
            elif diff < -tol:
                clauses.append(f"{noun} fell from {_fmt_num(v0, unit)} to {_fmt_num(v1, unit)}")
            else:
                clauses.append(f"{noun} stayed fairly steady around {_fmt_num(float(s.mean()), unit)}")

    # Variability check across HR/MAP/O2Sat/Resp
    varied_names = []
    for var, noun in (("HR", "heartbeat"), ("MAP", "blood pressure"), ("O2Sat", "oxygen"), ("Resp", "breathing")):
        if var in seg_df.columns and seg_df[var].dropna().shape[0] >= 2:
            s = seg_df[var].dropna()
            tol = float(VARIABLE_PLAIN_SPECS[var]["stable_tol"])
            if float(s.std(ddof=1)) > tol * 1.3:
                varied_names.append(noun)
    stab_note = (
        f"Readings fluctuated noticeably in {', '.join(varied_names)}."
        if varied_names
        else "Measured vitals were relatively steady during this part of the window."
    )
    body = "; ".join(clauses) if clauses else "No core vitals were recorded in these hours."
    return f"{label} (Hours {h_start}–{h_end}): {body}. {stab_note}"


def explain_12hour_plain(
    pred_res: Dict[str, Any],
    window_12h: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Divide a 12-hour observed window into Earlier / Middle / Latest periods in plain English."""
    w = window_12h if window_12h is not None else analyze_12hour_window(pred_res, "last_12")
    df_win: pd.DataFrame = w["table_df"]
    start_hr, end_hr = w["start_hour"], w["end_hour"]
    n_hrs = len(df_win)

    what_looking = (
        f"These three side-by-side charts zoom into a {n_hrs}-hour window of past ICU observations (Hours {start_hr} to {end_hr}). "
        f"Left chart: the model's sepsis risk score (blue line) vs the alert threshold (dashed orange line). "
        f"Middle chart: Heart Rate in beats per minute. Right chart: Mean Arterial Blood Pressure in mmHg. "
        f"Notice: this reviews what already happened during those recorded hours — it is not a forecast of the next 12 future hours."
    )

    # Split into Earlier / Middle / Latest thirds cleanly without inventing missing hours
    if n_hrs >= 6:
        idx_splits = np.array_split(np.arange(n_hrs), 3)
        early_df = df_win.iloc[idx_splits[0]]
        mid_df = df_win.iloc[idx_splits[1]]
        late_df = df_win.iloc[idx_splits[2]]
        periods_text = "\n".join([
            "• " + _describe_segment(early_df, "Earlier observations"),
            "• " + _describe_segment(mid_df, "Middle observations"),
            "• " + _describe_segment(late_df, "Latest observations"),
        ])
    elif n_hrs >= 2:
        half = n_hrs // 2
        periods_text = "\n".join([
            "• " + _describe_segment(df_win.iloc[:half], "Earlier observations"),
            "• " + _describe_segment(df_win.iloc[half:], "Latest observations"),
        ])
    else:
        periods_text = "• " + _describe_segment(df_win, "Observed window")

    # Summary of what changed across the 12 hours
    change_bits = []
    if w["increasing_variables"]:
        change_bits.append("Increased: " + ", ".join(w["increasing_variables"]))
    if w["decreasing_variables"]:
        change_bits.append("Decreased: " + ", ".join(w["decreasing_variables"]))
    if w["fluctuating_variables"]:
        change_bits.append("Swung up/down noticeably: " + ", ".join(w["fluctuating_variables"]))
    if w["missing_or_sparse_variables"]:
        change_bits.append("Not measured in many hours: " + ", ".join(w["missing_or_sparse_variables"]))

    p0, p1 = w["prob_start"] * 100.0, w["prob_end"] * 100.0
    p_word = {"Increasing": "rose", "Decreasing": "fell", "Relatively Stable": "stayed fairly steady"}.get(w["prob_direction"], "changed")
    what_happened = (
        f"{periods_text}\n\n"
        f"12-Hour Summary: Over Hours {start_hr}–{end_hr}, the model's sepsis risk score {p_word} from {p0:.1f}% to {p1:.1f}%. "
        + (" | ".join(change_bits) + "." if change_bits else "Most recorded measurements stayed fairly steady without sharp shifts.")
    )

    why_matters = (
        "Looking at a focused 12-hour stretch shows whether a patient was stabilizing, fluctuating, or drifting toward abnormal readings right before or during a concerning period. "
        "Remember: hours with missing measurements are left blank rather than guessed, and this view examines past ICU hours rather than predicting the next 12 hours ahead."
    )

    return {
        "what_am_i_looking_at": what_looking,
        "what_happened": what_happened,
        "why_does_it_matter": why_matters,
        "periods_text": periods_text,
        "advanced_details": w["narrative"],
    }


def explain_comparison_plain(comp_res: Dict[str, Any]) -> Dict[str, Any]:
    """Generate plain-English explanations (Patient 1 / Patient 2 / Main difference / Understand) for Tab 2."""
    p1_res = comp_res["patient1"]["pred"]
    p2_res = comp_res["patient2"]["pred"]
    p1_id, p2_id = p1_res["patient_id"], p2_res["patient_id"]
    df1, df2 = p1_res["patient_df"], p2_res["patient_df"]
    c1, c2 = comp_res["patient1"]["curve"], comp_res["patient2"]["curve"]
    aligned = comp_res["aligned"]
    w_len = len(aligned["common_hours"])
    a1, a2 = aligned["df1_aligned"], aligned["df2_aligned"]
    cohort_mode = comp_res["cohort_mode"]

    p1_sep = c1["is_sepsis_patient"]
    p2_sep = c2["is_sepsis_patient"]

    def _p_status(c: Dict[str, Any]) -> str:
        if c["is_sepsis_patient"]:
            return f"had sepsis-positive labels ({c['pos_label_hours']} out of {c['total_observations']} hrs, starting at Hour {c['first_sepsis_hour']})"
        return f"did NOT have sepsis-positive labels (0 out of {c['total_observations']} hrs)"

    # Overview plain comparison card
    if p1_sep and p2_sep:
        sep_note = (
            f"Both Patient {p1_id} and Patient {p2_id} have sepsis labels in the dataset, yet two patients with sepsis do not behave identically. "
            f"Even if one patient received a higher XGBoost probability score ({p1_id} peaked at {c1['max_probability']*100:.1f}% vs {p2_id} at {c2['max_probability']*100:.1f}%), "
            f"a higher model score does NOT automatically mean that patient was clinically sicker — doctors always look directly at the actual body readings."
        )
    elif p1_sep != p2_sep:
        sep_pid = p1_id if p1_sep else p2_id
        non_pid = p2_id if p1_sep else p1_id
        sep_note = (
            f"Patient {sep_pid} had sepsis labels in their ICU record while Patient {non_pid} did not. "
            f"Comparing them side by side highlights which actual measurements differed and whether the model separated them clearly — "
            f"while remembering that no single vital sign or lab test alone confirms or rules out sepsis."
        )
    else:
        sep_note = (
            f"Neither patient had sepsis-positive labels in the dataset, allowing you to compare how two non-sepsis ICU stays differed in vitals and model scores."
        )

    overview_card = {
        "patient_1": f"Patient {p1_id} ({p1_res['dataset']}, {c1['total_observations']} ICU hrs): {_p_status(c1)}. Model score averaged {c1['mean_probability']*100:.1f}% and peaked at {c1['max_probability']*100:.1f}%.",
        "patient_2": f"Patient {p2_id} ({p2_res['dataset']}, {c2['total_observations']} ICU hrs): {_p_status(c2)}. Model score averaged {c2['mean_probability']*100:.1f}% and peaked at {c2['max_probability']*100:.1f}%.",
        "main_difference": f"Compared over {w_len} aligned hours ({aligned['method']}). {comp_res['findings'][1] if len(comp_res['findings']) > 1 else ''}",
        "what_should_i_understand": sep_note,
    }

    # Build variable-by-variable plain comparison for every available variable
    vars_to_explain = ["PredictedProbability", "HR", "MAP", "O2Sat", "Resp", "Lactate", "SBP", "DBP", "Temp", "WBC", "Creatinine", "BUN", "Platelets", "Glucose"]
    var_cards: Dict[str, Dict[str, str]] = {}

    for var in vars_to_explain:
        if var == "PredictedProbability":
            vname = "Model Sepsis Risk Estimate"
            us = "%"
            s1 = p1_res["predictions_df"]["PredictedProbability"].astype(float) * 100.0
            s2 = p2_res["predictions_df"]["PredictedProbability"].astype(float) * 100.0
            av1 = a1["PredictedProbability"].astype(float) * 100.0 if w_len > 0 else pd.Series(dtype=float)
            av2 = a2["PredictedProbability"].astype(float) * 100.0 if w_len > 0 else pd.Series(dtype=float)
            f1 = {"start": float(s1.iloc[0]), "latest": float(s1.iloc[-1]), "mean": float(s1.mean()), "min": float(s1.min()), "max": float(s1.max()), "net_change": float(s1.iloc[-1] - s1.iloc[0]), "has_sudden_jump": bool(len(s1) > 1 and np.max(np.abs(np.diff(s1))) >= 15.0)}
            f2 = {"start": float(s2.iloc[0]), "latest": float(s2.iloc[-1]), "mean": float(s2.mean()), "min": float(s2.min()), "max": float(s2.max()), "net_change": float(s2.iloc[-1] - s2.iloc[0]), "has_sudden_jump": bool(len(s2) > 1 and np.max(np.abs(np.diff(s2))) >= 15.0)}
            av_mask = av1.notna() & av2.notna() if w_len > 0 else pd.Series(dtype=bool)
            paired_hrs = aligned["common_hours"] if w_len > 0 else []
            diffs_aligned = (av1 - av2).to_numpy() if len(av1) == len(av2) and len(av1) > 0 else np.array([])
            tol = 5.0
        else:
            spec = VARIABLE_PLAIN_SPECS.get(var, {})
            vname = spec.get("plain_name", var)
            us = spec.get("unit_short", "")
            f1 = calculate_variable_facts(df1, var)
            f2 = calculate_variable_facts(df2, var)
            if not f1["available"] and not f2["available"]:
                var_cards[var] = {
                    "variable": var,
                    "title": vname,
                    "patient_1": f"Patient {p1_id}: Not measured in this ICU stay.",
                    "patient_2": f"Patient {p2_id}: Not measured in this ICU stay.",
                    "main_difference": f"{vname} was unavailable for both patients, so they cannot be compared on this test.",
                    "what_should_i_understand": "Missing lab tests in ICU records usually mean the test was not ordered during those hours and do not indicate whether values were normal or abnormal.",
                }
                continue
            if not f1["available"] or not f2["available"]:
                have_pid = p1_id if f1["available"] else p2_id
                miss_pid = p2_id if f1["available"] else p1_id
                have_f = f1 if f1["available"] else f2
                var_cards[var] = {
                    "variable": var,
                    "title": vname,
                    "patient_1": f"Patient {p1_id}: " + (f"Averaged {_fmt_num(f1['mean'], us)} (range {_fmt_num(f1['min'], us)} to {_fmt_num(f1['max'], us)}, {f1['n_available']} readings)." if f1["available"] else "No measurements recorded."),
                    "patient_2": f"Patient {p2_id}: " + (f"Averaged {_fmt_num(f2['mean'], us)} (range {_fmt_num(f2['min'], us)} to {_fmt_num(f2['max'], us)}, {f2['n_available']} readings)." if f2["available"] else "No measurements recorded."),
                    "main_difference": f"{vname} was measured in {have_pid} ({have_f['n_available']} times), while {miss_pid} had no recorded readings.",
                    "what_should_i_understand": f"Because {miss_pid} lacks {vname} readings, no side-by-side trend comparison is possible for this specific measurement.",
                }
                continue

            tol = float(spec.get("stable_tol") or 2.0)
            if w_len > 0 and var in a1.columns and var in a2.columns:
                mask = (a1[var].notna() & a2[var].notna()).to_numpy()
                paired_hrs = [aligned["common_hours"][idx] for idx in range(w_len) if mask[idx]]
                diffs_aligned = (a1.loc[mask, var].to_numpy(dtype=float) - a2.loc[mask, var].to_numpy(dtype=float)) if mask.any() else np.array([])
            else:
                paired_hrs, diffs_aligned = [], np.array([])

        # Noticeable divergence timing in aligned timeline
        notice_note = ""
        if len(diffs_aligned) >= 2:
            gap_tol = max(tol * 1.5, 0.05)
            div_idx = np.where(np.abs(diffs_aligned) > gap_tol)[0]
            if len(div_idx) > 0:
                notice_note = f" The difference became noticeable around aligned hour {paired_hrs[int(div_idx[0])]}."

        higher_id = p1_id if f1["mean"] >= f2["mean"] else p2_id
        lower_id = p2_id if higher_id == p1_id else p1_id
        mean_diff = abs(f1["mean"] - f2["mean"])

        # Largest increase / decrease across stay
        chg1, chg2 = f1["net_change"], f2["net_change"]
        inc_txt = ""
        if chg1 > tol or chg2 > tol:
            bigger_inc = p1_id if chg1 >= chg2 else p2_id
            bigger_val = max(chg1, chg2)
            if bigger_val > tol:
                inc_txt = f" Patient {bigger_inc} saw the larger overall increase (+{_fmt_num(bigger_val, us)})."
        dec_txt = ""
        if chg1 < -tol or chg2 < -tol:
            bigger_dec = p1_id if chg1 <= chg2 else p2_id
            bigger_dval = min(chg1, chg2)
            if bigger_dval < -tol:
                dec_txt = f" Patient {bigger_dec} had the larger overall drop ({_fmt_num(bigger_dval, us)})."

        # Similarity & sudden change notes
        if mean_diff <= tol:
            diff_headline = f"Both patients stayed fairly close on average in {vname.lower()} ({_fmt_num(f1['mean'], us)} vs {_fmt_num(f2['mean'], us)})."
        else:
            diff_headline = (
                f"Patient {higher_id} had higher {vname.lower()} overall (average {_fmt_num(max(f1['mean'], f2['mean']), us)}) "
                f"compared with Patient {lower_id} (average {_fmt_num(min(f1['mean'], f2['mean']), us)}).{notice_note}"
            )

        jump_notes = []
        if f1["has_sudden_jump"]:
            jump_notes.append(f"Patient {p1_id} had sudden shifts")
        if f2["has_sudden_jump"]:
            jump_notes.append(f"Patient {p2_id} had sudden shifts")
        jump_str = (" Sudden swings: " + " and ".join(jump_notes) + ".") if jump_notes else ""

        p1_str = f"Patient {p1_id}: Started at {_fmt_num(f1['start'], us)}, averaged {_fmt_num(f1['mean'], us)} (low {_fmt_num(f1['min'], us)} to high {_fmt_num(f1['max'], us)}), ended at {_fmt_num(f1['latest'], us)}."
        p2_str = f"Patient {p2_id}: Started at {_fmt_num(f2['start'], us)}, averaged {_fmt_num(f2['mean'], us)} (low {_fmt_num(f2['min'], us)} to high {_fmt_num(f2['max'], us)}), ended at {_fmt_num(f2['latest'], us)}."

        if var == "PredictedProbability":
            understand = (
                f"Model scores reflect how closely each hour's measurements matched patterns learned during training. "
                + ("Even with sepsis labels in both records, two patients can show distinct score curves." if (p1_sep and p2_sep) else "These scores are a risk guide, not a diagnosis.")
            )
        else:
            sim_phrase = "similar average levels" if mean_diff <= tol else "distinct patterns"
            understand = (
                f"The two patients showed {sim_phrase} in {vname.lower()}"
                + (" despite both having sepsis labels." if (p1_sep and p2_sep) else ".")
                + " Clinicians review these differences alongside blood pressure, breathing, oxygen, and lab tests."
            )

        var_cards[var] = {
            "variable": var,
            "title": vname,
            "patient_1": p1_str,
            "patient_2": p2_str,
            "main_difference": diff_headline + inc_txt + dec_txt + jump_str,
            "what_should_i_understand": understand,
        }

    # Build grouped cards matching the 3 comparison chart sub-tabs!
    def _group_panel(v_keys: List[str], label: str) -> Dict[str, str]:
        p1_l, p2_l, md_l, un_l = [], [], [], []
        for vk in v_keys:
            vc = var_cards.get(vk)
            if not vc:
                continue
            p1_l.append(f"• {vc['title']}: {vc['patient_1']}")
            p2_l.append(f"• {vc['title']}: {vc['patient_2']}")
            md_l.append(f"• {vc['title']}: {vc['main_difference']}")
            un_l.append(f"• {vc['title']}: {vc['what_should_i_understand']}")
        return {
            "patient_1": "\n".join(p1_l),
            "patient_2": "\n".join(p2_l),
            "main_difference": "\n".join(md_l),
            "what_should_i_understand": "\n".join(un_l) + f"\n(Aligned view: {aligned['method']} across {w_len} hours.)",
            "advanced_details": "\n".join(comp_res["findings"]),
        }

    # Chart 3 (SHAP & Organ systems comparison) plain card
    s1_top = comp_res["patient1"]["shap"]["ranking_df"].head(3) if comp_res["patient1"].get("shap") else pd.DataFrame()
    s2_top = comp_res["patient2"]["shap"]["ranking_df"].head(3) if comp_res["patient2"].get("shap") else pd.DataFrame()
    s1_names = [VARIABLE_PLAIN_SPECS.get(str(f).replace("_isna", ""), {}).get("plain_name", str(f)) for f in s1_top.get("feature", [])]
    s2_names = [VARIABLE_PLAIN_SPECS.get(str(f).replace("_isna", ""), {}).get("plain_name", str(f)) for f in s2_top.get("feature", [])]

    org1_top = comp_res["patient1"]["organs"].get("strongest_signal_system") or "None"
    org2_top = comp_res["patient2"]["organs"].get("strongest_signal_system") or "None"

    chart_xai_card = {
        "patient_1": f"Patient {p1_id}: Model was influenced most by {', '.join(s1_names) or 'N/A'}. Strongest body-system measurement shift: {org1_top}.",
        "patient_2": f"Patient {p2_id}: Model was influenced most by {', '.join(s2_names) or 'N/A'}. Strongest body-system measurement shift: {org2_top}.",
        "main_difference": (
            f"The two stays had different strongest drivers: {p1_id}'s strongest system signal was {org1_top}, "
            f"whereas {p2_id}'s was {org2_top}."
            if org1_top != org2_top
            else f"Both stays had their strongest measurement deviation in the same system ({org1_top}), even if individual measurements differed."
        ),
        "what_should_i_understand": (
            "These bars show what caught the computer model's attention (left) and how strongly each group of body measurements shifted from average ICU patients (right). "
            "They are research explanations, not confirmed diagnoses of organ failure."
        ),
        "advanced_details": "\n".join([
            f"Cohort Mode: {cohort_mode}",
            comp_res["similarity_math_note"],
            "Most Similar: " + (", ".join(comp_res["most_similar_variables"]) or "N/A"),
            "Most Different: " + (", ".join(comp_res["most_different_variables"]) or "N/A"),
        ]),
    }

    # Narrative overview of all available variables
    extra_lines = [
        f"• {vc['title']}: {vc['main_difference']} ({vc['what_should_i_understand']})"
        for vk, vc in var_cards.items()
    ]

    return {
        "overview_card": {
            **overview_card,
            "advanced_details": "\n".join([comp_res["similarity_math_note"], *comp_res["findings"]]),
        },
        "variable_cards": var_cards,
        "chart_prob_hr_map_card": _group_panel(["PredictedProbability", "HR", "MAP"], "Probability, HR & MAP"),
        "chart_o2_resp_lac_card": _group_panel(["O2Sat", "Resp", "Lactate"], "O2Sat, Resp & Lactate"),
        "chart_shap_org_card": chart_xai_card,
        "all_variables_narrative": "\n".join(extra_lines),
    }


def _human_feature_label(feat: str) -> str:
    if feat.endswith("_isna"):
        base = feat[:-5]
        pname = VARIABLE_PLAIN_SPECS.get(base, {}).get("plain_name", base)
        return f"whether {pname} was unmeasured at that hour"
    if feat == "ICULOS":
        return "time spent in the ICU (ICU hour)"
    if feat == "HospAdmTime":
        return "time between hospital admission and ICU arrival"
    if feat == "Age":
        return "patient age"
    if feat == "Gender":
        return "patient sex"
    if feat in VARIABLE_PLAIN_SPECS:
        return VARIABLE_PLAIN_SPECS[feat]["plain_name"]
    return feat


def explain_shap_plain(
    pred_res: Dict[str, Any],
    patient_shap: Optional[Dict[str, Any]],
    population_shap: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Translate SHAP feature attributions into everyday English while separating prediction from diagnosis."""
    pid = pred_res["patient_id"]
    what_looking = (
        f"Left chart: Shows why the computer model gave Patient {pid} its sepsis score at a single chosen hour. "
        f"Red bars point right and show measurements that pushed the model's score UP; blue bars point left and show measurements that pulled the score DOWN. "
        f"Right chart: Shows which measurements mattered most across a sample of training ICU patients overall (blue dots = lower values, red dots = higher values)."
    )

    if patient_shap is None or patient_shap.get("ranking_df") is None or patient_shap["ranking_df"].empty:
        return {
            "what_am_i_looking_at": what_looking,
            "what_happened": "Waiting for SHAP explanation calculation to finish for this patient.",
            "why_does_it_matter": "Once calculated, this section lists the exact measurements that pushed the model's risk estimate higher or lower.",
            "advanced_details": "Pending calculation.",
        }

    hr = int(patient_shap["selected_hour"])
    hr_prob = float(patient_shap["selected_hour_probability"])
    rdf = patient_shap["ranking_df"].copy()

    # Use actual hour_shap signs strictly from SHAP matrix
    up_rows = rdf[rdf["hour_shap"] > 0.01].sort_values("hour_shap", ascending=False).head(4)
    down_rows = rdf[rdf["hour_shap"] < -0.01].sort_values("hour_shap", ascending=True).head(3)

    def _fmt_contrib_list(sub_df: pd.DataFrame) -> str:
        items = []
        for r in sub_df.itertuples(index=False):
            lbl = _human_feature_label(str(r.feature))
            val = str(r.patient_value_at_hour)
            if val == "Imputed (unobserved at hr)":
                items.append(f"{lbl} (not measured at Hour {hr}, filled from patient history/baseline)")
            elif val in ("Missing",):
                items.append(f"{lbl}")
            else:
                items.append(f"{lbl} (reading: {val})")
        return ", ".join(items)

    up_txt = _fmt_contrib_list(up_rows)
    down_txt = _fmt_contrib_list(down_rows)

    happened_parts = [
        f"At ICU Hour {hr}, the model gave Patient {pid} a predicted sepsis risk score of {hr_prob * 100:.1f}%."
    ]
    if up_txt:
        happened_parts.append(f"What pushed the model's score HIGHER: mainly {up_txt}.")
    else:
        happened_parts.append("No individual measurement strongly pushed the score higher at this hour.")
    if down_txt:
        happened_parts.append(f"What pulled the model's score LOWER: mainly {down_txt}.")

    # Explicitly separate Model Prediction vs Observed Readings vs Actual SepsisLabel
    pred_df = pred_res["predictions_df"]
    act_row = pred_df.loc[pred_df["Hour"] == hr, "ActualSepsisLabel"] if "ActualSepsisLabel" in pred_df.columns else pd.Series(dtype=int)
    act_note = ""
    if not act_row.empty:
        act_v = int(act_row.iloc[0])
        act_note = (
            f" Dataset label at Hour {hr}: {'Positive (SepsisLabel=1)' if act_v == 1 else 'Negative (SepsisLabel=0)'}."
        )

    if population_shap is not None and not population_shap["ranking_df"].empty:
        pop_top = [_human_feature_label(str(f)) for f in population_shap["ranking_df"].head(4)["feature"]]
        happened_parts.append(f"Across all training ICU patients overall, the model generally relies most on {', '.join(pop_top)}.")

    why_matters = (
        f"Think of these bars as showing what the computer noticed in the chart — NOT what caused sepsis in the body. "
        f"1) Model estimate: {hr_prob * 100:.1f}% risk score at Hour {hr}. "
        f"2) Observed patient data: reflected in the readings listed above (some lab values may be carried forward or imputed when not re-tested at that exact hour). "
        f"3) Recorded label:{act_note or ' None in record.'} A model prediction is never a confirmed medical diagnosis."
    )

    top_adv = "; ".join(
        f"#{r.rank} {r.feature} (hr_shap={r.hour_shap:+.4f}, mean|SHAP|={r.mean_abs_shap:.4f}, val={r.patient_value_at_hour})"
        for r in rdf.head(8).itertuples(index=False)
    )
    adv = f"Method: {patient_shap.get('method')} | Base log-odds={patient_shap.get('base_value', 0.0):+.4f} | Hr {hr} p={hr_prob:.4f}\nTop features: {top_adv}"

    return {
        "what_am_i_looking_at": what_looking,
        "what_happened": " ".join(happened_parts),
        "why_does_it_matter": why_matters,
        "advanced_details": adv,
    }


def explain_organ_systems_plain(
    pred_res: Dict[str, Any],
    organ_summary: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Translate the physiological organ-system analysis into everyday English without diagnosing organ failure."""
    org = organ_summary if organ_summary is not None else analyze_organ_systems(pred_res)
    df_patient = pred_res["patient_df"]
    trends = compute_variable_trends(df_patient, CORE_13_VARIABLES + ["Bilirubin_total", "AST", "HCO3", "pH"])

    def _var_phrase(var: str) -> Optional[str]:
        f = calculate_variable_facts(df_patient, var, trends.get(var))
        if not f["available"]:
            return None
        us = f["spec"]["unit_short"]
        if f["n_available"] == 1:
            return f"{f['plain_name']} was measured once at {_fmt_num(f['start'], us)}"
        return (
            f"{f['plain_name']} {f['pattern']} "
            f"(started {_fmt_num(f['start'], us)}, ended {_fmt_num(f['latest'], us)}, peak {_fmt_num(f['max'], us)})"
        )

    def _group_entry(title: str, var_list: List[str], represents: str, clinical_attention: str, sys_key: str) -> Dict[str, Any]:
        parts = [p for v in var_list if (p := _var_phrase(v)) is not None]
        if not parts:
            summary_txt = f"No measurements were recorded for this group during this ICU stay, so there is not enough information to assess it."
            plain_status = "Not measured in this stay"
            has_data = False
        else:
            summary_txt = ". ".join(parts) + "."
            # Check whether any variable in this group crossed a threshold or had sudden shift
            flagged = []
            for v in var_list:
                f = calculate_variable_facts(df_patient, v, trends.get(v))
                if f["available"] and (f.get("crossed_high_hr") is not None or f.get("crossed_low_hr") is not None):
                    flagged.append(f["plain_name"])
            if flagged:
                plain_status = f"Outside typical range in: {', '.join(flagged)}"
            else:
                plain_status = "Measured values stayed close to typical ranges"
            has_data = True

        sys_raw = org.get("systems", {}).get(sys_key, {})
        adv = (
            f"Cohort signal |z|={sys_raw.get('signal_intensity_z', 0.0):.2f} | "
            f"Mean |SHAP|={sys_raw.get('system_shap_abs', 0.0):.4f} | "
            f"Note: {sys_raw.get('limitation_note', '')}"
        )
        return {
            "title": title,
            "sys_key": sys_key,
            "has_data": has_data,
            "plain_status": plain_status,
            "represents": represents,
            "what_changed": summary_txt,
            "why_attention": f"{clinical_attention} Note: These measurements alone cannot confirm organ failure.",
            "advanced_details": adv,
        }

    groups = {
        "Cardiovascular": _group_entry(
            "Heart & Blood Pressure (Cardiovascular System)",
            ["HR", "MAP", "SBP", "DBP"],
            "These measurements check how fast the heart is beating and whether blood pressure is strong enough to carry blood around the body.",
            "Large drops in blood pressure or fast heartbeats can reduce healthy blood flow to vital organs and are watched closely by ICU staff.",
            "Cardiovascular",
        ),
        "Respiratory": _group_entry(
            "Breathing & Oxygen (Respiratory System)",
            ["Resp", "O2Sat"],
            "These track how fast the patient is breathing and what percentage of oxygen their blood is carrying.",
            "Faster breathing or falling oxygen percentages mean the lungs may be working harder to supply enough oxygen.",
            "Respiratory",
        ),
        "Renal": _group_entry(
            "Kidney-Related Measurements (Renal System)",
            ["Creatinine", "BUN"],
            "Creatinine and BUN are waste products in the blood that healthy kidneys normally filter out.",
            "Rising levels can suggest the kidneys are filtering more slowly due to illness stress, low blood pressure, or dehydration.",
            "Renal",
        ),
        "Inflammatory / Immune": _group_entry(
            "Blood, Fever & Infection-Related Measurements",
            ["WBC", "Temp", "Platelets"],
            "White blood cells, temperature, and platelets reflect how the body's immune system and blood clotting cells are responding.",
            "Fevers, high or very low white blood cells, or falling platelets often occur when the body is fighting a serious infection or inflammation.",
            "Inflammatory / Immune",
        ),
        "Metabolic / Tissue Perfusion": _group_entry(
            "Metabolic & Tissue Energy Measurements",
            ["Lactate", "Glucose"],
            "Lactate shows whether body tissues are getting enough oxygen, while blood sugar shows fuel available during illness stress.",
            "High lactate or sharp blood sugar swings can show the body is under heavy physical stress and may require medical attention.",
            "Metabolic / Tissue Perfusion",
        ),
        "Hepatic": _group_entry(
            "Liver-Related Measurements (Hepatic System)",
            ["Bilirubin_total", "AST"],
            "Bilirubin and liver enzymes are lab tests that help doctors check how the liver is handling waste and stress.",
            "If elevated, doctors check whether illness stress or low blood flow is affecting the liver.",
            "Hepatic",
        ),
    }

    strongest = org.get("strongest_signal_system")
    strongest_plain = groups.get(strongest, {}).get("title", strongest) if strongest else None
    what_looking = (
        "These graphs and cards group the patient's measurements by body system so you can see where changes happened. "
        "Left chart: how much each body system's readings differed from average ICU patients. "
        "Right chart: how heavily the computer model weighted each body system."
    )
    if strongest_plain:
        what_happened = (
            f"The strongest measurement shifts were seen in {strongest_plain}. "
            + " ".join(f"{g['title']}: {g['plain_status']}." for g in groups.values() if g["has_data"])
        )
    else:
        what_happened = "Not enough measurements were recorded to identify a clear body-system shift."
    why_matters = (
        "Grouping readings by body system helps show the big picture — for example, whether changes stayed in heart rate/breathing or also appeared in kidney or blood tests. "
        "Important: abnormal readings in one group do NOT prove confirmed organ failure without a doctor's clinical examination."
    )

    return {
        "groups": groups,
        "chart_explanation": {
            "what_am_i_looking_at": what_looking,
            "what_happened": what_happened,
            "why_does_it_matter": why_matters,
            "advanced_details": org.get("strongest_signal_summary", ""),
        },
    }


def generate_plain_summary_report(
    pred_res: Dict[str, Any],
    var_trends: Dict[str, Any],
    curve_info: Optional[Dict[str, Any]] = None,
    window_12h: Optional[Dict[str, Any]] = None,
    patient_shap: Optional[Dict[str, Any]] = None,
    population_shap: Optional[Dict[str, Any]] = None,
    organ_summary: Optional[Dict[str, Any]] = None,
    comparison: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Generate the complete 13-part plain-language patient summary report (Section 10)."""
    c = curve_info if curve_info is not None else explain_probability_curve(pred_res)
    w = window_12h if window_12h is not None else analyze_12hour_window(pred_res, "last_12")
    org = organ_summary if organ_summary is not None else analyze_organ_systems(pred_res, patient_shap)
    df_p = pred_res["patient_df"]

    core = explain_all_core_variables(df_p, var_trends)
    graph_exp = explain_probability_graph(pred_res, c)
    win_exp = explain_12hour_plain(pred_res, w)
    shap_exp = explain_shap_plain(pred_res, patient_shap, population_shap)
    org_exp = explain_organ_systems_plain(pred_res, org)

    pid, ds = c["patient_id"], c["dataset"]
    n_obs = c["total_observations"]

    # Missing-data & key change aggregation across the 13 core measurements
    unmeasured = [ex["plain_name"] for ex in core.values() if not ex["available"]]
    sparse = [f"{ex['plain_name']} (measured {ex['n_available']}/{ex['n_total']} hrs)" for ex in core.values() if ex["available"] and ex["missing_pct"] >= 50.0]
    key_changes = [
        f"• {ex['plain_name']}: {ex['important_desc']} ({ex['ref_summary']})"
        for ex in core.values()
        if ex["available"] and (ex["has_sudden_jump"] or ex["crossed_high_hr"] is not None or ex["crossed_low_hr"] is not None)
    ]

    # Overall clinical trend
    flagged_systems = [g["title"] for g in org_exp["groups"].values() if g["has_data"] and "Outside" in g["plain_status"]]
    if flagged_systems:
        overall_trend = (
            f"During this stay, measurements outside typical reference ranges appeared in: {', '.join(flagged_systems)}. "
            f"See the sections below for exact starting, ending, highest, and lowest readings."
        )
    else:
        overall_trend = "Recorded vital signs and blood tests remained close to usual adult reference ranges during the available hours."

    # Attention items
    attention_items = []
    if c["predicted_positive_hours"] > 0:
        attention_items.append(f"• The model's sepsis risk score crossed above the {int(round(c['threshold']*100))}% alert line at Hour {c['first_threshold_crossing']} ({c['predicted_positive_hours']} hours above line).")
    if c["is_sepsis_patient"]:
        attention_items.append(f"• The historical hospital dataset recorded positive sepsis labels starting at Hour {c['first_sepsis_hour']} ({c['pos_label_hours']} hours).")
    for ex in core.values():
        if ex["available"] and (ex["crossed_high_hr"] is not None or ex["crossed_low_hr"] is not None):
            attention_items.append(f"• {ex['plain_name']}: {ex['ref_summary']}")
    if not attention_items:
        attention_items.append("• Neither the model score nor the tracked measurements crossed typical alert thresholds during recorded hours.")

    other_vars_lines = [
        f"• {core[v]['plain_name']}: {core[v]['what_happened']}"
        for v in ("Temp", "Lactate", "WBC", "Creatinine", "BUN", "Platelets", "Glucose")
    ]

    missing_txt = (
        (f"Not recorded at all during this stay: {', '.join(unmeasured)}. " if unmeasured else "All 13 core variables had at least one measurement. ")
        + (f"Measured only occasionally (sparse): {', '.join(sparse)}. " if sparse else "")
        + "Remember: missing readings do not mean values were normal — they simply were not tested or recorded at those hours."
    )

    comp_txt = ""
    if comparison is not None:
        ce = explain_comparison_plain(comparison)
        comp_txt = f"\n\nCOMPARISON WITH SECOND PATIENT ({comparison['patient2']['pred']['patient_id']}):\n{ce['overview_card']['main_difference']}\n{ce['overview_card']['what_should_i_understand']}"

    sections: List[Tuple[str, str]] = [
        ("1. PATIENT IDENTIFICATION & SOURCE", f"Patient ID: {pid} | Dataset: {ds}."),
        ("2. AVAILABLE ICU OBSERVATIONS", f"This record covers {n_obs} hourly ICU observations from Hour {c['first_hour']} to Hour {c['last_hour']}."),
        ("3. OVERALL CLINICAL TREND", overall_trend),
        ("4. HEART RATE SUMMARY", f"{core['HR']['what_happened']} {core['HR']['why_should_i_care']}"),
        ("5. RESPIRATORY (BREATHING) SUMMARY", f"{core['Resp']['what_happened']} {core['Resp']['why_should_i_care']}"),
        ("6. OXYGEN SATURATION SUMMARY", f"{core['O2Sat']['what_happened']} {core['O2Sat']['why_should_i_care']}"),
        ("7. BLOOD PRESSURE SUMMARY", f"Average Blood Pressure (MAP): {core['MAP']['what_happened']}\nTop Pressure (SBP): {core['SBP']['what_happened']}\nBottom Pressure (DBP): {core['DBP']['what_happened']}"),
        ("8. OTHER AVAILABLE CLINICAL MEASUREMENTS", "\n".join(other_vars_lines)),
        ("9. IMPORTANT CHANGES & WHEN THEY OCCURRED", ("\n".join(key_changes) if key_changes else "No sudden jumps or threshold crossings were detected in the recorded core measurements.") + f"\n\n12-Hour Snapshot:\n{win_exp['what_happened']}"),
        ("10. MODEL PREDICTION SUMMARY", f"{graph_exp['what_happened']} {graph_exp['why_does_it_matter']}{comp_txt}"),
        ("11. MODEL EXPLANATION (IN EVERYDAY ENGLISH)", f"{shap_exp['what_happened']} {shap_exp['why_does_it_matter']}"),
        ("12. MISSING-DATA INFORMATION", missing_txt),
        ("13. OBSERVATIONS THAT MAY REQUIRE CLINICAL REVIEW", "\n".join(attention_items)),
        ("RESEARCH DISCLAIMER", "ESTra is an academic research decision-support prototype, NOT a medical diagnostic tool. Model scores and automated summaries must never replace evaluation by qualified healthcare professionals."),
    ]

    plain_text = "\n\n".join(f"{title}\n{body}" for title, body in sections)
    return {
        "patient_id": pid,
        "dataset": ds,
        "sections": sections,
        "text": plain_text,
        "core_variables": core,
        "graph_explanation": graph_exp,
        "window_12h_explanation": win_exp,
        "shap_explanation": shap_exp,
        "organ_explanation": org_exp,
    }
