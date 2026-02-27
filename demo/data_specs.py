from __future__ import annotations

from typing import Any

from .formatters import compact_number, percent, with_unit

SCENARIO_FIELD_SPECS: dict[str, dict[str, dict[str, Any]]] = {
    "supply_chain": {
        "y": {"label": "Demand", "unit": "units/day", "kind": "unit"},
        "pred": {"label": "Prediction", "unit": "units/day", "kind": "unit"},
        "local_pred": {
            "label": "Local prediction",
            "unit": "units/day",
            "kind": "unit",
        },
        "global_pred": {
            "label": "Global prediction",
            "unit": "units/day",
            "kind": "unit",
        },
        "sigma": {"label": "Disagreement", "unit": "units/day", "kind": "unit"},
        "promo_flag": {"label": "Promo flag", "kind": "int"},
        "lead_time_days": {"label": "Lead time", "unit": "days", "kind": "unit"},
        "region": {"label": "Region", "kind": "text"},
    },
    "sales": {
        "y": {"label": "Revenue", "unit": "EUR", "kind": "currency_compact"},
        "pred": {
            "label": "Forecast revenue",
            "unit": "EUR",
            "kind": "currency_compact",
        },
        "traffic": {"label": "Traffic", "kind": "int"},
        "conversion_rate": {"label": "Conversion rate", "kind": "pct"},
        "refund_rate": {"label": "Refund rate", "kind": "pct"},
        "anomaly_score": {"label": "Anomaly", "kind": "float"},
    },
    "clinical": {
        "confidence": {"label": "Confidence", "kind": "pct"},
        "anomaly_score": {"label": "Deterioration anomaly", "kind": "float"},
        "temp_c": {"label": "Temp", "unit": "°C", "kind": "unit"},
        "hr_bpm": {"label": "Heart rate", "unit": "bpm", "kind": "unit"},
        "rr_bpm": {"label": "Resp rate", "unit": "bpm", "kind": "unit"},
        "spo2_pct": {"label": "SpO2", "kind": "pct_100"},
        "lactate": {"label": "Lactate", "unit": "mmol/L", "kind": "unit"},
    },
    "hr": {
        "risk_score": {"label": "Risk score", "kind": "pct"},
        "confidence": {"label": "Confidence", "kind": "pct"},
        "absence_hours": {"label": "Absence hours", "unit": "h", "kind": "unit"},
        "overtime_hours": {"label": "Overtime", "unit": "h", "kind": "unit"},
        "workload_index": {"label": "Workload index", "kind": "float"},
    },
    "energy": {
        "y": {"label": "Indoor temp", "unit": "°C", "kind": "unit"},
        "pred": {"label": "Forecast indoor temp", "unit": "°C", "kind": "unit"},
        "power_kw": {"label": "Power", "unit": "kW", "kind": "unit"},
        "outdoor_temp": {"label": "Outdoor temp", "unit": "°C", "kind": "unit"},
        "sigma": {"label": "Uncertainty", "unit": "°C", "kind": "unit"},
    },
    "manufacturing": {
        "temperature": {"label": "Temperature", "unit": "°C", "kind": "unit"},
        "vibration": {"label": "Vibration", "kind": "float"},
        "pressure": {"label": "Pressure", "kind": "float"},
        "humidity": {"label": "Humidity", "kind": "pct_100"},
        "defect_prob": {"label": "Defect probability", "kind": "pct"},
        "anomaly_score": {"label": "Anomaly", "kind": "float"},
    },
    "automotive": {
        "speed_kmh": {"label": "Speed", "unit": "km/h", "kind": "unit"},
        "headway_s": {"label": "Headway", "unit": "s", "kind": "unit"},
        "ttc_proxy": {"label": "TTC proxy", "unit": "s", "kind": "unit"},
        "anomaly_score": {"label": "Risk anomaly", "kind": "float"},
    },
}

SCENARIO_AXIS_TITLES: dict[str, dict[str, str]] = {
    "supply_chain": {
        "main": "Demand (units/day)",
        "diag": "Disagreement (units/day)",
    },
    "sales": {
        "main": "Revenue / forecast (€)",
        "diag": "Diagnostics",
    },
    "manufacturing": {
        "main": "Process signal",
        "diag": "Diagnostics",
    },
    "energy": {
        "main": "Temperature (°C)",
        "diag": "Diagnostics",
    },
    "automotive": {
        "main": "Telemetry signal",
        "diag": "Diagnostics",
    },
    "clinical": {
        "main": "Risk / confidence",
        "diag": "Diagnostics",
    },
    "hr": {
        "main": "Risk / confidence",
        "diag": "Diagnostics",
    },
}


def field_label(scenario_key: str, field: str) -> str:
    return SCENARIO_FIELD_SPECS.get(scenario_key, {}).get(field, {}).get("label", field)


def format_field_value(
    scenario_key: str, field: str, value: Any, fallback_formatter
) -> str:
    spec = SCENARIO_FIELD_SPECS.get(scenario_key, {}).get(field, {})
    kind = spec.get("kind")
    unit = spec.get("unit")
    if kind == "pct":
        return percent(value)
    if kind == "pct_100":
        try:
            return f"{float(value):.1f}%"
        except Exception:
            return fallback_formatter(value)
    if kind == "int":
        try:
            return f"{int(round(float(value)))}"
        except Exception:
            return fallback_formatter(value)
    if kind == "currency_compact":
        txt = compact_number(value)
        return "—" if txt == "—" else f"€{txt}"
    if kind == "unit" and unit:
        return with_unit(value, unit)
    if kind == "float":
        txt = compact_number(value, decimals=2)
        return txt
    return fallback_formatter(value)


def axis_title(scenario_key: str, panel: str, default: str | None = None) -> str | None:
    return SCENARIO_AXIS_TITLES.get(scenario_key, {}).get(panel, default)
