import math
import os
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from demo.data_specs import (
    axis_title as scenario_axis_title,
)
from demo.data_specs import (
    field_label as snapshot_field_label,
)
from demo.data_specs import (
    format_field_value as snapshot_field_value,
)
from demo.formatters import percent as fmt_percent
from demo.formatters import with_unit
from demo.session_runtime import (
    add_timeline as _add_timeline,
)
from demo.session_runtime import (
    clear_runtime_issues as _clear_runtime_issues,
)
from demo.session_runtime import (
    init_state as _init_state,
)
from demo.session_runtime import (
    record_runtime_issue as _record_runtime_issue,
)
from demo.session_runtime import (
    record_runtime_note as _record_runtime_note,
)
from demo.session_runtime import (
    runtime_issue_key as _runtime_issue_key_fn,
)
from demo.session_runtime import (
    runtime_issues as _runtime_issues,
)
from demo.session_runtime import (
    timeline_items as _timeline_items,
)
from demo.styles import inject_demo_styles
from demo.tabs import (
    auto_tick as _auto_tick,
)
from demo.tabs import (
    render_diagnostics_tab as _render_diagnostics_tab,
)
from demo.tabs import (
    render_operate_tab as _render_operate_tab,
)
from demo.tabs import (
    render_value_tab as _render_value_tab,
)
from demo.ui_helpers import (
    format_snapshot_value,
    render_bar_chart_card,
    render_line_chart_card,
)

try:
    import altair as alt
except Exception:
    alt = None


# ============================================================
# Local dev bootstrap + flow-ml import diagnostics
# ============================================================
def _bootstrap_local_src() -> bool:
    """Add ./src to sys.path when running the demo from the repo root."""
    repo_root = Path(__file__).resolve().parent
    src_dir = repo_root / "src"
    if not src_dir.is_dir():
        return False
    src_str = str(src_dir)
    if src_str not in sys.path:
        sys.path.insert(0, src_str)
        return True
    return False


_LOCAL_SRC_BOOTSTRAPPED = _bootstrap_local_src()
FLOWML_IMPORT_ERRORS: dict[str, str] = {}


def _record_import_error(key: str, exc: Exception) -> None:
    FLOWML_IMPORT_ERRORS[key] = f"{type(exc).__name__}: {exc}"


try:
    from flow_ml.anomaly import (
        AnomalyEnsemble,
        PredictiveAnomalyDetector,
        ZScoreDetector,
    )
except Exception as exc:
    _record_import_error("anomaly", exc)
    AnomalyEnsemble = PredictiveAnomalyDetector = ZScoreDetector = None

try:
    from flow_ml.base.physics import PhysicsInformedWrapper
except Exception as exc:
    _record_import_error("base.physics", exc)
    PhysicsInformedWrapper = None

try:
    from flow_ml.classification import HoeffdingTreeClassifier
except Exception as exc:
    _record_import_error("classification", exc)
    HoeffdingTreeClassifier = None

try:
    from flow_ml.compose import Pipeline
except Exception as exc:
    _record_import_error("compose", exc)
    Pipeline = None

try:
    from flow_ml.federated.ensemble import FederatedEnsemble
except Exception as exc:
    _record_import_error("federated", exc)
    FederatedEnsemble = None

try:
    from flow_ml.forecasting import BootstrappedRegressor, HoltWinters
except Exception as exc:
    _record_import_error("forecasting", exc)
    BootstrappedRegressor = HoltWinters = None

try:
    from flow_ml.linear import LinearRegression
except Exception as exc:
    _record_import_error("linear", exc)
    LinearRegression = None

try:
    from flow_ml.physics.thermal import NewtonCoolingConstraint
except Exception as exc:
    _record_import_error("physics.thermal", exc)
    NewtonCoolingConstraint = None

try:
    from flow_ml.preprocessing import SelectKBest, StandardScaler
except Exception as exc:
    _record_import_error("preprocessing", exc)
    SelectKBest = StandardScaler = None

try:
    from flow_ml.stats.running import RunningStatistics
except Exception as exc:
    _record_import_error("stats", exc)
    RunningStatistics = None  # type: ignore[assignment,misc]


IMPORT_HEALTH = {
    "forecasting": HoltWinters is not None and BootstrappedRegressor is not None,
    "compose": Pipeline is not None,
    "anomaly": (
        AnomalyEnsemble is not None
        and PredictiveAnomalyDetector is not None
        and ZScoreDetector is not None
    ),
    "classification": HoeffdingTreeClassifier is not None,
    "physics": PhysicsInformedWrapper is not None
    and NewtonCoolingConstraint is not None,
    "federated": FederatedEnsemble is not None and LinearRegression is not None,
    "preprocessing": StandardScaler is not None and SelectKBest is not None,
}
FLOWML_IMPORTS_AVAILABLE = any(IMPORT_HEALTH.values())


# ============================================================
# Streamlit config + styling
# ============================================================
st.set_page_config(
    page_title="flow-ml Studio", layout="wide", initial_sidebar_state="expanded"
)


def inject_styles() -> None:
    inject_demo_styles(st)


def render_demo_health() -> None:
    ok = [name for name, healthy in IMPORT_HEALTH.items() if healthy]
    bad = [name for name, healthy in IMPORT_HEALTH.items() if not healthy]

    if bad:
        st.warning(
            "Demo health: some flow-ml modules are unavailable. Affected scenarios may use "
            "fallback heuristics or disable capabilities.",
            icon="⚠️",
        )
    elif FLOWML_IMPORTS_AVAILABLE:
        st.success("Demo health: flow-ml modules loaded successfully.", icon="✅")

    issue_count = len(bad)
    if issue_count == 0:
        st.caption(
            f"Demo health: imports OK ({len(ok)}/{len(IMPORT_HEALTH)} groups). "
            "Open Diagnostics tab for detailed runtime diagnostics."
        )

    with st.expander("Demo health diagnostics", expanded=False):
        st.markdown(
            f"- Local `src/` bootstrap: `{'enabled' if _LOCAL_SRC_BOOTSTRAPPED else 'not needed/absent'}`"
        )
        st.markdown(f"- Available import groups: `{len(ok)}/{len(IMPORT_HEALTH)}`")
        for name in sorted(IMPORT_HEALTH):
            status = "OK" if IMPORT_HEALTH[name] else "UNAVAILABLE"
            st.markdown(f"- `{name}`: **{status}**")
            if name in FLOWML_IMPORT_ERRORS:
                st.caption(FLOWML_IMPORT_ERRORS[name])
        if bad:
            st.info(
                "For local development, run `pip install -e .` from the repo root before "
                "starting Streamlit.",
                icon="🛠️",
            )


def render_scenario_model_health(sc: "Scenario") -> None:
    base = f"rt__{sc.key}"
    models = st.session_state.get(f"{base}__models")
    if not isinstance(models, dict):
        return

    with st.expander("Scenario runtime model status", expanded=False):
        missing = [k for k, v in models.items() if v is None]
        if missing:
            st.warning(
                "This scenario is partially degraded and will use fallback logic for some "
                "capabilities.",
                icon="⚠️",
            )
        for key, value in models.items():
            if value is None:
                st.markdown(f"- `{key}`: **UNAVAILABLE** (fallback or disabled)")
            else:
                st.markdown(f"- `{key}`: `{type(value).__name__}`")


def scenario_runtime_status(sc: "Scenario") -> tuple[str, list[str], dict[str, bool]]:
    base = f"rt__{sc.key}"
    models = st.session_state.get(f"{base}__models", {})
    if not isinstance(models, dict) or not models:
        return "uninitialized", ["Runtime not initialized"], {}
    availability = {k: (v is not None) for k, v in models.items()}
    missing = [k for k, ok in availability.items() if not ok]
    if not missing:
        return "healthy", ["Real flow-ml models active"], availability
    if len(missing) == len(availability):
        return (
            "fallback",
            [f"All scenario model slots unavailable: {', '.join(missing)}"],
            availability,
        )
    return "partial", [f"Fallback/disabled slots: {', '.join(missing)}"], availability


def render_runtime_badges(sc: "Scenario") -> None:
    status, notes, availability = scenario_runtime_status(sc)
    css = {
        "healthy": "ok",
        "partial": "warn",
        "fallback": "bad",
        "uninitialized": "warn",
    }[status]
    labels = {
        "healthy": "Real models active",
        "partial": "Mixed runtime (fallback present)",
        "fallback": "Fallback-driven scenario",
        "uninitialized": "Runtime not initialized",
    }
    parts = [f"<span class='status-badge {css}'>{labels[status]}</span>"]
    if availability:
        ok_count = sum(availability.values())
        parts.append(
            f"<span class='status-badge'>{ok_count}/{len(availability)} model slots available</span>"
        )
    st.markdown("".join(parts), unsafe_allow_html=True)
    if notes:
        st.markdown(f"<div class='focus-note'>{notes[0]}</div>", unsafe_allow_html=True)


# ============================================================
# Data classes
# ============================================================
@dataclass
class BVAConfig:
    events_per_month: int
    cost_per_event_eur: float
    fp_cost_eur: float
    fn_cost_eur: float
    prevention_rate: float
    precision: float
    recall: float


@dataclass
class Scenario:
    key: str
    title: str
    icon: str
    domain: str
    task_type: str
    problem: str
    why_matters: str
    dataset_label: str
    dataset_notes: str
    input_columns: list[str]
    target_column: str | None
    time_column: str
    capabilities: list[str]
    feature_story: list[str]
    bva: BVAConfig
    loader: Callable[[int], pd.DataFrame]
    model_builder: Callable[[bool], dict[str, Any]]
    step_fn: Callable[
        [pd.DataFrame, int, dict[str, Any], dict[str, Any]], dict[str, Any]
    ]


# ============================================================
# Utility helpers
# ============================================================
def init_state(key: str, default: Any) -> None:
    _init_state(st, key, default)


def clip01(v: float) -> float:
    return float(max(0.0, min(1.0, v)))


def fmt_money(x: float) -> str:
    return f"€{x:,.0f}".replace(",", "_").replace(".", ",").replace("_", ".")


def finite_or_nan(v: Any) -> float:
    try:
        f = float(v)
    except Exception:
        return float("nan")
    return f if np.isfinite(f) else float("nan")


def clip_display(v: Any, *, lo: float | None = None, hi: float | None = None) -> float:
    f = finite_or_nan(v)
    if pd.isna(f):
        return float("nan")
    if lo is not None and f < lo:
        return float(lo)
    if hi is not None and f > hi:
        return float(hi)
    return float(f)


def sane_metric_text(
    v: Any,
    *,
    kind: str = "float",
    lo: float | None = None,
    hi: float | None = None,
) -> str:
    f = clip_display(v, lo=lo, hi=hi)
    if pd.isna(f):
        return "—"
    if kind == "pct":
        return f"{f:.1%}"
    if kind == "int":
        return f"{int(round(f))}"
    return f"{f:.2f}"


def scenario_template(sc: "Scenario") -> str:
    if sc.key == "supply_chain":
        return "federated"
    # hr is now cybersecurity (hybrid/forecasting), clinical remains classification
    if sc.task_type == "classification" and sc.key != "hr":
        return "classification"
    return "forecast_anomaly"


def scenario_supports_physics(sc: "Scenario") -> bool:
    return sc.key in {"manufacturing", "automotive", "energy"}


def add_timeline(s_key: str, msg: str, sev: str = "info") -> None:
    _add_timeline(st, s_key, msg, sev)


def timeline_items(s_key: str) -> list[dict[str, str]]:
    return _timeline_items(st, s_key)


def _runtime_issue_key(sc_key: str) -> str:
    return _runtime_issue_key_fn(sc_key)


def clear_runtime_issues(sc_key: str) -> None:
    _clear_runtime_issues(st, sc_key)


def record_runtime_issue(
    sc_key: str, scope: str, exc: Exception, sev: str = "error"
) -> None:
    _record_runtime_issue(st, sc_key, scope, exc, sev)


def record_runtime_note(
    sc_key: str, scope: str, message: str, sev: str = "warn"
) -> None:
    _record_runtime_note(st, sc_key, scope, message, sev)


def runtime_issues(sc_key: str) -> list[dict[str, str]]:
    return _runtime_issues(st, sc_key)


def make_time_features(ts: pd.Timestamp) -> dict[str, float]:
    h = ts.hour + ts.minute / 60
    dow = ts.dayofweek
    return {
        "hour_sin": float(np.sin(2 * np.pi * h / 24)),
        "hour_cos": float(np.cos(2 * np.pi * h / 24)),
        "dow_sin": float(np.sin(2 * np.pi * dow / 7)),
        "dow_cos": float(np.cos(2 * np.pi * dow / 7)),
        "is_weekend": float(dow >= 5),
    }


def rolling_mae(
    df: pd.DataFrame, y_col: str = "y", p_col: str = "pred", n: int = 40
) -> float:
    if df.empty or y_col not in df or p_col not in df:
        return float("nan")
    d = df[[y_col, p_col]].dropna()
    if d.empty:
        return float("nan")
    return float((d[y_col] - d[p_col]).abs().tail(n).mean())


def light_drift_score(hist: pd.DataFrame, y_col: str = "y") -> float:
    if y_col not in hist or len(hist) < 50:
        return 0.0
    y = hist[y_col].dropna()
    if len(y) < 40:
        return 0.0
    a = y.iloc[-20:]
    b = y.iloc[-40:-20]
    scale = max(1e-6, float(a.std(ddof=0) + b.std(ddof=0)))
    return clip01(abs(float(a.mean() - b.mean())) / (2.5 * scale))


def local_or_fallback(
    path: str, fallback_fn: Callable[[int], pd.DataFrame], n_rows: int
) -> pd.DataFrame:
    if os.path.exists(path):
        try:
            return pd.read_csv(path)
        except Exception:
            pass
    return fallback_fn(n_rows)


# ============================================================
# Realistic fallback generators (replace with real CSVs in ./data)
# ============================================================
def gen_mfg(n: int) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    ts = pd.date_range("2024-01-01", periods=n, freq="15min")
    temp = 62 + 8 * np.sin(np.arange(n) * 2 * np.pi / 96) + rng.normal(0, 0.9, n)
    vibration = 1.8 + 0.18 * rng.normal(size=n)
    pressure = 4.2 + 0.08 * rng.normal(size=n)
    humidity = (
        42 + 4 * np.sin(np.arange(n) * 2 * np.pi / (96 * 7)) + rng.normal(0, 1.4, n)
    )
    # drift and anomalies
    d0 = int(n * 0.55)
    temp[d0:] += np.linspace(0, 2.2, n - d0)
    vibration[d0:] += np.linspace(0, 0.8, n - d0)
    spikes = rng.choice(np.arange(20, n - 20), size=max(3, n // 90), replace=False)
    temp[spikes] += rng.uniform(8, 18, size=len(spikes))
    defect_prob = np.clip(
        0.08 + 0.22 * (temp > 72) + 0.18 * (vibration > 2.3) + 0.12 * (humidity > 50),
        0,
        0.95,
    )
    defect = (rng.random(n) < defect_prob).astype(int)
    df = pd.DataFrame(
        {
            "timestamp": ts,
            "temperature": temp,
            "vibration": vibration,
            "pressure": pressure,
            "humidity": humidity,
            "defect_label": defect,
            "label_delay_steps": rng.integers(4, 30, n),
        }
    )
    miss_idx = rng.choice(df.index, size=max(5, n // 60), replace=False)
    df.loc[miss_idx, "vibration"] = np.nan
    return df


def gen_supply(n: int) -> pd.DataFrame:
    rng = np.random.default_rng(8)
    dates = pd.date_range("2024-01-01", periods=n, freq="D")
    rows = []
    promo_days = set(
        rng.choice(np.arange(10, n - 10), size=max(3, n // 40), replace=False).tolist()
    )
    # Distinct regional profiles: North = high-promo/weekend, South = low-noise/stable,
    # East = seasonal with annual pattern
    region_profiles = {
        "North": {"base": 600, "promo_mult": 2.0, "weekend_boost": 0.15, "noise": 8},
        "South": {"base": 400, "promo_mult": 0.5, "weekend_boost": 0.0, "noise": 4},
        "East":  {"base": 500, "promo_mult": 1.0, "weekend_boost": 0.08, "noise": 6},
    }
    for ri, (region, profile) in enumerate(region_profiles.items()):
        base = float(profile["base"])
        dem = (
            base
            + 60 * np.sin(np.arange(n) * 2 * np.pi / 7)  # weekly cycle
            + rng.normal(0, float(profile["noise"]), n)
        )
        # Annual seasonality for East
        if region == "East":
            dem += 80 * np.sin(np.arange(n) * 2 * np.pi / 365)
        # Weekend boost for North
        dow = np.array([dates[i].dayofweek for i in range(n)])
        weekend_mask = dow >= 5
        dem += float(profile["weekend_boost"]) * base * weekend_mask
        dem[int(n * 0.45) : int(n * 0.5)] *= 0.75  # supply disruption event
        for i in promo_days:
            dem[i] *= float(profile["promo_mult"])
        for i, d in enumerate(dates):
            rows.append(
                {
                    "date": d,
                    "region": region,
                    "demand": float(max(0.0, dem[i])),
                    "price_index": float(1.0 + 0.02 * rng.normal()),
                    "promo_flag": int(i in promo_days),
                    "lead_time_days": int(max(1, 5 + ri + rng.integers(-1, 2))),
                }
            )
    return pd.DataFrame(rows)


def gen_sales(n: int) -> pd.DataFrame:
    rng = np.random.default_rng(9)
    ts = pd.date_range("2024-01-01", periods=n, freq="h")
    traffic = 420 + 120 * np.sin(np.arange(n) * 2 * np.pi / 24) + rng.normal(0, 25, n)
    conv = (
        0.032
        + 0.006 * np.sin(np.arange(n) * 2 * np.pi / (24 * 7))
        + rng.normal(0, 0.002, n)
    )
    basket = 58 + rng.normal(0, 3, n)
    promo = (rng.random(n) < 0.06).astype(int)
    conv += promo * 0.012
    outage = slice(int(n * 0.62), int(n * 0.65))
    conv[outage] *= 0.35
    refund = np.clip(0.02 + rng.normal(0, 0.007, n), 0, 0.25)
    refund[outage] += 0.08
    orders = np.maximum(0, traffic * np.clip(conv, 0.001, 0.2))
    revenue = orders * basket * (1 - refund)
    return pd.DataFrame(
        {
            "timestamp": ts,
            "traffic": traffic,
            "conversion_rate": conv,
            "avg_basket": basket,
            "refund_rate": refund,
            "promo_flag": promo,
            "revenue": revenue,
        }
    )


def gen_clinical(n: int) -> pd.DataFrame:
    rng = np.random.default_rng(10)
    ts = pd.date_range("2024-01-01", periods=n, freq="15min")
    state = np.zeros(n, dtype=int)
    state[int(n * 0.35) : int(n * 0.42)] = 1
    state[int(n * 0.68) : int(n * 0.72)] = 2
    state[rng.choice(np.arange(n), size=max(4, n // 100), replace=False)] = 1
    temp = 36.9 + 0.3 * rng.normal(size=n) + 0.8 * (state == 1) + 1.2 * (state == 2)
    hr = 74 + 8 * rng.normal(size=n) + 20 * (state == 1) + 42 * (state == 2)
    rr = 15 + 2 * rng.normal(size=n) + 6 * (state == 1) + 12 * (state == 2)
    spo2 = 98 + 0.8 * rng.normal(size=n) - 2.5 * (state == 1) - 5 * (state == 2)
    lactate = 1.2 + 0.3 * rng.normal(size=n) + 0.8 * (state == 1) + 2.0 * (state == 2)
    df = pd.DataFrame(
        {
            "timestamp": ts,
            "temp_c": temp,
            "hr_bpm": hr,
            "rr_bpm": rr,
            "spo2_pct": spo2,
            "lactate": lactate,
            "triage_class": state,
            "label_delay_steps": rng.integers(1, 10, n),
        }
    )
    miss = rng.choice(df.index, size=max(5, n // 70), replace=False)
    df.loc[miss, "lactate"] = np.nan
    return df


def gen_auto(n: int) -> pd.DataFrame:
    """Vehicle telemetry: 1-second highway drive with tailgating drift at 55%."""
    rng = np.random.default_rng(11)
    ts = pd.date_range("2024-01-01", periods=n, freq="s")
    t = np.arange(n)
    # Speed: AR1-like sticky cruise at 100 km/h with sinusoidal variation
    speed_base = 100 + 8 * np.sin(t * 2 * np.pi / 300) + rng.normal(0, 2.0, n)
    # Drift: tailgating phase at 55% — headway shrinks
    d0 = int(n * 0.55)
    drift_ramp = np.zeros(n)
    if d0 < n:
        drift_ramp[d0:] = np.linspace(0, 1, n - d0)
    # Headway decreases in tailgating phase
    headway = np.clip(2.0 - drift_ramp * 1.2 + rng.normal(0, 0.12, n), 0.2, 8.0)
    # Acceleration: AR1 bounded by ±10 m/s²
    accel = np.zeros(n)
    for i in range(1, n):
        raw = 0.85 * accel[i - 1] + rng.normal(0, 0.8)
        accel[i] = float(np.clip(raw, -10.0, 10.0))
    # Emergency brakes: ~0.5% base + more during tailgating
    brake_prob = 0.005 + drift_ramp * 0.02
    brake_idx = rng.random(n) < brake_prob
    accel[brake_idx] = rng.uniform(-9.5, -7.0, size=brake_idx.sum())
    # Relative speed (approaching) — increases during tailgating
    rel_speed = np.maximum(0.1, np.abs(accel) * 0.5 + drift_ramp * 3.0 + rng.normal(0, 0.8, n))
    # TTC physics formula
    ttc_s = np.clip(headway / np.maximum(rel_speed, 0.1), 0, 20)
    # Lane changes: more frequent during overtaking in drift phase
    lane_change_prob = 0.02 + drift_ramp * 0.06
    lane_change = (rng.random(n) < lane_change_prob).astype(int)
    # Road condition (slowly changing: 0=dry, 1=wet, 2=ice)
    road_cond = np.zeros(n, dtype=int)
    rc = 0
    for i in range(n):
        if rng.random() < 0.002:
            rc = int(rng.choice([0, 0, 0, 1, 2]))
        road_cond[i] = rc
    return pd.DataFrame(
        {
            "timestamp": ts,
            "speed_kmh": np.clip(speed_base, 0, 220),
            "headway_s": headway,
            "acceleration_ms2": np.clip(accel, -10.0, 10.0),
            "ttc_s": ttc_s,
            "lane_change": lane_change,
            "road_condition": road_cond,
        }
    )


def gen_hr(n: int) -> pd.DataFrame:
    """API security monitoring: per-minute telemetry with credential stuffing attack at 55%."""
    rng = np.random.default_rng(12)
    ts = pd.date_range("2024-01-01", periods=n, freq="min")
    t = np.arange(n)
    # Drift: attack starts at 55%
    d0 = int(n * 0.55)
    drift_ramp = np.zeros(n)
    if d0 < n:
        drift_ramp[d0:] = np.linspace(0, 1, n - d0)
    # Request rate: 24h business hours + weekly seasonality
    request_rate = np.maximum(
        50.0,
        1000.0
        + 300.0 * np.sin(t * 2 * np.pi / 1440.0)
        + 100.0 * np.sin(t * 2 * np.pi / 10080.0)
        + rng.normal(0, 40, n),
    )
    # p95 latency: rises during attack
    latency = np.maximum(10.0, 45.0 + drift_ramp * 80.0 + rng.normal(0, 5.0, n))
    # Error rate: rises during attack
    error_rate = np.clip(0.005 + drift_ramp * 0.08 + rng.normal(0, 0.003, n), 0, 1)
    # Auth failures: base Poisson + bursts
    brute_force_prob = 0.03 + drift_ramp * 0.15
    brute_force_mask = rng.random(n) < brute_force_prob
    base_auth = 2.0 + drift_ramp * 20.0
    auth_noise = rng.normal(0, 1.5, n)
    auth_burst = rng.normal(30, 5, n) + drift_ramp * 20
    auth_failures = np.where(
        brute_force_mask,
        np.maximum(0, auth_burst).astype(int),
        np.maximum(0, base_auth + auth_noise).astype(int),
    )
    # Data egress: spikes during exfiltration
    bytes_out = np.maximum(0.0, 10.0 + drift_ramp * 50.0 + rng.normal(0, 2.0, n))
    return pd.DataFrame(
        {
            "timestamp": ts,
            "request_rate": request_rate,
            "latency_p95_ms": latency,
            "error_rate": error_rate,
            "auth_failures": auth_failures.astype(int),
            "bytes_out_mb": bytes_out,
        }
    )


def gen_energy(n: int) -> pd.DataFrame:
    rng = np.random.default_rng(13)
    ts = pd.date_range("2024-01-01", periods=n, freq="10min")
    out = 8 + 10 * np.sin(np.arange(n) * 2 * np.pi / (24 * 6)) + rng.normal(0, 1, n)
    occ = ((ts.hour >= 7) & (ts.hour <= 18)).astype(int)
    indoor = np.zeros(n)
    hvac = np.zeros(n)
    power = np.zeros(n)
    indoor[0] = 21.0
    for i in range(1, n):
        target = 22 if occ[i] else 19
        hvac[i] = 0.5 * (target - indoor[i - 1]) + rng.normal(0, 0.15)
        indoor[i] = (
            indoor[i - 1]
            + 0.06 * (out[i] - indoor[i - 1])
            + 0.22 * hvac[i]
            + rng.normal(0, 0.08)
        )
        power[i] = 28 + 2.7 * abs(hvac[i]) + 1.6 * occ[i] + rng.normal(0, 0.8)
    indoor[int(n * 0.74)] += 8.0  # sensor fault
    return pd.DataFrame(
        {
            "timestamp": ts,
            "outdoor_temp": out,
            "indoor_temp": indoor,
            "hvac_signal": hvac,
            "occupancy_flag": occ,
            "power_kw": power,
        }
    )


# ============================================================
# Model builders (flow-ml + fallbacks)
# ============================================================
def build_forecaster(
    use_physics: bool, season_len: int = 24, thermal: bool = False
) -> Any:
    if not (HoltWinters and BootstrappedRegressor):
        return None
    try:
        core = BootstrappedRegressor(HoltWinters(season_length=season_len), n_models=5)
        if (
            use_physics
            and PhysicsInformedWrapper
            and NewtonCoolingConstraint
            and thermal
        ):
            guard = NewtonCoolingConstraint(
                k=0.05, ambient_temp=15.0, max_deviation=3.0
            )
            return PhysicsInformedWrapper(core, guard)
        return core
    except Exception:
        return None


def build_mfg_models(use_physics: bool) -> dict[str, Any]:
    models: dict[str, Any] = {"pipe": None, "anomaly": None, "feat_stats": {}}
    if (
        Pipeline
        and StandardScaler
        and SelectKBest
        and HoltWinters
        and BootstrappedRegressor
    ):
        try:
            core = BootstrappedRegressor(HoltWinters(season_length=24), n_models=5)
            final = core
            if use_physics and PhysicsInformedWrapper and NewtonCoolingConstraint:
                try:
                    final = PhysicsInformedWrapper(
                        core,
                        NewtonCoolingConstraint(
                            k=0.05, ambient_temp=25.0, max_deviation=3.0
                        ),
                    )
                except Exception:
                    pass
            models["pipe"] = Pipeline([StandardScaler(), SelectKBest(k=3), final])
        except Exception:
            models["pipe"] = None
    if AnomalyEnsemble and ZScoreDetector and PredictiveAnomalyDetector and HoltWinters:
        try:
            models["anomaly"] = AnomalyEnsemble(
                {
                    "z": ZScoreDetector(feature_name="temperature"),
                    "pred": PredictiveAnomalyDetector(
                        model=HoltWinters(season_length=24), feature_name="temperature"
                    ),
                }
            )
        except Exception:
            models["anomaly"] = None
    return models


def build_supply_models(_: bool) -> dict[str, Any]:
    out = {"fed": None, "means": {"North": [], "South": [], "East": []}, "step": 0}
    if FederatedEnsemble and LinearRegression:
        try:
            # Conservative LR to avoid SGD explosions in the demo's federated replay.
            out["fed"] = FederatedEnsemble(
                LinearRegression(learning_rate=0.0015),
                ["North", "South", "East"],
            )
        except Exception:
            pass
    return out


def build_sales_models(_: bool) -> dict[str, Any]:
    return {"forecast": build_forecaster(False, 24, False), "anomaly": None}


def build_clin_models(_: bool) -> dict[str, Any]:
    clf = None
    if HoeffdingTreeClassifier:
        try:
            clf = HoeffdingTreeClassifier(grace_period=10)
        except Exception:
            clf = None
    return {"clf": clf}


def build_auto_models(use_physics: bool) -> dict[str, Any]:
    return {
        "forecast": build_forecaster(use_physics, 60, False),
        "feat_stats": {},
    }


def build_hr_models(_: bool) -> dict[str, Any]:
    """Cybersecurity scenario: HoltWinters for request_rate + running stats for anomaly detection."""
    return {
        "forecast": build_forecaster(False, 1440, False),  # 24h period in minutes
        "feat_stats": {},
    }


def build_energy_models(use_physics: bool) -> dict[str, Any]:
    anom = None
    if AnomalyEnsemble and ZScoreDetector and PredictiveAnomalyDetector and HoltWinters:
        try:
            anom = AnomalyEnsemble(
                {
                    "z": ZScoreDetector(feature_name="indoor_temp"),
                    "pred": PredictiveAnomalyDetector(
                        model=HoltWinters(season_length=24 * 6),
                        feature_name="indoor_temp",
                    ),
                }
            )
        except Exception:
            anom = None
    return {"forecast": build_forecaster(use_physics, 24 * 6, True), "anomaly": anom, "feat_stats": {}}


# ============================================================
# Step functions (one replay tick)
# ============================================================
def step_mfg(
    df: pd.DataFrame, idx: int, models: dict[str, Any], opts: dict[str, Any]
) -> dict[str, Any]:
    r = df.iloc[idx]
    x = {
        "temperature": float(r["temperature"]),
        "vibration": float(r["vibration"]) if pd.notna(r["vibration"]) else 0.0,
        "pressure": float(r["pressure"]),
        "humidity": float(r["humidity"]),
    }
    y = float(r["temperature"])
    pred, sigma, violation = np.nan, np.nan, 0.0
    warnings: list[str] = []

    pipe = models.get("pipe")
    if pipe is not None:
        try:
            x_t = pipe.transform_one(x)
            last = pipe.steps[-1]
            if hasattr(last, "predict_with_uncertainty"):
                pred, sigma = last.predict_with_uncertainty(x_t)
            elif hasattr(last, "model") and hasattr(
                last.model, "predict_with_uncertainty"
            ):
                pred, sigma = last.model.predict_with_uncertainty(x_t)
                try:
                    c_pred = last.predict_one(x)
                    if c_pred is not None:
                        pred = c_pred
                    violation = float(getattr(last, "last_violation", 0.0) or 0.0)
                except Exception:
                    pass
            pipe.learn_one(x, y)
        except Exception:
            warnings.append(
                "Manufacturing forecast pipeline path failed; using fallback/partial outputs."
            )

    anomaly = np.nan
    detector_scores: dict[str, float] = {}
    if models.get("anomaly") is not None:
        try:
            anomaly = float(models["anomaly"].score_one(x))
            if hasattr(models["anomaly"], "get_contributions"):
                detector_scores = {
                    k: float(v)
                    for k, v in models["anomaly"].get_contributions(x).items()
                }
            models["anomaly"].learn_one(x)
        except Exception:
            warnings.append("Manufacturing anomaly ensemble failed on current step.")

    # Per-feature z-scores (normalized to [0,1])
    feat_z: dict[str, float] = {}
    feat_stats: dict[str, Any] = models.setdefault("feat_stats", {})
    for feat, val in x.items():
        try:
            fval = float(val)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(fval):
            continue
        if RunningStatistics is not None:
            stats = feat_stats.setdefault(feat, RunningStatistics())
            z = abs(fval - stats.mean) / (stats.std_dev + 1e-9)
            feat_z[feat] = min(1.0, z / 5.0)
            stats.update(fval)

    expl: dict[str, Any] = {}
    if feat_z or detector_scores:
        expl = {"feat_z": feat_z, "detector_scores": detector_scores}

    defect_prob = clip01(
        0.08
        + 0.35 * (x["temperature"] > 72)
        + 0.22 * (x["vibration"] > 2.4)
        + 0.12 * (x["humidity"] > 50)
    )
    rec = {
        "ts": pd.to_datetime(r["timestamp"]),
        "y": y,
        "pred": pred,
        "upper": pred + 2 * (0 if pd.isna(sigma) else sigma)
        if pd.notna(pred)
        else np.nan,
        "lower": pred - 2 * (0 if pd.isna(sigma) else sigma)
        if pd.notna(pred)
        else np.nan,
        "sigma": sigma,
        "anomaly_score": anomaly,
        "violation": violation,
        "defect_prob": defect_prob,
        "defect_true": int(r.get("defect_label", 0)),
        "temperature": x["temperature"],
        "vibration": x["vibration"],
        "humidity": x["humidity"],
    }
    if violation > 1.0:
        rec["event"] = "Physics guard intervened"
    elif pd.notna(anomaly) and anomaly > 0.75:
        rec["event"] = "Process anomaly spike"
    return {"record": rec, "explain": expl, "warnings": warnings}


def step_supply(
    df: pd.DataFrame, idx: int, models: dict[str, Any], opts: dict[str, Any]
) -> dict[str, Any]:
    # idx maps to unique date, not row index
    dlist = sorted(pd.to_datetime(df["date"]).unique())
    cur_d = pd.to_datetime(dlist[idx])
    day_rows = df[pd.to_datetime(df["date"]) == cur_d]
    models["step"] += 1
    sync_event = None
    warnings: list[str] = []
    if (
        models.get("fed") is not None
        and models["step"] % int(opts.get("sync_interval", 14)) == 0
    ):
        try:
            models["fed"].sync()
            sync_event = f"Federated sync completed (round {models['step'] // int(opts.get('sync_interval', 14))})"
        except Exception:
            warnings.append("Federated sync failed; continuing with local state.")
    recs = []
    for _, r in day_rows.iterrows():
        region = str(r["region"])
        y = float(r["demand"])
        price_index = float(r["price_index"])
        lead_time_days = float(r["lead_time_days"])
        x = {
            # Center/scale features for federated SGD stability.
            "price_index_z": (price_index - 1.0) / 0.05,
            "promo_flag": float(r["promo_flag"]),
            "lead_time_days_z": (lead_time_days - 6.0) / 3.0,
            **make_time_features(pd.to_datetime(r["date"])),
        }
        lp, gp = np.nan, np.nan
        if models.get("fed") is not None:
            try:
                lp = models["fed"].clients[region].predict_one(x)
                gp = models["fed"].predict_global(x)
                if not np.isfinite(lp) or abs(float(lp)) > 1e6:
                    raise ValueError(
                        f"local prediction out of bounds for {region}: {lp}"
                    )
                if not np.isfinite(gp) or abs(float(gp)) > 1e6:
                    raise ValueError(
                        f"global prediction out of bounds for {region}: {gp}"
                    )
                models["fed"].learn_one(region, x, y)
            except Exception:
                warnings.append(
                    f"Federated forecast path failed for region {region}; falling back to historical means."
                )
                hist = models["means"][region]
                lp = float(np.mean(hist[-14:])) if hist else y
                all_hist = sum(models["means"].values(), [])
                gp = float(np.mean(all_hist[-30:])) if all_hist else y
                hist.append(y)
                models["means"][region] = hist[-200:]
        else:
            hist = models["means"][region]
            lp = float(np.mean(hist[-14:])) if hist else y
            all_hist = sum(models["means"].values(), [])
            gp = float(np.mean(all_hist[-30:])) if all_hist else y
            hist.append(y)
            models["means"][region] = hist[-200:]
        lp = clip_display(lp, lo=0.0, hi=10000.0)
        gp = clip_display(gp, lo=0.0, hi=10000.0)
        sigma = (
            clip_display(abs(lp - gp), lo=0.0, hi=1000.0)
            if pd.notna(lp) and pd.notna(gp)
            else np.nan
        )
        recs.append(
            {
                "ts": cur_d,
                "region": region,
                "y": y,
                "local_pred": lp,
                "global_pred": gp,
                "pred": lp if pd.notna(lp) else gp,
                "sigma": sigma,
                "promo_flag": int(r["promo_flag"]),
                "lead_time_days": int(r["lead_time_days"]),
            }
        )
    return {"records": recs, "event": sync_event, "explain": {}, "warnings": warnings}


def step_sales(
    df: pd.DataFrame, idx: int, models: dict[str, Any], opts: dict[str, Any]
) -> dict[str, Any]:
    r = df.iloc[idx]
    ts = pd.to_datetime(r["timestamp"])
    x = {
        "traffic": float(r["traffic"]),
        "conversion_rate": float(r["conversion_rate"]),
        "avg_basket": float(r["avg_basket"]),
        "refund_rate": float(r["refund_rate"]),
        "promo_flag": float(r["promo_flag"]),
        **make_time_features(ts),
    }
    y = float(r["revenue"])
    pred, sigma = np.nan, np.nan
    warnings: list[str] = []
    f = models.get("forecast")
    if f is not None:
        try:
            if hasattr(f, "predict_with_uncertainty"):
                pred, sigma = f.predict_with_uncertainty(x)
            else:
                pred = f.predict_one(x)
                sigma = 0.0
            f.learn_one(x, y)
        except Exception:
            warnings.append(
                "Sales forecaster failed on current step; forecast outputs may be missing."
            )
    # simple predictive anomaly proxy from residual + refund jump
    anomaly = np.nan
    if pd.notna(pred):
        resid = abs(y - pred)
        scale = max(1e-6, abs(pred) * 0.25)
        anomaly = clip01(resid / scale + max(0, x["refund_rate"] - 0.06) * 6)
    expl = {
        "traffic": abs(x["traffic"]) * 0.003,
        "conversion_rate": abs(x["conversion_rate"]) * 90,
        "avg_basket": abs(x["avg_basket"]) * 0.15,
        "refund_rate": abs(x["refund_rate"]) * 70,
        "promo_flag": x["promo_flag"] * 10,
    }
    rec = {
        "ts": ts,
        "y": y,
        "pred": pred,
        "upper": pred + 2 * (0 if pd.isna(sigma) else sigma)
        if pd.notna(pred)
        else np.nan,
        "lower": pred - 2 * (0 if pd.isna(sigma) else sigma)
        if pd.notna(pred)
        else np.nan,
        "sigma": sigma,
        "anomaly_score": anomaly,
        "traffic": x["traffic"],
        "conversion_rate": x["conversion_rate"],
        "refund_rate": x["refund_rate"],
    }
    if pd.notna(anomaly) and anomaly > 0.8:
        rec["event"] = "Commercial incident / demand shock candidate"
    return {"record": rec, "explain": expl, "warnings": warnings}


def step_clin(
    df: pd.DataFrame, idx: int, models: dict[str, Any], opts: dict[str, Any]
) -> dict[str, Any]:
    r = df.iloc[idx]
    x = {
        "temp_c": float(r["temp_c"]),
        "hr_bpm": float(r["hr_bpm"]),
        "rr_bpm": float(r["rr_bpm"]),
        "spo2_pct": float(r["spo2_pct"]),
        "lactate": float(r["lactate"]) if pd.notna(r["lactate"]) else 1.2,
    }
    y = int(r["triage_class"])
    pred, conf = None, np.nan
    expl = {}
    warnings: list[str] = []
    clf = models.get("clf")
    if clf is not None:
        try:
            pred = clf.predict_one(x)
            p = clf.predict_proba_one(x) or {}
            if p:
                conf = float(max(p.values()))
            expl = clf.explain_one(x) or {}
            clf.learn_one(x, y)
        except Exception:
            warnings.append(
                "Clinical classifier path failed; using heuristic explainability/anomaly only."
            )
    if not expl:
        expl = {
            "hr_bpm": abs(x["hr_bpm"] - 74) / 12,
            "rr_bpm": abs(x["rr_bpm"] - 15) / 4,
            "spo2_pct": abs(98 - x["spo2_pct"]) / 2,
            "temp_c": abs(x["temp_c"] - 37.0) * 2,
            "lactate": abs(x["lactate"] - 1.2),
        }
    anomaly = clip01(
        (max(0, x["hr_bpm"] - 110) / 60)
        + (max(0, 93 - x["spo2_pct"]) / 10)
        + (max(0, x["lactate"] - 2.0) / 3)
    )
    rec = {
        "ts": pd.to_datetime(r["timestamp"]),
        "y": y,
        "pred_class": int(pred) if pred is not None else None,
        "confidence": conf,
        "anomaly_score": anomaly,
        "temp_c": x["temp_c"],
        "hr_bpm": x["hr_bpm"],
        "rr_bpm": x["rr_bpm"],
        "spo2_pct": x["spo2_pct"],
        "lactate": x["lactate"],
    }
    if anomaly > 0.75:
        rec["event"] = "Possible deterioration pattern"
    return {"record": rec, "explain": expl, "warnings": warnings}


def step_auto(
    df: pd.DataFrame, idx: int, models: dict[str, Any], opts: dict[str, Any]
) -> dict[str, Any]:
    r = df.iloc[idx]
    x = {
        "speed_kmh": float(r["speed_kmh"]),
        "headway_s": float(r["headway_s"]),
        "acceleration_ms2": float(r["acceleration_ms2"]),
        "ttc_s": float(r["ttc_s"]),
        "lane_change": float(r["lane_change"]),
    }
    y = x["speed_kmh"]
    pred, sigma = np.nan, np.nan
    violation = 0.0
    warnings: list[str] = []
    f = models.get("forecast")
    if f is not None:
        try:
            if hasattr(f, "predict_with_uncertainty"):
                pred, sigma = f.predict_with_uncertainty(x)
            elif hasattr(f, "model") and hasattr(f.model, "predict_with_uncertainty"):
                pred, sigma = f.model.predict_with_uncertainty(x)
                try:
                    _ = f.predict_one(x)
                    violation = float(getattr(f, "last_violation", 0.0) or 0.0)
                except Exception:
                    pass
            f.learn_one(x, y)
        except Exception:
            warnings.append(
                "Vehicle telemetry forecaster failed on current step; using heuristic risk."
            )

    # Physics: |acceleration| > 10 m/s² is beyond tire adhesion limit
    if abs(x["acceleration_ms2"]) > 10.0:
        violation = abs(x["acceleration_ms2"]) - 10.0

    # TTC-based safety anomaly: CRITICAL < 1.5s, WARNING < 2.0s
    ttc = x["ttc_s"]
    if ttc < 1.5:
        anomaly_base = 1.0
    elif ttc < 2.0:
        anomaly_base = 0.7 + (2.0 - ttc) / 0.5 * 0.3
    else:
        anomaly_base = max(0.0, (3.0 - ttc) / 1.0) * 0.3
    # Extra anomaly for emergency braking + lane change combo
    if x["lane_change"] and ttc < 2.0:
        anomaly_base = min(1.0, anomaly_base + 0.3)
    anomaly = clip01(anomaly_base)

    # Per-feature z-scores for explainability
    auto_feat_z: dict[str, float] = {}
    auto_feat_stats: dict[str, Any] = models.setdefault("feat_stats", {})
    for feat, val in x.items():
        try:
            fval = float(val)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(fval):
            continue
        if RunningStatistics is not None:
            stats = auto_feat_stats.setdefault(feat, RunningStatistics())
            z = abs(fval - stats.mean) / (stats.std_dev + 1e-9)
            auto_feat_z[feat] = min(1.0, z / 5.0)
            stats.update(fval)

    # Detector scores: TTC criticality and acceleration severity
    auto_detector_scores = {
        "ttc_criticality": clip01((3.0 - ttc) / 3.0) if ttc < 3.0 else 0.0,
        "accel_severity": clip01(abs(x["acceleration_ms2"]) / 10.0),
        "headway_risk": clip01((2.5 - x["headway_s"]) / 2.5) if x["headway_s"] < 2.5 else 0.0,
    }
    expl: dict[str, Any] = {}
    if auto_feat_z:
        expl = {"feat_z": auto_feat_z, "detector_scores": auto_detector_scores}
    else:
        expl = {
            "ttc_s": (20 - ttc) / 5,
            "headway_s": (3 - min(x["headway_s"], 3)) / 1.4,
            "acceleration_ms2": abs(x["acceleration_ms2"]) / 3,
            "lane_change": x["lane_change"] * 2,
        }

    rec = {
        "ts": pd.to_datetime(r["timestamp"]),
        "y": y,
        "pred": pred,
        "upper": pred + 2 * (0 if pd.isna(sigma) else sigma)
        if pd.notna(pred)
        else np.nan,
        "lower": pred - 2 * (0 if pd.isna(sigma) else sigma)
        if pd.notna(pred)
        else np.nan,
        "sigma": sigma,
        "violation": violation,
        "anomaly_score": anomaly,
        "speed_kmh": x["speed_kmh"],
        "headway_s": x["headway_s"],
        "ttc_s": x["ttc_s"],
        "acceleration_ms2": x["acceleration_ms2"],
    }
    if violation > 0.5:
        rec["event"] = "Physics bound exceeded: acceleration > 10 m/s²"
    elif anomaly >= 1.0:
        rec["event"] = "CRITICAL: TTC < 1.5s — collision risk"
    elif anomaly > 0.6:
        rec["event"] = "WARNING: TTC < 2.0s — following too close"
    return {"record": rec, "explain": expl, "warnings": warnings}


def step_hr(
    df: pd.DataFrame, idx: int, models: dict[str, Any], opts: dict[str, Any]
) -> dict[str, Any]:
    """Cybersecurity log anomaly: API gateway request_rate forecasting + auth/egress anomaly."""
    r = df.iloc[idx]
    ts = pd.to_datetime(r["timestamp"])
    x = {
        "request_rate": float(r["request_rate"]),
        "latency_p95_ms": float(r["latency_p95_ms"]),
        "error_rate": float(r["error_rate"]),
        "auth_failures": float(r["auth_failures"]),
        "bytes_out_mb": float(r["bytes_out_mb"]),
        **make_time_features(ts),
    }
    y = x["request_rate"]
    pred, sigma = np.nan, np.nan
    warnings: list[str] = []

    f = models.get("forecast")
    if f is not None:
        try:
            if hasattr(f, "predict_with_uncertainty"):
                pred, sigma = f.predict_with_uncertainty(x)
            else:
                pred = f.predict_one(x)
                sigma = 0.0
            f.learn_one(x, y)
        except Exception:
            warnings.append(
                "Cybersecurity forecaster failed on current step; using heuristic anomaly only."
            )

    # Anomaly: auth_failures > 3σ OR bytes_out_mb > 2σ (security thresholds)
    cyber_feat_stats: dict[str, Any] = models.setdefault("feat_stats", {})
    cyber_feat_z: dict[str, float] = {}
    for feat, val in x.items():
        try:
            fval = float(val)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(fval):
            continue
        if RunningStatistics is not None:
            stats = cyber_feat_stats.setdefault(feat, RunningStatistics())
            z = abs(fval - stats.mean) / (stats.std_dev + 1e-9)
            cyber_feat_z[feat] = min(1.0, z / 5.0)
            stats.update(fval)

    # Auth and egress anomaly signals with different thresholds
    auth_z = 0.0
    egress_z = 0.0
    if RunningStatistics is not None:
        auth_stats = cyber_feat_stats.get("auth_failures")
        if auth_stats and auth_stats.n > 10:
            auth_z = abs(x["auth_failures"] - auth_stats.mean) / (auth_stats.std_dev + 1e-9)
        egress_stats = cyber_feat_stats.get("bytes_out_mb")
        if egress_stats and egress_stats.n > 10:
            egress_z = abs(x["bytes_out_mb"] - egress_stats.mean) / (egress_stats.std_dev + 1e-9)

    anomaly = clip01(max(auth_z / 3.0, egress_z / 2.0))

    cyber_detector_scores = {
        "auth_failures": clip01(auth_z / 3.0),
        "data_egress": clip01(egress_z / 2.0),
        "error_rate": clip01(x["error_rate"] * 10),
        "latency": clip01((x["latency_p95_ms"] - 45) / 100) if x["latency_p95_ms"] > 45 else 0.0,
    }
    expl: dict[str, Any] = {}
    if cyber_feat_z:
        expl = {"feat_z": cyber_feat_z, "detector_scores": cyber_detector_scores}

    rec = {
        "ts": ts,
        "y": y,
        "pred": pred,
        "upper": pred + 2 * (0 if pd.isna(sigma) else sigma)
        if pd.notna(pred)
        else np.nan,
        "lower": pred - 2 * (0 if pd.isna(sigma) else sigma)
        if pd.notna(pred)
        else np.nan,
        "sigma": sigma,
        "anomaly_score": anomaly,
        "auth_failures": x["auth_failures"],
        "bytes_out_mb": x["bytes_out_mb"],
        "latency_p95_ms": x["latency_p95_ms"],
        "error_rate": x["error_rate"],
        "request_rate": x["request_rate"],
    }
    if auth_z > 3.0:
        rec["event"] = "ALERT: Auth failure spike — possible brute force attack"
    elif egress_z > 2.0:
        rec["event"] = "ALERT: Unusual data egress — possible exfiltration"
    elif anomaly > 0.6:
        rec["event"] = "WARNING: Security anomaly detected"
    return {"record": rec, "explain": expl, "warnings": warnings}


def step_energy(
    df: pd.DataFrame, idx: int, models: dict[str, Any], opts: dict[str, Any]
) -> dict[str, Any]:
    r = df.iloc[idx]
    ts = pd.to_datetime(r["timestamp"])
    x = {
        "outdoor_temp": float(r["outdoor_temp"]),
        "indoor_temp": float(r["indoor_temp"]),
        "hvac_signal": float(r["hvac_signal"]),
        "occupancy_flag": float(r["occupancy_flag"]),
        "power_kw": float(r["power_kw"]),
        **make_time_features(ts),
    }
    y = x["indoor_temp"]
    pred, sigma, violation = np.nan, np.nan, 0.0
    warnings: list[str] = []
    f = models.get("forecast")
    if f is not None:
        try:
            if hasattr(f, "predict_with_uncertainty"):
                pred, sigma = f.predict_with_uncertainty(x)
            elif hasattr(f, "model") and hasattr(f.model, "predict_with_uncertainty"):
                pred, sigma = f.model.predict_with_uncertainty(x)
                try:
                    cp = f.predict_one(x)
                    if cp is not None:
                        pred = cp
                    violation = float(getattr(f, "last_violation", 0.0) or 0.0)
                except Exception:
                    pass
            f.learn_one(x, y)
        except Exception:
            warnings.append(
                "Energy forecaster path failed on current step; continuing with heuristic indicators."
            )
    anomaly = np.nan
    energy_detector_scores: dict[str, float] = {}
    if models.get("anomaly") is not None:
        try:
            anomaly = float(models["anomaly"].score_one(x))
            if hasattr(models["anomaly"], "get_contributions"):
                energy_detector_scores = {
                    k: float(v)
                    for k, v in models["anomaly"].get_contributions(x).items()
                }
            models["anomaly"].learn_one(x)
        except Exception:
            warnings.append("Energy anomaly ensemble failed on current step.")

    # Per-feature z-scores for energy signals
    energy_feat_z: dict[str, float] = {}
    energy_feat_stats: dict[str, Any] = models.setdefault("feat_stats", {})
    for feat, val in x.items():
        try:
            fval = float(val)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(fval):
            continue
        if RunningStatistics is not None:
            stats = energy_feat_stats.setdefault(feat, RunningStatistics())
            z = abs(fval - stats.mean) / (stats.std_dev + 1e-9)
            energy_feat_z[feat] = min(1.0, z / 5.0)
            stats.update(fval)

    expl: dict[str, Any] = {}
    if energy_feat_z or energy_detector_scores:
        expl = {"feat_z": energy_feat_z, "detector_scores": energy_detector_scores}
    else:
        expl = {
            "outdoor_temp": abs(x["outdoor_temp"] - 15) / 5,
            "hvac_signal": abs(x["hvac_signal"]) * 2,
            "occupancy_flag": x["occupancy_flag"] * 1.5,
            "power_kw": abs(x["power_kw"] - 30) / 3,
        }
    rec = {
        "ts": ts,
        "y": y,
        "pred": pred,
        "upper": pred + 2 * (0 if pd.isna(sigma) else sigma)
        if pd.notna(pred)
        else np.nan,
        "lower": pred - 2 * (0 if pd.isna(sigma) else sigma)
        if pd.notna(pred)
        else np.nan,
        "sigma": sigma,
        "violation": violation,
        "anomaly_score": anomaly,
        "indoor_temp": x["indoor_temp"],
        "outdoor_temp": x["outdoor_temp"],
        "power_kw": x["power_kw"],
    }
    if violation > 1.0:
        rec["event"] = "Physics guard corrected thermally implausible jump"
    elif pd.notna(anomaly) and anomaly > 0.75:
        rec["event"] = "HVAC / sensor anomaly"
    return {"record": rec, "explain": expl, "warnings": warnings}


# ============================================================
# Scenario registry
# ============================================================
def scenarios() -> dict[str, Scenario]:
    return {
        "manufacturing": Scenario(
            key="manufacturing",
            title="Manufacturing Quality Early-Warning",
            icon="🏭",
            domain="Manufacturing",
            task_type="hybrid",
            problem="Production lines drift because tools wear, ambient conditions shift, and sensors occasionally glitch. Defect labels often arrive too late to prevent scrap or rework.",
            why_matters="Catching instability early reduces scrap, saves yield, and helps engineers intervene before downstream value-add steps amplify losses.",
            dataset_label="SECOM / Bosch-style process telemetry (real replay hooks)",
            dataset_notes="Drop a local CSV at ./data/manufacturing_quality.csv. Fallback generator includes drift, spikes, missingness, and delayed labels.",
            input_columns=["temperature", "vibration", "pressure", "humidity"],
            target_column="defect_label",
            time_column="timestamp",
            capabilities=[
                "Streaming forecasting",
                "Predictive anomaly detection",
                "Physics-informed constraints",
                "Explainability",
                "Online feature selection",
                "Uncertainty bands",
            ],
            feature_story=[
                "Temperature and vibration expose tool/process instability",
                "Humidity/pressure add process-envelope context",
                "Delayed labels mirror real QC timing",
            ],
            bva=BVAConfig(120, 3200, 180, 4800, 0.30, 0.70, 0.62),
            loader=lambda n: local_or_fallback(
                "data/manufacturing_quality.csv", gen_mfg, n
            ),
            model_builder=build_mfg_models,
            step_fn=step_mfg,
        ),
        "supply_chain": Scenario(
            key="supply_chain",
            title="Federated Regional Demand Forecasting",
            icon="📦",
            domain="Supply Chain",
            task_type="forecasting",
            problem="Demand varies by region and promotions, but organizations still need a central signal without always centralizing raw data.",
            why_matters="Federated forecasting improves planning while preserving regional data autonomy and provides confidence via local/global disagreement.",
            dataset_label="M5-style hierarchical demand (real replay hooks)",
            dataset_notes="Drop ./data/supply_chain_federated.csv with [date,region,demand,price_index,promo_flag,lead_time_days]. Fallback includes disruptions and promotions.",
            input_columns=[
                "price_index",
                "promo_flag",
                "lead_time_days",
                "calendar features",
            ],
            target_column="demand",
            time_column="date",
            capabilities=[
                "Federated learning",
                "Regional vs global comparison",
                "Uncertainty via disagreement",
                "Replay-based drift windows",
            ],
            feature_story=[
                "Local patterns differ across regions",
                "Promo + lead time shape operational decisions",
                "Federated sync demonstrates shared learning",
            ],
            bva=BVAConfig(80, 6500, 400, 9000, 0.22, 0.63, 0.58),
            loader=lambda n: local_or_fallback(
                "data/supply_chain_federated.csv", gen_supply, n
            ),
            model_builder=build_supply_models,
            step_fn=step_supply,
        ),
        "sales": Scenario(
            key="sales",
            title="Sales Revenue & Order Anomaly Monitoring",
            icon="💰",
            domain="Sales / E-Commerce",
            task_type="hybrid",
            problem="Checkout issues, promo misfires, and refund surges cause revenue pattern breaks that static dashboards detect too slowly or too noisily.",
            why_matters="Forecast-baseline anomaly monitoring helps teams detect commercial incidents faster and quantify revenue impact in real time.",
            dataset_label="Online retail transaction-derived revenue stream (real replay hooks)",
            dataset_notes="Drop ./data/sales_revenue_monitoring.csv. Fallback simulates outage windows, promo uplift, and refund anomalies.",
            input_columns=[
                "traffic",
                "conversion_rate",
                "avg_basket",
                "refund_rate",
                "promo_flag",
            ],
            target_column="revenue",
            time_column="timestamp",
            capabilities=[
                "Forecasting",
                "Predictive anomaly detection",
                "Uncertainty bands",
                "Explainability",
            ],
            feature_story=[
                "Traffic + conversion + basket + refunds explain most revenue movement",
                "Promo context reduces false positives",
            ],
            bva=BVAConfig(35, 18000, 700, 25000, 0.35, 0.68, 0.60),
            loader=lambda n: local_or_fallback(
                "data/sales_revenue_monitoring.csv", gen_sales, n
            ),
            model_builder=build_sales_models,
            step_fn=step_sales,
        ),
        "clinical": Scenario(
            key="clinical",
            title="Clinical Deterioration & Triage Risk Stream",
            icon="🏥",
            domain="Medicine / Clinical Ops",
            task_type="classification",
            problem="Vitals arrive continuously while outcomes are delayed and conditions can change rapidly. Staff need transparent, confidence-aware signals for triage support.",
            why_matters="Better prioritization and earlier escalation can improve patient flow and safety while reducing alarm fatigue.",
            dataset_label="MIMIC-style deidentified vitals replay (hooks)",
            dataset_notes="Use local deidentified extracts with proper permissions. Fallback includes missing labs and deterioration windows.",
            input_columns=["temp_c", "hr_bpm", "rr_bpm", "spo2_pct", "lactate"],
            target_column="triage_class",
            time_column="timestamp",
            capabilities=[
                "Online classification",
                "Probability/confidence",
                "Explainability",
                "Anomaly scoring",
                "Delayed-label realism",
            ],
            feature_story=[
                "Vitals and lactate jointly drive risk",
                "Confidence matters for escalation workflow",
                "Missing labs are realistic",
            ],
            bva=BVAConfig(140, 4200, 250, 12000, 0.18, 0.60, 0.52),
            loader=lambda n: local_or_fallback(
                "data/clinical_triage.csv", gen_clinical, n
            ),
            model_builder=build_clin_models,
            step_fn=step_clin,
        ),
        "automotive": Scenario(
            key="automotive",
            title="Connected Vehicle Safety Monitoring",
            icon="🚗",
            domain="Automotive / Connected Vehicles",
            task_type="hybrid",
            problem="Individual vehicle telemetry streams arrive at 1Hz during highway driving. Tailgating, sudden braking, and icy roads create collision-risk patterns that must be detected before incidents occur.",
            why_matters="Real-time TTC monitoring with physics constraints enables ADAS systems and fleet managers to distinguish genuine safety events from sensor artifacts.",
            dataset_label="Vehicle telemetry stream (1s resolution, hooks)",
            dataset_notes="Drop ./data/vehicle_telemetry.csv with [timestamp,speed_kmh,headway_s,acceleration_ms2,ttc_s,lane_change,road_condition]. Fallback simulates a 20-min highway drive with tailgating drift.",
            input_columns=[
                "speed_kmh",
                "headway_s",
                "acceleration_ms2",
                "ttc_s",
                "lane_change",
                "road_condition",
            ],
            target_column=None,
            time_column="timestamp",
            capabilities=[
                "Anomaly detection",
                "Streaming forecasting",
                "Physics-informed constraints",
                "Explainability",
            ],
            feature_story=[
                "TTC < 1.5s signals critical collision risk",
                "Acceleration > 10 m/s² violates tire adhesion physics",
                "Headway + lane change combo is highest-risk event",
            ],
            bva=BVAConfig(60, 9000, 450, 15000, 0.20, 0.64, 0.57),
            loader=lambda n: local_or_fallback(
                "data/vehicle_telemetry.csv", gen_auto, n
            ),
            model_builder=build_auto_models,
            step_fn=step_auto,
        ),
        "hr": Scenario(
            key="hr",
            title="API Security Monitoring — Log Anomaly",
            icon="🔒",
            domain="Cybersecurity / API Security",
            task_type="hybrid",
            problem="API gateways generate per-minute telemetry 24/7. Credential stuffing attacks, brute force, and data exfiltration create subtle multi-signal anomalies that static thresholds miss.",
            why_matters="Online anomaly detection on request_rate + auth_failures + bytes_out_mb detects attack patterns 10-20 minutes earlier than batch SIEM rules.",
            dataset_label="API gateway telemetry stream (1-min resolution, hooks)",
            dataset_notes="Drop ./data/api_security_monitoring.csv with [timestamp,request_rate,latency_p95_ms,error_rate,auth_failures,bytes_out_mb]. Fallback simulates credential stuffing attack at 55%.",
            input_columns=[
                "request_rate",
                "latency_p95_ms",
                "error_rate",
                "auth_failures",
                "bytes_out_mb",
            ],
            target_column="request_rate",
            time_column="timestamp",
            capabilities=[
                "Streaming forecasting",
                "Predictive anomaly detection",
                "Explainability",
                "Uncertainty bands",
                "Drift realism",
            ],
            feature_story=[
                "auth_failures > 3σ signals brute force / credential stuffing",
                "bytes_out_mb spike after auth anomaly = exfiltration pattern",
                "Seasonal normalization prevents false alarms during business-hour peaks",
            ],
            bva=BVAConfig(90, 2200, 140, 3800, 0.24, 0.62, 0.54),
            loader=lambda n: local_or_fallback("data/api_security_monitoring.csv", gen_hr, n),
            model_builder=build_hr_models,
            step_fn=step_hr,
        ),
        "energy": Scenario(
            key="energy",
            title="Smart Building Thermal Forecasting & Energy Ops",
            icon="🏢",
            domain="Energy / Facilities",
            task_type="hybrid",
            problem="Facilities teams need thermal forecasts and anomaly detection for sensors/HVAC controls. Pure ML can output physically implausible values that drive bad actions.",
            why_matters="Physics-informed forecasting improves trust, speeds troubleshooting, and helps energy/comfort optimization.",
            dataset_label="Appliances-energy / building telemetry style stream (hooks)",
            dataset_notes="Drop ./data/energy_thermal_ops.csv. Fallback simulates occupancy regimes and thermal sensor faults.",
            input_columns=[
                "outdoor_temp",
                "indoor_temp",
                "hvac_signal",
                "occupancy_flag",
                "power_kw",
            ],
            target_column="indoor_temp",
            time_column="timestamp",
            capabilities=[
                "Physics-informed forecasting",
                "Uncertainty bands",
                "Anomaly ensemble",
                "Explainability",
            ],
            feature_story=[
                "Indoor temp depends on weather + occupancy + HVAC",
                "Physics matters because impossible jumps create wrong interventions",
            ],
            bva=BVAConfig(75, 4800, 220, 7200, 0.28, 0.66, 0.59),
            loader=lambda n: local_or_fallback(
                "data/energy_thermal_ops.csv", gen_energy, n
            ),
            model_builder=build_energy_models,
            step_fn=step_energy,
        ),
    }


# ============================================================
# Runtime state + processing
# ============================================================
def _warmup_supply(
    sc: "Scenario", df: pd.DataFrame, models: dict[str, Any], n_steps: int = 30
) -> None:
    """Pre-train federated models on the first n_steps rows (silent, no history appended)."""
    warmup_opts = {"sync_interval": 14}
    try:
        dlist = sorted(pd.to_datetime(df["date"]).unique())
        for wi in range(min(n_steps, len(dlist))):
            sc.step_fn(df, wi, models, warmup_opts)
    except Exception:
        pass  # warmup failures are non-fatal


def init_runtime(sc: Scenario, use_physics: bool, replay_rows: int) -> None:
    base = f"rt__{sc.key}"
    if st.session_state.get(f"{base}__inited", False):
        return
    clear_runtime_issues(sc.key)
    try:
        df = sc.loader(replay_rows).copy()
    except Exception as exc:
        record_runtime_issue(sc.key, "loader", exc)
        raise
    if sc.time_column in df.columns:
        try:
            df[sc.time_column] = pd.to_datetime(df[sc.time_column])
        except Exception:
            record_runtime_note(
                sc.key,
                "loader.parse_time",
                f"Could not parse `{sc.time_column}` as datetime.",
            )
    st.session_state[f"{base}__df"] = df.reset_index(drop=True)
    try:
        st.session_state[f"{base}__models"] = sc.model_builder(use_physics)
    except Exception as exc:
        record_runtime_issue(sc.key, "model_builder", exc)
        st.session_state[f"{base}__models"] = {}
    st.session_state[f"{base}__history"] = pd.DataFrame()
    st.session_state[f"{base}__idx"] = 0
    st.session_state[f"{base}__paused"] = True
    st.session_state[f"{base}__explain"] = {}
    st.session_state[f"{base}__drift"] = 0.0
    st.session_state[f"{base}__inited"] = True

    # Silent warmup for federated scenario: pre-train models on first 30 steps
    # so local/global predictions diverge visibly from step 1.
    if sc.key == "supply_chain":
        _warmup_supply(sc, st.session_state[f"{base}__df"], st.session_state[f"{base}__models"])

    add_timeline(sc.key, "Scenario initialized")


def reset_runtime(sc: Scenario, use_physics: bool, replay_rows: int) -> None:
    base = f"rt__{sc.key}"
    for k in list(st.session_state.keys()):
        if k.startswith(base) or k == f"timeline__{sc.key}":
            del st.session_state[k]
    init_runtime(sc, use_physics, replay_rows)


def append_history(sc: Scenario, payload: dict[str, Any]) -> None:
    base = f"rt__{sc.key}"
    hist = st.session_state.get(f"{base}__history", pd.DataFrame())
    if "record" in payload:
        new_df = pd.DataFrame([payload["record"]])
    else:
        new_df = pd.DataFrame(payload.get("records", []))
    st.session_state[f"{base}__history"] = pd.concat([hist, new_df], ignore_index=True)


def process_steps(sc: Scenario, n_steps: int, opts: dict[str, Any]) -> None:
    base = f"rt__{sc.key}"
    df = st.session_state[f"{base}__df"]
    models = st.session_state[f"{base}__models"]
    idx = int(st.session_state[f"{base}__idx"])

    # for supply chain, index is unique-date index
    if sc.key == "supply_chain":
        total_units = len(sorted(pd.to_datetime(df["date"]).unique()))
    else:
        total_units = len(df)

    for _ in range(n_steps):
        if idx >= total_units:
            st.session_state[f"{base}__paused"] = True
            add_timeline(sc.key, "Replay reached end of dataset")
            break
        try:
            out = sc.step_fn(df, idx, models, opts)
        except Exception as exc:
            record_runtime_issue(sc.key, f"step_fn[{sc.key}] row={idx}", exc)
            add_timeline(sc.key, f"Replay step error at row {idx} (skipped)", "warn")
            idx += 1
            st.session_state[f"{base}__idx"] = idx
            continue
        if not isinstance(out, dict):
            record_runtime_note(
                sc.key,
                f"step_fn[{sc.key}] row={idx}",
                "Step function returned non-dict payload.",
            )
            idx += 1
            st.session_state[f"{base}__idx"] = idx
            continue
        append_history(sc, out)
        for warning in out.get("warnings", []):
            record_runtime_note(sc.key, f"step[{sc.key}]", str(warning))
        if out.get("event"):
            add_timeline(sc.key, str(out["event"]))
        if out.get("record", {}).get("event"):
            add_timeline(sc.key, out["record"]["event"], "warn")
        for rec in out.get("records", []):
            if rec.get("event"):
                add_timeline(sc.key, rec["event"], "warn")
        st.session_state[f"{base}__explain"] = out.get("explain", {}) or {}
        idx += 1
        st.session_state[f"{base}__idx"] = idx

    hist = st.session_state.get(f"{base}__history", pd.DataFrame())
    drift = light_drift_score(hist)
    if drift > 0.75 and st.session_state.get(f"{base}__drift", 0.0) <= 0.75:
        add_timeline(sc.key, "Potential concept drift detected (light monitor)", "warn")
    st.session_state[f"{base}__drift"] = drift


def scenario_guided_steps(sc_key: str) -> int:
    return {
        "manufacturing": 36,
        "supply_chain": 20,
        "sales": 28,
        "clinical": 24,
        "automotive": 60,   # 1Hz data — need more steps to see tailgating drift
        "hr": 120,          # 1-min data — need ~2h window to see attack patterns
        "energy": 36,
    }.get(sc_key, 20)


def run_guided_kickoff(sc: Scenario, opts: dict[str, Any]) -> None:
    reset_runtime(sc, opts["use_physics"], opts["replay_rows"])
    warmup = min(max(6, scenario_guided_steps(sc.key)), int(opts["replay_rows"]))
    process_steps(sc, warmup, opts)
    base = f"rt__{sc.key}"
    st.session_state[f"{base}__paused"] = True
    add_timeline(
        sc.key,
        f"Guided kickoff processed {warmup} steps. Review KPIs and charts, then continue replay.",
    )


def render_runtime_issues_panel(sc: Scenario) -> None:
    issues = runtime_issues(sc.key)
    with st.expander(
        "Runtime diagnostics (errors & degraded paths)", expanded=bool(issues)
    ):
        if not issues:
            st.caption(
                "No runtime issues recorded for this scenario in the current session."
            )
            return
        err_count = len([i for i in issues if i.get("severity") == "error"])
        st.markdown(
            f"<div class='panel-note'><strong>{len(issues)}</strong> runtime issues recorded "
            f"({err_count} errors). Fix recurring scopes first.</div>",
            unsafe_allow_html=True,
        )
        rows = []
        for item in reversed(issues[-12:]):
            rows.append(
                {
                    "time": item.get("ts", ""),
                    "severity": item.get("severity", ""),
                    "scope": item.get("scope", ""),
                    "message": item.get("message", ""),
                }
            )
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        with st.expander("Recent traces", expanded=False):
            for item in reversed(issues[-5:]):
                if item.get("trace"):
                    st.code(
                        f"[{item.get('ts')}] {item.get('scope')}\n{item.get('trace')}",
                        language="python",
                    )


# ============================================================
# UI rendering
# ============================================================
def sidebar(scs: dict[str, Scenario]) -> (str, dict[str, Any]):
    st.sidebar.markdown(
        """
        <div class='guide-card'>
          <div class='guide-title'>flow-ml Studio</div>
          <div style='color:#d6ece8;font-size:.85rem;'>Streaming ML control room demo with explicit fallback/runtime diagnostics.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    keys = list(scs.keys())
    labels = [f"{scs[k].icon} {scs[k].title}" for k in keys]
    label = st.sidebar.selectbox(
        "Scenario", labels, help="Select an operational replay scenario."
    )
    key = keys[labels.index(label)]

    st.sidebar.markdown("---")
    persona = st.sidebar.radio(
        "Workspace mode",
        ["Operator", "Data Scientist", "Executive"],
        horizontal=False,
        help="Presets for how much detail and control surface to show.",
    )

    preset_defaults = {
        "Operator": {
            "replay_rows": 1000,
            "chart_window": 140,
            "step_size": 3,
            "auto_play": True,
            "auto_ms": 700,
            "use_physics": True,
            "exec_mode": False,
            "story_mode": True,
        },
        "Data Scientist": {
            "replay_rows": 1600,
            "chart_window": 220,
            "step_size": 5,
            "auto_play": False,
            "auto_ms": 500,
            "use_physics": True,
            "exec_mode": False,
            "story_mode": False,
        },
        "Executive": {
            "replay_rows": 800,
            "chart_window": 120,
            "step_size": 4,
            "auto_play": True,
            "auto_ms": 900,
            "use_physics": True,
            "exec_mode": True,
            "story_mode": False,
        },
    }
    defaults = preset_defaults[persona]
    supports_physics = scenario_supports_physics(scs[key])

    playback_expanded = True
    with st.sidebar.expander("Playback", expanded=playback_expanded):
        if persona == "Operator":
            step_size = st.slider(
                "Replay speed (rows/step)", 1, 12, defaults["step_size"]
            )
            chart_window = st.slider(
                "Chart window", 60, 240, defaults["chart_window"], 10
            )
            auto_play = st.toggle("Auto-play", defaults["auto_play"])
            auto_ms = st.slider(
                "Auto-play interval (ms)",
                300,
                2000,
                defaults["auto_ms"],
                50,
                disabled=not auto_play,
            )
            replay_rows = defaults["replay_rows"]
            st.caption(
                "Operator mode hides advanced replay controls. Use Advanced for full tuning."
            )
        else:
            replay_rows = st.slider(
                "Replay rows", 200, 5000, defaults["replay_rows"], 100
            )
            chart_window = st.slider(
                "Chart window", 50, 600, defaults["chart_window"], 10
            )
            step_size = st.slider("Rows per step", 1, 25, defaults["step_size"])
            auto_play = st.toggle("Auto-play", defaults["auto_play"])
            auto_ms = st.slider(
                "Auto-play interval (ms)",
                200,
                3000,
                defaults["auto_ms"],
                50,
                disabled=not auto_play,
            )
        st.caption(
            "Tip: use `Guided kickoff` above the charts to preload a meaningful replay slice."
        )

    with st.sidebar.expander("Experience", expanded=True):
        use_physics = st.toggle(
            "Enable physics guard",
            defaults["use_physics"] if supports_physics else False,
            disabled=not supports_physics,
            help="Available for manufacturing, automotive, and energy scenarios.",
        )
        exec_mode = st.toggle("Executive summary mode", defaults["exec_mode"])
        story_mode = st.toggle("Story mode hints", defaults["story_mode"])

    with st.sidebar.expander(
        "Advanced", expanded=(key == "supply_chain" and persona != "Operator")
    ):
        if persona == "Operator":
            replay_rows = st.slider("Replay rows", 200, 5000, replay_rows, 100)
            st.caption(
                "Advanced replay controls are hidden in Operator mode by default."
            )
        if key == "supply_chain":
            sync_interval = st.slider("Federated sync interval", 5, 60, 14)
            st.caption("Only impacts federated demand replay.")
        else:
            sync_interval = 14
            st.caption("No advanced scenario-specific controls for this scenario.")

    st.sidebar.markdown("---")
    if st.sidebar.button("Reset selected scenario", use_container_width=True):
        reset_runtime(scs[key], use_physics, replay_rows)
        st.rerun()
    if st.sidebar.button("Reset all", use_container_width=True):
        for k in list(st.session_state.keys()):
            if k.startswith("rt__") or k.startswith("timeline__"):
                del st.session_state[k]
        st.rerun()

    st.session_state["ui__persona"] = persona

    return key, {
        "replay_rows": replay_rows,
        "chart_window": chart_window,
        "step_size": step_size,
        "auto_play": auto_play,
        "auto_ms": auto_ms,
        "use_physics": use_physics,
        "exec_mode": exec_mode,
        "story_mode": story_mode,
        "sync_interval": sync_interval,
        "persona": persona,
    }


def render_header(sc: Scenario) -> None:
    st.markdown(
        f"<div class='hero'><h1>{sc.icon} {sc.title}</h1><p>{sc.domain} • {sc.dataset_label}</p></div>",
        unsafe_allow_html=True,
    )
    render_runtime_badges(sc)
    st.markdown(
        "".join([f"<span class='pill'>{c}</span>" for c in sc.capabilities]),
        unsafe_allow_html=True,
    )


def render_status_strip(sc: Scenario) -> None:
    status, _, availability = scenario_runtime_status(sc)
    issues = runtime_issues(sc.key)
    err_count = len([i for i in issues if i.get("severity") == "error"])
    warn_count = len([i for i in issues if i.get("severity") != "error"])
    parts = [
        f"<span class='status-badge {'ok' if status == 'healthy' else ('warn' if status in {'partial', 'uninitialized'} else 'bad')}'>Runtime: {status}</span>",
        f"<span class='status-badge'>Issues: {len(issues)} ({err_count} errors)</span>",
    ]
    if availability:
        parts.append(
            f"<span class='status-badge'>{sum(availability.values())}/{len(availability)} model slots active</span>"
        )
    if FLOWML_IMPORTS_AVAILABLE:
        parts.append("<span class='status-badge ok'>flow-ml imports OK</span>")
    else:
        parts.append(
            "<span class='status-badge bad'>flow-ml imports unavailable</span>"
        )
    st.markdown("".join(parts), unsafe_allow_html=True)
    if warn_count and not err_count:
        st.caption(
            "Some degraded paths were used during replay. Open Diagnostics for details."
        )


def render_problem(sc: Scenario) -> None:
    c1, c2 = st.columns([1.35, 1])
    with c1:
        with st.container(border=True):
            st.subheader("What problem is this solving?")
            st.write(sc.problem)
            st.markdown("**Why the output matters**")
            st.write(sc.why_matters)
    with c2:
        with st.container(border=True):
            st.subheader("Input stream & data realism")
            st.markdown(f"**Dataset:** {sc.dataset_label}")
            st.caption(sc.dataset_notes)
            st.markdown(f"- **Time column:** `{sc.time_column}`")
            if sc.target_column:
                st.markdown(f"- **Target:** `{sc.target_column}`")
            st.markdown("- **Inputs:**")
            for c in sc.input_columns:
                st.markdown(f"  - `{c}`")
            st.markdown("**Why these inputs matter**")
            for s in sc.feature_story:
                st.markdown(f"- {s}")


def render_controls_strip(sc: Scenario, opts: dict[str, Any]) -> None:
    base = f"rt__{sc.key}"
    c1, c2, c3, c4, c5, c6 = st.columns([1, 1, 1, 1.05, 1.2, 2.0])
    with c1:
        if st.button("▶ Play", use_container_width=True, type="primary"):
            st.session_state[f"{base}__paused"] = False
    with c2:
        if st.button("⏸ Pause", use_container_width=True):
            st.session_state[f"{base}__paused"] = True
    with c3:
        if st.button("⏭ Step", use_container_width=True):
            process_steps(sc, opts["step_size"], opts)
    with c4:
        if st.button("⏮ Reset replay", use_container_width=True):
            reset_runtime(sc, opts["use_physics"], opts["replay_rows"])
            st.rerun()
    with c5:
        if st.button("🎬 Guided kickoff", use_container_width=True):
            run_guided_kickoff(sc, opts)
            st.rerun()
    with c6:
        st.markdown(
            "<div class='focus-note'><strong>Focus:</strong> Start replay, watch KPI cards, "
            "then inspect the main chart and action panel.</div>",
            unsafe_allow_html=True,
        )


def render_guided_playbook(sc: Scenario) -> None:
    playbooks = {
        "manufacturing": [
            "Click `Guided kickoff` to preload wear + glitch behavior.",
            "Watch anomaly and defect probability rise before label confirmation.",
            "Check the explainability panel to confirm temperature/vibration drivers.",
            "Use timeline + actions panel for operator response sequence.",
        ],
        "supply_chain": [
            "Kick off replay and compare `local_pred` vs `global_pred` by region.",
            "Watch disagreement (`sigma`) as uncertainty before federated sync.",
            "Inspect sync events in the timeline and demand shocks in diagnostics.",
            "Use the value tab to stress-test assumptions for planning impact.",
        ],
    }
    steps = playbooks.get(
        sc.key,
        [
            "Run `Guided kickoff` to preload a representative replay segment.",
            "Read KPI cards first (anomaly / risk / uncertainty / runtime).",
            "Inspect the main chart and explainability panel before acting.",
            "Open Diagnostics to verify runtime health and fallback/degraded paths.",
        ],
    )
    html = [
        "<div class='guide-card'><div class='guide-title'>Guided walk-through</div>"
    ]
    html.extend(
        [
            f"<div style='margin:.25rem 0;color:#2c3e3a;'>{i + 1}. {step}</div>"
            for i, step in enumerate(steps)
        ]
    )
    html.append("</div>")
    st.markdown("".join(html), unsafe_allow_html=True)


def render_story(sc: Scenario) -> None:
    hints = {
        "manufacturing": "Watch rising vibration, anomaly spikes, and physics violations. This simulates tool wear + sensor glitches before defects appear.",
        "supply_chain": "Compare local vs global forecasts by region. Their disagreement acts as a practical uncertainty proxy before each sync.",
        "sales": "Look for a conversion collapse and refund surge. Predictive anomaly catches incidents relative to expected baseline, not static thresholds.",
        "clinical": "Confidence matters as much as predicted class. Low-confidence predictions should trigger human review.",
        "automotive": "Risk spikes should align with low TTC and high relative speed. Physics checks reduce false alarms from telemetry glitches.",
        "hr": "Explainability is essential here—teams need transparent signals for staffing and support decisions.",
        "energy": "This is the Ghost-in-the-Machine showcase: uncertainty + anomaly + physics guard in one operational loop.",
    }
    st.markdown(
        f"<div class='small-muted'><strong>Story mode:</strong> {hints.get(sc.key, '')}</div>",
        unsafe_allow_html=True,
    )


def render_kpis(sc: Scenario) -> None:
    base = f"rt__{sc.key}"
    hist = st.session_state.get(f"{base}__history", pd.DataFrame())
    df = st.session_state[f"{base}__df"]
    idx = int(st.session_state.get(f"{base}__idx", 0))
    drift = float(st.session_state.get(f"{base}__drift", 0.0))
    total = (
        len(sorted(pd.to_datetime(df["date"]).unique()))
        if sc.key == "supply_chain"
        else len(df)
    )

    latest = hist.iloc[-1] if not hist.empty else pd.Series(dtype=float)
    anomaly = clip_display(latest.get("anomaly_score", np.nan), lo=0.0, hi=1.0)
    conf = clip_display(latest.get("confidence", np.nan), lo=0.0, hi=1.0)
    sigma = clip_display(latest.get("sigma", np.nan), lo=0.0, hi=1000.0)
    risk = clip_display(
        latest.get("risk_score", latest.get("defect_prob", np.nan)), lo=0.0, hi=1.0
    )
    violation = clip_display(latest.get("violation", np.nan), lo=0.0, hi=100.0)
    mae = rolling_mae(hist)
    mae = clip_display(mae, lo=0.0, hi=1000.0)
    runtime_status, _, availability = scenario_runtime_status(sc)
    runtime_missing = (
        0 if not availability else len([v for v in availability.values() if not v])
    )
    template = scenario_template(sc)
    persona = st.session_state.get("ui__persona", "Operator")

    if persona == "Operator":
        cols = st.columns(4)
        cols[0].metric(
            "Progress", f"{(idx / total if total else 0):.0%}", f"{idx}/{total}"
        )
        if template == "federated":
            latest_y = clip_display(latest.get("y", np.nan), lo=0.0, hi=10000.0)
            sigma_pct = np.nan
            if pd.notna(sigma) and pd.notna(latest_y) and latest_y > 1e-6:
                sigma_pct = clip_display(float(sigma) / float(latest_y), lo=0.0, hi=2.0)
            cols[1].metric("Demand", with_unit(latest_y, "units/day"))
            cols[2].metric("Disagreement", with_unit(sigma, "units/day"))
            cols[3].metric(
                "Disagreement %", "—" if pd.isna(sigma_pct) else fmt_percent(sigma_pct)
            )
        elif template == "classification":
            cols[1].metric("Risk", sane_metric_text(risk, kind="pct", lo=0.0, hi=1.0))
            cols[2].metric(
                "Confidence", sane_metric_text(conf, kind="pct", lo=0.0, hi=1.0)
            )
            cols[3].metric(
                "Runtime",
                "Real"
                if runtime_status == "healthy"
                else ("Mixed" if runtime_status == "partial" else "Fallback"),
            )
        else:
            cols[1].metric(
                "Anomaly", sane_metric_text(anomaly, kind="float", lo=0.0, hi=1.0)
            )
            if pd.notna(conf):
                cols[2].metric(
                    "Confidence", sane_metric_text(conf, kind="pct", lo=0.0, hi=1.0)
                )
            elif pd.notna(sigma):
                cols[2].metric(
                    "Uncertainty",
                    sane_metric_text(sigma, kind="float", lo=0.0, hi=1000.0),
                )
            else:
                cols[2].metric("Signal", "Live")
            cols[3].metric(
                "Risk / Prob.", sane_metric_text(risk, kind="pct", lo=0.0, hi=1.0)
            )
        return

    cols = st.columns(6)
    cols[0].metric(
        "Replay Progress", f"{(idx / total if total else 0):.0%}", f"{idx}/{total}"
    )
    if template == "federated":
        latest_y = clip_display(latest.get("y", np.nan), lo=0.0, hi=10000.0)
        local_pred = clip_display(latest.get("local_pred", np.nan), lo=0.0, hi=10000.0)
        global_pred = clip_display(
            latest.get("global_pred", np.nan), lo=0.0, hi=10000.0
        )
        cols[1].metric("Demand (latest)", with_unit(latest_y, "units/day"))
        cols[2].metric("Local pred", with_unit(local_pred, "units/day"))
        cols[3].metric("Global pred", with_unit(global_pred, "units/day"))
    elif template == "classification":
        cols[1].metric(
            "Anomaly", sane_metric_text(anomaly, kind="float", lo=0.0, hi=1.0)
        )
        cols[2].metric("Confidence", sane_metric_text(conf, kind="pct", lo=0.0, hi=1.0))
        cols[3].metric(
            "Risk / Prob.", sane_metric_text(risk, kind="pct", lo=0.0, hi=1.0)
        )
    else:
        cols[1].metric(
            "Anomaly", sane_metric_text(anomaly, kind="float", lo=0.0, hi=1.0)
        )
        if pd.notna(conf):
            cols[2].metric(
                "Confidence", sane_metric_text(conf, kind="pct", lo=0.0, hi=1.0)
            )
        elif pd.notna(sigma):
            cols[2].metric(
                "Uncertainty (σ)",
                sane_metric_text(sigma, kind="float", lo=0.0, hi=1000.0),
            )
        else:
            cols[2].metric("Signal", "Live")
        cols[3].metric(
            "Risk / Prob.", sane_metric_text(risk, kind="pct", lo=0.0, hi=1.0)
        )
    if runtime_status == "healthy":
        cols[4].metric("Runtime", "Real", "flow-ml")
    elif runtime_status == "partial":
        cols[4].metric("Runtime", "Mixed", f"{runtime_missing} fallback")
    else:
        cols[4].metric("Runtime", "Fallback", "heuristic")
    if template == "federated":
        sigma_pct = np.nan
        latest_y = clip_display(latest.get("y", np.nan), lo=0.0, hi=10000.0)
        if pd.notna(sigma) and pd.notna(latest_y) and latest_y > 1e-6:
            sigma_pct = clip_display(float(sigma) / float(latest_y), lo=0.0, hi=2.0)
        cols[5].metric(
            "Disagreement",
            with_unit(sigma, "units/day"),
            "—" if pd.isna(sigma_pct) else f"{fmt_percent(sigma_pct)} of demand",
        )
    elif pd.notna(violation):
        cols[5].metric(
            "Physics Violation",
            sane_metric_text(violation, kind="float", lo=0.0, hi=100.0),
        )
    else:
        delta_txt = (
            "Watch"
            if drift > 0.7
            else ("—" if pd.isna(mae) else f"MAE {sane_metric_text(mae)}")
        )
        cols[5].metric(
            "Drift / MAE", sane_metric_text(drift, lo=0.0, hi=1.0), delta_txt
        )


def render_charts(sc: Scenario, chart_window: int) -> None:
    base = f"rt__{sc.key}"
    hist = (
        st.session_state.get(f"{base}__history", pd.DataFrame())
        .tail(chart_window)
        .copy()
    )
    expl = st.session_state.get(f"{base}__explain", {}) or {}
    runtime_status, notes, availability = scenario_runtime_status(sc)
    template = scenario_template(sc)

    left, right = st.columns([2.2, 1])
    with left:
        with st.container(border=True):
            if template == "federated":
                st.subheader("Regional demand and federated predictions")
                st.caption(
                    "Units/day. Compare local vs global prediction alignment by replay date/region."
                )
            elif template == "classification":
                st.subheader("Risk / confidence trend")
                st.caption(
                    "Prioritize confidence and risk trends over single-step labels."
                )
            else:
                st.subheader("Live signal, forecast & confidence")
            if runtime_status != "healthy":
                st.caption(
                    f"Runtime mode: {runtime_status}. {notes[0] if notes else ''}"
                )
            source_badges = []
            if availability:
                pred_slot = availability.get(
                    "pipe", availability.get("forecast", False)
                )
                if any(k in availability for k in ["pipe", "forecast"]):
                    source_badges.append(
                        f"<span class='status-badge {'ok' if pred_slot else 'warn'}'>Forecast source: {'flow-ml' if pred_slot else 'fallback/disabled'}</span>"
                    )
                if "anomaly" in availability:
                    source_badges.append(
                        f"<span class='status-badge {'ok' if availability['anomaly'] else 'warn'}'>Anomaly source: {'flow-ml' if availability['anomaly'] else 'heuristic'}</span>"
                    )
                if "clf" in availability:
                    source_badges.append(
                        f"<span class='status-badge {'ok' if availability['clf'] else 'warn'}'>Classifier source: {'flow-ml' if availability['clf'] else 'heuristic'}</span>"
                    )
            if source_badges:
                st.markdown("".join(source_badges), unsafe_allow_html=True)
            if hist.empty:
                st.info("No data yet. Press ▶️ Play or ⏭ Step.")
            else:
                h = hist.copy()
                x_col = "ts" if "ts" in h.columns else h.columns[0]
                if template == "federated":
                    main_cols = [
                        c for c in ["y", "local_pred", "global_pred"] if c in h.columns
                    ]
                elif template == "classification":
                    main_cols = [
                        c
                        for c in ["confidence", "risk_score", "anomaly_score"]
                        if c in h.columns
                    ]
                else:
                    main_cols = [
                        c
                        for c in [
                            "y",
                            "pred",
                            "upper",
                            "lower",
                            "local_pred",
                            "global_pred",
                        ]
                        if c in h.columns
                    ]
                if main_cols:
                    for c in main_cols:
                        h[c] = pd.to_numeric(h[c], errors="coerce")
                    # Prevent single exploded values from flattening the chart.
                    for c in main_cols:
                        if h[c].notna().sum() >= 8:
                            q1 = h[c].quantile(0.01)
                            q99 = h[c].quantile(0.99)
                            if np.isfinite(q1) and np.isfinite(q99) and q99 >= q1:
                                h[c] = h[c].clip(lower=float(q1), upper=float(q99))
                    rendered = render_line_chart_card(
                        h,
                        x_col,
                        main_cols,
                        height=330,
                        y_title=scenario_axis_title(sc.key, "main"),
                    )
                    if not rendered:
                        st.dataframe(hist.tail(15), use_container_width=True)
                else:
                    st.dataframe(hist.tail(15), use_container_width=True)
                if template == "federated":
                    diag_cols = [c for c in ["sigma"] if c in h.columns]
                    if diag_cols:
                        st.caption("Federated disagreement (uncertainty proxy)")
                        render_line_chart_card(
                            h,
                            x_col,
                            diag_cols,
                            height=200,
                            y_title=scenario_axis_title(sc.key, "diag"),
                        )
                else:
                    diag_cols = [
                        c
                        for c in [
                            "anomaly_score",
                            "violation",
                            "confidence",
                            "risk_score",
                            "defect_prob",
                            "sigma",
                        ]
                        if c in h.columns
                    ]
                    if diag_cols:
                        st.caption("Diagnostics")
                        render_line_chart_card(
                            h,
                            x_col,
                            diag_cols,
                            height=220,
                            y_title=scenario_axis_title(sc.key, "diag"),
                        )

    with right:
        with st.container(border=True):
            if template == "federated":
                st.subheader("Federated context")
                if hist.empty:
                    st.caption("No replay events processed yet.")
                else:
                    latest = hist.iloc[-1]
                    region = latest.get("region", "—")
                    demand = clip_display(latest.get("y", np.nan), lo=0.0, hi=10000.0)
                    local_pred = clip_display(
                        latest.get("local_pred", np.nan), lo=0.0, hi=10000.0
                    )
                    global_pred = clip_display(
                        latest.get("global_pred", np.nan), lo=0.0, hi=10000.0
                    )
                    sigma = clip_display(latest.get("sigma", np.nan), lo=0.0, hi=1000.0)
                    st.markdown(f"**Region:** `{region}`")
                    c_a, c_b = st.columns(2)
                    c_a.metric("Demand", with_unit(demand, "units/day"))
                    c_b.metric("Disagreement", with_unit(sigma, "units/day"))
                    st.markdown(
                        f"- Local prediction: **{with_unit(local_pred, 'units/day')}**\n"
                        f"- Global prediction: **{with_unit(global_pred, 'units/day')}**\n"
                        f"- Interpretation: higher disagreement before sync implies lower confidence in shared planning signal."
                    )
            elif template == "classification":
                st.subheader("Triage summary")
                if hist.empty:
                    st.caption("No replay events processed yet.")
                else:
                    latest = hist.iloc[-1]
                    conf = clip_display(
                        latest.get("confidence", np.nan), lo=0.0, hi=1.0
                    )
                    risk = clip_display(
                        latest.get("risk_score", latest.get("defect_prob", np.nan)),
                        lo=0.0,
                        hi=1.0,
                    )
                    anomaly = clip_display(
                        latest.get("anomaly_score", np.nan), lo=0.0, hi=1.0
                    )
                    c_a, c_b = st.columns(2)
                    c_a.metric(
                        "Confidence", "—" if pd.isna(conf) else fmt_percent(conf)
                    )
                    c_b.metric("Risk", "—" if pd.isna(risk) else fmt_percent(risk))
                    if pd.notna(anomaly):
                        st.caption(f"Anomaly indicator: {anomaly:.2f}")
                    st.markdown(
                        "- Use confidence + risk trend together.\n"
                        "- Low confidence should route to human review.\n"
                        "- Treat this as decision support, not autonomous action."
                    )
            else:
                st.subheader("Why panel (Explainability)")
                if runtime_status == "fallback":
                    st.caption(
                        "Explanations may be heuristic when real model components are unavailable."
                    )
                if not expl:
                    st.caption(
                        "Explanations appear after enough learning or via fallback logic."
                    )
                elif "feat_z" in expl or "detector_scores" in expl:
                    # Two-section layout: detector scores + per-feature z-scores
                    det = expl.get("detector_scores", {})
                    fz = expl.get("feat_z", {})
                    if det:
                        st.caption("Anomaly detectors fired")
                        det_df = pd.DataFrame(
                            det.items(), columns=["detector", "score"]
                        ).sort_values("score", ascending=False)
                        render_bar_chart_card(det_df, "detector", "score", height=140)
                    if fz:
                        st.caption("Signal deviation from normal (z-score normalized)")
                        fz_df = pd.DataFrame(
                            fz.items(), columns=["feature", "z_norm"]
                        ).sort_values("z_norm", ascending=False)
                        render_bar_chart_card(fz_df, "feature", "z_norm", height=140)
                else:
                    edf = pd.DataFrame(
                        expl.items(), columns=["feature", "importance"]
                    ).sort_values("importance", ascending=False)
                    render_bar_chart_card(edf, "feature", "importance", height=250)
        with st.container(border=True):
            title = "Latest input / output snapshot"
            if template == "federated":
                title = "Latest region snapshot"
            elif template == "classification":
                title = "Latest patient/case snapshot"
            st.subheader(title)
            if hist.empty:
                st.caption("No replay events processed yet.")
            else:
                latest = hist.iloc[-1].to_dict()
                for key in ["pred", "local_pred", "global_pred", "upper", "lower"]:
                    if key in latest:
                        latest[key] = clip_display(latest[key], lo=-10000.0, hi=10000.0)
                for key in [
                    "sigma",
                    "confidence",
                    "risk_score",
                    "defect_prob",
                    "anomaly_score",
                ]:
                    if key in latest:
                        hi = (
                            1.0
                            if key
                            in {
                                "confidence",
                                "risk_score",
                                "defect_prob",
                                "anomaly_score",
                            }
                            else 1000.0
                        )
                        latest[key] = clip_display(latest[key], lo=0.0, hi=hi)
                preferred_orders = {
                    "federated": [
                        "ts",
                        "region",
                        "y",
                        "local_pred",
                        "global_pred",
                        "pred",
                        "sigma",
                        "promo_flag",
                        "lead_time_days",
                    ],
                    "classification": [
                        "ts",
                        "pred_class",
                        "y",
                        "confidence",
                        "risk_score",
                        "anomaly_score",
                        "temp_c",
                        "hr_bpm",
                        "rr_bpm",
                        "spo2_pct",
                        "lactate",
                        "absence_hours",
                        "overtime_hours",
                    ],
                    "forecast_anomaly": [
                        "ts",
                        "y",
                        "pred",
                        "upper",
                        "lower",
                        "sigma",
                        "anomaly_score",
                        "risk_score",
                        "defect_prob",
                        "violation",
                    ],
                }
                order = preferred_orders.get(template, [])
                ordered_keys = [k for k in order if k in latest] + [
                    k for k in latest.keys() if k not in order
                ]
                snap_rows = [
                    {
                        "field": snapshot_field_label(sc.key, k),
                        "value": snapshot_field_value(
                            sc.key, k, latest[k], format_snapshot_value
                        ),
                    }
                    for k in ordered_keys
                ]
                snap = pd.DataFrame(snap_rows)
                st.dataframe(
                    snap.head(14), use_container_width=True, height=320, hide_index=True
                )


def render_timeline_and_actions(sc: Scenario) -> None:
    base = f"rt__{sc.key}"
    hist = st.session_state.get(f"{base}__history", pd.DataFrame())
    c1, c2 = st.columns([1.2, 1])
    with c1:
        with st.container(border=True):
            st.subheader("Event timeline")
            items = timeline_items(sc.key)
            if not items:
                st.caption("No events yet.")
            for it in reversed(items[-10:]):
                st.markdown(
                    f"<div class='timeline-item'><strong>{it['msg']}</strong><br><span class='small-muted'>{it['ts']} • {it['sev']}</span></div>",
                    unsafe_allow_html=True,
                )
    with c2:
        with st.container(border=True):
            st.subheader("Operational actions (what to do now)")
            if hist.empty:
                st.markdown("- Start replay to generate recommendations.")
            else:
                latest = hist.iloc[-1]
                anomaly = (
                    float(latest.get("anomaly_score", 0.0) or 0.0)
                    if pd.notna(latest.get("anomaly_score", np.nan))
                    else 0.0
                )
                vio = (
                    float(latest.get("violation", 0.0) or 0.0)
                    if pd.notna(latest.get("violation", np.nan))
                    else 0.0
                )
                conf = latest.get("confidence", np.nan)
                risk = latest.get("risk_score", latest.get("defect_prob", np.nan))
                acts = []
                if vio > 1.0:
                    acts.append(
                        "Validate sensor/telemetry integrity before taking automated action (physics violation flagged)."
                    )
                if anomaly > 0.75:
                    acts.append(
                        "Escalate to the operational owner and compare against baseline forecast; investigate root cause."
                    )
                if pd.notna(risk) and float(risk) > 0.7:
                    acts.append(
                        "Trigger proactive intervention workflow for high-risk case/unit."
                    )
                if pd.notna(conf) and float(conf) < 0.55:
                    acts.append(
                        "Confidence is low — route for human review and gather more context."
                    )
                if not acts:
                    acts.append(
                        "No immediate intervention recommended. Continue monitoring drift and uncertainty."
                    )
                for a in acts:
                    st.markdown(f"- {a}")


def render_capabilities_why(sc: Scenario) -> None:
    with st.container(border=True):
        st.subheader("Why a user should care (capabilities mapped to value)")
        msgs = {
            "Streaming forecasting": "Learns continuously from changing patterns instead of waiting for batch retraining.",
            "Predictive anomaly detection": "Finds deviations from expected behavior, not just static threshold breaches.",
            "Physics-informed constraints": "Prevents impossible outputs from driving bad decisions.",
            "Explainability": "Shows which inputs drove the signal so operators can act faster and trust it.",
            "Online feature selection": "Keeps the model focused on the most relevant signals as the process evolves.",
            "Uncertainty bands": "Lets teams separate confident signals from noisy conditions.",
            "Federated learning": "Improves shared learning across sites while preserving local data autonomy.",
            "Regional vs global comparison": "Makes divergence visible and helps planners choose the right lens.",
            "Uncertainty via disagreement": "Local/global disagreement is a practical uncertainty proxy in distributed systems.",
            "Replay-based drift windows": "Lets teams validate behavior on real disruptions before production deployment.",
            "Online classification": "Updates risk decisions continuously on streaming data.",
            "Probability/confidence": "Enables safer escalation logic than hard labels alone.",
            "Anomaly scoring": "Creates a normalized prioritization signal for busy teams.",
            "Delayed-label realism": "Matches how outcomes actually arrive in operations.",
            "Risk scoring": "Turns predictions into actionable prioritization.",
        }
        c1, c2 = st.columns(2)
        left = sc.capabilities[: (len(sc.capabilities) + 1) // 2]
        right = sc.capabilities[(len(sc.capabilities) + 1) // 2 :]
        for col, caps in zip([c1, c2], [left, right]):
            with col:
                for cap in caps:
                    st.markdown(
                        f"**{cap}**  \\n{msgs.get(cap, 'Improves robustness, trust, or actionability in this use case.')}"
                    )


def render_bva(sc: Scenario) -> None:
    b = sc.bva
    with st.container(border=True):
        st.subheader("Business Value Analysis (BVA)")
        st.caption("Adjust assumptions to estimate monthly and annual value protected.")
        c1, c2, c3 = st.columns(3)
        with c1:
            ev = st.number_input(
                "Events / month", 0, 100000, b.events_per_month, 1, key=f"ev_{sc.key}"
            )
            cpe = st.number_input(
                "Cost per event (€)",
                0.0,
                10_000_000.0,
                float(b.cost_per_event_eur),
                100.0,
                key=f"cpe_{sc.key}",
            )
            prev = st.slider(
                "Prevention rate",
                0.0,
                1.0,
                float(b.prevention_rate),
                0.01,
                key=f"prev_{sc.key}",
            )
        with c2:
            fp = st.number_input(
                "False positive cost (€)",
                0.0,
                1_000_000.0,
                float(b.fp_cost_eur),
                50.0,
                key=f"fp_{sc.key}",
            )
            fn = st.number_input(
                "False negative cost (€)",
                0.0,
                10_000_000.0,
                float(b.fn_cost_eur),
                100.0,
                key=f"fn_{sc.key}",
            )
            prec = st.slider(
                "Precision", 0.0, 1.0, float(b.precision), 0.01, key=f"prec_{sc.key}"
            )
        with c3:
            rec = st.slider(
                "Recall", 0.0, 1.0, float(b.recall), 0.01, key=f"rec_{sc.key}"
            )
            hrs = st.slider(
                "Ops hours saved / month", 0, 500, 24, 1, key=f"hrs_{sc.key}"
            )
            rate = st.number_input(
                "Hourly rate (€)", 0.0, 1000.0, 85.0, 5.0, key=f"rate_{sc.key}"
            )

        caught = ev * rec
        value = caught * cpe * prev
        fp_count = max(0.0, (caught / max(prec, 1e-6)) - caught)
        fp_burden = fp_count * fp
        missed = max(0.0, ev - caught)
        miss_burden = missed * fn * (1 - prev) * 0.1
        labor = hrs * rate
        monthly_net = value + labor - fp_burden - miss_burden
        annual_net = monthly_net * 12

        d1, d2, d3, d4 = st.columns(4)
        d1.metric("Value protected / month", fmt_money(value))
        d2.metric("FP burden / month", fmt_money(fp_burden))
        d3.metric("Labor savings / month", fmt_money(labor))
        d4.metric("Estimated net / month", fmt_money(monthly_net))
        st.markdown(f"**Estimated annual net impact:** {fmt_money(annual_net)}")
        with st.expander("Assumptions and caveats"):
            st.markdown(
                "- Directional estimate, not finance-grade ROI.\n"
                "- Replace precision/recall assumptions with measured values from replay or pilots.\n"
                "- In regulated domains, keep a human in the loop and apply governance controls."
            )


def render_exec_summary(sc: Scenario) -> None:
    base = f"rt__{sc.key}"
    hist = st.session_state.get(f"{base}__history", pd.DataFrame())
    drift = float(st.session_state.get(f"{base}__drift", 0.0))
    with st.container(border=True):
        st.subheader("Executive summary")
        if hist.empty:
            st.write(
                "Replay is ready. Start processing to generate live signals, anomaly alerts, confidence, and business-value estimates."
            )
            return
        latest = hist.iloc[-1]
        parts = []
        if pd.notna(latest.get("anomaly_score", np.nan)):
            parts.append(f"anomaly score **{float(latest['anomaly_score']):.2f}**")
        if pd.notna(latest.get("confidence", np.nan)):
            parts.append(f"confidence **{float(latest['confidence']):.0%}**")
        elif pd.notna(latest.get("sigma", np.nan)):
            parts.append(f"uncertainty σ **{float(latest['sigma']):.2f}**")
        risk = latest.get("risk_score", latest.get("defect_prob", np.nan))
        if pd.notna(risk):
            parts.append(f"risk/probability **{float(risk):.0%}**")
        if drift > 0.7:
            parts.append("**potential regime shift**")
        st.write(
            "Current stream status: "
            + (", ".join(parts) if parts else "live replay active")
            + "."
        )
        st.write(
            "Use this view for prioritization and triage. For regulated domains, keep human review in the decision loop."
        )


def render_operator_control_room(sc: Scenario, opts: dict[str, Any]) -> None:
    """Operator Control Room layout: KPI tiles, alarm queue, recommended actions. No charts."""
    base = f"rt__{sc.key}"
    hist = st.session_state.get(f"{base}__history", pd.DataFrame())

    # System status banner
    if hist.empty:
        status_txt = "INITIALIZING"
        status_css = "warn"
    else:
        latest = hist.iloc[-1]
        anomaly_val = float(latest.get("anomaly_score", 0.0) or 0.0) if pd.notna(
            latest.get("anomaly_score", np.nan)
        ) else 0.0
        if anomaly_val >= 1.0:
            status_txt = "🔴 CRITICAL"
            status_css = "bad"
        elif anomaly_val > 0.6:
            status_txt = "⚠ ALERT"
            status_css = "warn"
        else:
            status_txt = "● NORMAL"
            status_css = "ok"

    st.markdown(
        f"<div class='panel-note' style='text-align:center;padding:14px'>"
        f"<span style='font-size:1.1rem;font-weight:700'>SYSTEM STATUS&nbsp;&nbsp;"
        f"<span class='status-badge {status_css}'>{status_txt}</span></span></div>",
        unsafe_allow_html=True,
    )
    render_kpis(sc)
    render_timeline_and_actions(sc)


def render_executive_kpis(sc: Scenario) -> None:
    """Executive KPI tiles: anomalies caught, cost avoided, uptime, model health."""
    base = f"rt__{sc.key}"
    hist = st.session_state.get(f"{base}__history", pd.DataFrame())
    drift = float(st.session_state.get(f"{base}__drift", 0.0))

    if hist.empty:
        st.info(
            "Start replay to generate anomaly metrics and business value estimates.",
            icon="📊",
        )
        return

    # Anomaly count
    anom_col = "anomaly_score"
    anomaly_count = 0
    if anom_col in hist.columns:
        anomaly_count = int((hist[anom_col].fillna(0) > 0.7).sum())

    # Cost avoided (using BVA prevention_rate × cost_per_event)
    cost_avoided = anomaly_count * sc.bva.cost_per_event_eur * sc.bva.prevention_rate

    # Uptime % (fraction of steps with anomaly < 0.7)
    total_steps = max(1, len(hist))
    safe_steps = total_steps - anomaly_count
    uptime_pct = safe_steps / total_steps

    # MAE
    mae = rolling_mae(hist)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Anomalies Caught", str(anomaly_count))
    c2.metric("Cost Avoided", fmt_money(cost_avoided))
    c3.metric("Uptime", f"{uptime_pct:.1%}")
    drift_label = "HIGH" if drift > 0.7 else ("MEDIUM" if drift > 0.4 else "LOW")
    c4.metric(
        "Model Health",
        "Degraded" if drift > 0.7 else "Healthy",
        f"Drift: {drift_label}",
    )
    if not pd.isna(mae):
        st.caption(f"Rolling MAE (last 40 steps): {mae:.3f}")


def render_operate_tab(sc: Scenario, opts: dict[str, Any]) -> None:
    persona = opts.get("persona", "Data Scientist")
    if persona == "Operator":
        render_operator_control_room(sc, opts)
    elif persona == "Executive":
        render_executive_kpis(sc)
        render_exec_summary(sc)
    else:
        # Data Scientist — full layout
        _render_operate_tab(
            sc,
            opts,
            render_guided_playbook=render_guided_playbook,
            render_kpis=render_kpis,
            render_charts=render_charts,
            render_exec_summary=render_exec_summary,
            render_timeline_and_actions=render_timeline_and_actions,
        )


def render_diagnostics_tab(sc: Scenario) -> None:
    render_demo_health()
    _render_diagnostics_tab(
        sc,
        render_problem=render_problem,
        render_scenario_model_health=render_scenario_model_health,
        render_runtime_issues_panel=render_runtime_issues_panel,
        render_capabilities_why=render_capabilities_why,
    )


def render_value_tab(sc: Scenario, opts: dict[str, Any]) -> None:
    _render_value_tab(
        st,
        sc,
        opts,
        render_exec_summary=render_exec_summary,
        render_bva=render_bva,
    )


def auto_tick(sc: Scenario, opts: dict[str, Any]) -> None:
    _auto_tick(st, sc, opts, process_steps=process_steps)


# ============================================================
# Main app
# ============================================================
def main() -> None:
    inject_styles()
    scs = scenarios()
    selected, opts = sidebar(scs)
    sc = scs[selected]
    init_runtime(sc, opts["use_physics"], opts["replay_rows"])

    if not FLOWML_IMPORTS_AVAILABLE:
        st.error(
            "No flow-ml modules could be imported. The demo will not reflect the package "
            "behavior until imports are fixed.",
            icon="🚫",
        )
    render_header(sc)
    render_status_strip(sc)
    issues = runtime_issues(sc.key)
    if issues:
        err_count = len([i for i in issues if i.get("severity") == "error"])
        st.warning(
            f"This scenario has {len(issues)} recorded runtime issues ({err_count} errors). "
            "Open Diagnostics -> Runtime diagnostics for details.",
            icon="🩺",
        )
    render_controls_strip(sc, opts)
    if opts["story_mode"] and opts.get("persona", "Data Scientist") == "Data Scientist":
        render_story(sc)
    tabs = st.tabs(["Operate", "Diagnostics", "Value & Governance"])

    with tabs[0]:
        render_operate_tab(sc, opts)

    with tabs[1]:
        render_diagnostics_tab(sc)

    with tabs[2]:
        render_value_tab(sc, opts)

    auto_tick(sc, opts)


if __name__ == "__main__":
    main()
