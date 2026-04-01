import math
import os
import sys
import time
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
from demo.ui_helpers import (
    format_snapshot_value,
    render_line_chart_card,
)

try:
    import altair as alt
except Exception:
    alt = None


# ============================================================
# Local dev bootstrap + incre-ml import diagnostics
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
INCREML_IMPORT_ERRORS: dict[str, str] = {}


def _record_import_error(key: str, exc: Exception) -> None:
    INCREML_IMPORT_ERRORS[key] = f"{type(exc).__name__}: {exc}"


try:
    from incre_ml.anomaly import (
        AnomalyEnsemble,
        PredictiveAnomalyDetector,
        ZScoreDetector,
    )
except Exception as exc:
    _record_import_error("anomaly", exc)
    AnomalyEnsemble = PredictiveAnomalyDetector = ZScoreDetector = None

try:
    from incre_ml.base.physics import PhysicsInformedWrapper
except Exception as exc:
    _record_import_error("base.physics", exc)
    PhysicsInformedWrapper = None

try:
    from incre_ml.classification import HoeffdingTreeClassifier
except Exception as exc:
    _record_import_error("classification", exc)
    HoeffdingTreeClassifier = None

try:
    from incre_ml.compose import Pipeline
except Exception as exc:
    _record_import_error("compose", exc)
    Pipeline = None

try:
    from incre_ml.federated.ensemble import FederatedEnsemble
except Exception as exc:
    _record_import_error("federated", exc)
    FederatedEnsemble = None

try:
    from incre_ml.forecasting import BootstrappedRegressor, HoltWinters
except Exception as exc:
    _record_import_error("forecasting", exc)
    BootstrappedRegressor = HoltWinters = None

try:
    from incre_ml.linear import LinearRegression
except Exception as exc:
    _record_import_error("linear", exc)
    LinearRegression = None

try:
    from incre_ml.physics.thermal import NewtonCoolingConstraint
except Exception as exc:
    _record_import_error("physics.thermal", exc)
    NewtonCoolingConstraint = None

try:
    from incre_ml.preprocessing import SelectKBest, StandardScaler
except Exception as exc:
    _record_import_error("preprocessing", exc)
    SelectKBest = StandardScaler = None

try:
    from incre_ml.stats.running import RunningStatistics
except Exception as exc:
    _record_import_error("stats", exc)
    RunningStatistics = None  # type: ignore[assignment,misc]

try:
    from incre_ml.anomaly.industrial import CUSUMDetector
except Exception as exc:
    _record_import_error("cusum", exc)
    CUSUMDetector = None

try:
    from incre_ml.control.policies import EpsilonGreedyBandit
except Exception as exc:
    _record_import_error("control", exc)
    EpsilonGreedyBandit = None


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
INCREML_IMPORTS_AVAILABLE = any(IMPORT_HEALTH.values())

REPLAY_ROWS = 1200


# ============================================================
# Data classes
# ============================================================
@dataclass
class Scenario:
    key: str
    title: str
    icon: str
    domain: str
    task_type: str
    dataset_label: str
    input_columns: list[str]
    target_column: str | None
    time_column: str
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


def add_timeline(s_key: str, msg: str, sev: str = "info") -> None:
    _add_timeline(st, s_key, msg, sev)


def timeline_items(s_key: str) -> list[dict[str, str]]:
    return _timeline_items(st, s_key)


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
    region_profiles = {
        "North": {"base": 600, "promo_mult": 2.0, "weekend_boost": 0.15, "noise": 8},
        "South": {"base": 400, "promo_mult": 0.5, "weekend_boost": 0.0, "noise": 4},
        "East":  {"base": 500, "promo_mult": 1.0, "weekend_boost": 0.08, "noise": 6},
    }
    for ri, (region, profile) in enumerate(region_profiles.items()):
        base = float(profile["base"])
        dem = (
            base
            + 60 * np.sin(np.arange(n) * 2 * np.pi / 7)
            + rng.normal(0, float(profile["noise"]), n)
        )
        if region == "East":
            dem += 80 * np.sin(np.arange(n) * 2 * np.pi / 365)
        dow = np.array([dates[i].dayofweek for i in range(n)])
        weekend_mask = dow >= 5
        dem += float(profile["weekend_boost"]) * base * weekend_mask
        dem[int(n * 0.45) : int(n * 0.5)] *= 0.75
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
    speed_base = 100 + 8 * np.sin(t * 2 * np.pi / 300) + rng.normal(0, 2.0, n)
    d0 = int(n * 0.55)
    drift_ramp = np.zeros(n)
    if d0 < n:
        drift_ramp[d0:] = np.linspace(0, 1, n - d0)
    headway = np.clip(2.0 - drift_ramp * 1.2 + rng.normal(0, 0.12, n), 0.2, 8.0)
    accel = np.zeros(n)
    for i in range(1, n):
        raw = 0.85 * accel[i - 1] + rng.normal(0, 0.8)
        accel[i] = float(np.clip(raw, -10.0, 10.0))
    brake_prob = 0.005 + drift_ramp * 0.02
    brake_idx = rng.random(n) < brake_prob
    accel[brake_idx] = rng.uniform(-9.5, -7.0, size=brake_idx.sum())
    rel_speed = np.maximum(0.1, np.abs(accel) * 0.5 + drift_ramp * 3.0 + rng.normal(0, 0.8, n))
    ttc_s = np.clip(headway / np.maximum(rel_speed, 0.1), 0, 20)
    lane_change_prob = 0.02 + drift_ramp * 0.06
    lane_change = (rng.random(n) < lane_change_prob).astype(int)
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
    d0 = int(n * 0.55)
    drift_ramp = np.zeros(n)
    if d0 < n:
        drift_ramp[d0:] = np.linspace(0, 1, n - d0)
    request_rate = np.maximum(
        50.0,
        1000.0
        + 300.0 * np.sin(t * 2 * np.pi / 1440.0)
        + 100.0 * np.sin(t * 2 * np.pi / 10080.0)
        + rng.normal(0, 40, n),
    )
    latency = np.maximum(10.0, 45.0 + drift_ramp * 80.0 + rng.normal(0, 5.0, n))
    error_rate = np.clip(0.005 + drift_ramp * 0.08 + rng.normal(0, 0.003, n), 0, 1)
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


def gen_workforce_ops(n: int) -> pd.DataFrame:
    from incre_ml.simulation.generators.plant_workforce import PlantWorkforceGenerator

    gen = PlantWorkforceGenerator(total_steps=n, seed=42)
    ts = pd.date_range("2024-01-01", periods=n, freq="15min")
    rows = []
    for obs in gen:
        obs["timestamp"] = ts[obs["step"]]
        rows.append(obs)
    return pd.DataFrame(rows)


# ============================================================
# Model builders (incre-ml + fallbacks)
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
        "forecast": build_forecaster(False, 1440, False),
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


def build_workforce_models(_: bool) -> dict[str, Any]:
    lines = ("A", "B", "C", "D")
    models: dict[str, Any] = {"feat_stats": {}}

    # Per-line health anomaly detectors
    for line in lines:
        det = None
        if AnomalyEnsemble and CUSUMDetector and ZScoreDetector:
            try:
                det = AnomalyEnsemble(
                    {
                        "cusum": CUSUMDetector(threshold=5.0, drift=0.5),
                        "z": ZScoreDetector(feature_name=f"{line}_health"),
                    }
                )
            except Exception:
                det = None
        models[f"anomaly_{line}"] = det

    # Per-line health forecasters
    for line in lines:
        fc = None
        if HoltWinters and BootstrappedRegressor:
            try:
                fc = BootstrappedRegressor(
                    HoltWinters(season_length=96), n_models=5
                )
            except Exception:
                fc = None
        models[f"health_fc_{line}"] = fc

    # Allocation bandit
    bandit = None
    if EpsilonGreedyBandit:
        try:
            bandit = EpsilonGreedyBandit(
                actions=["balanced", "focus_healthy", "max_throughput", "quality_first"],
                epsilon=0.15,
            )
        except Exception:
            bandit = None
    models["bandit"] = bandit

    # Running cost stats
    if RunningStatistics:
        models["cost_stats"] = RunningStatistics()

    return models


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

    if abs(x["acceleration_ms2"]) > 10.0:
        violation = abs(x["acceleration_ms2"]) - 10.0

    ttc = x["ttc_s"]
    if ttc < 1.5:
        anomaly_base = 1.0
    elif ttc < 2.0:
        anomaly_base = 0.7 + (2.0 - ttc) / 0.5 * 0.3
    else:
        anomaly_base = max(0.0, (3.0 - ttc) / 1.0) * 0.3
    if x["lane_change"] and ttc < 2.0:
        anomaly_base = min(1.0, anomaly_base + 0.3)
    anomaly = clip01(anomaly_base)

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
        rec["event"] = "Physics bound exceeded: acceleration > 10 m/s\u00b2"
    elif anomaly >= 1.0:
        rec["event"] = "CRITICAL: TTC < 1.5s \u2014 collision risk"
    elif anomaly > 0.6:
        rec["event"] = "WARNING: TTC < 2.0s \u2014 following too close"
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
        rec["event"] = "ALERT: Auth failure spike \u2014 possible brute force attack"
    elif egress_z > 2.0:
        rec["event"] = "ALERT: Unusual data egress \u2014 possible exfiltration"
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


_LINES = ("A", "B", "C", "D")
_BASE_CREW = 12
_OVERTIME_RATE = 45.0  # $/hr
_IDLE_RATE = 30.0  # $/hr
_REVENUE_PER_UNIT = 12.0  # $/unit


def _allocate_workers(
    healths: dict[str, float],
    qualities: dict[str, float],
    throughputs: dict[str, float],
    statuses: dict[str, int],
    strategy: str,
    total_workers: int,
    rush_line: str | None,
) -> dict[str, int]:
    """Distribute workers across lines based on strategy."""
    running = [l for l in _LINES if statuses[l] < 2]
    if not running:
        return {l: 0 for l in _LINES}

    alloc: dict[str, float] = {}
    if strategy == "focus_healthy":
        total_h = sum(healths[l] for l in running) or 1.0
        for l in running:
            alloc[l] = (healths[l] / total_h) * total_workers
    elif strategy == "max_throughput":
        total_t = sum(throughputs[l] for l in running) or 1.0
        for l in running:
            alloc[l] = (throughputs[l] / total_t) * total_workers
    elif strategy == "quality_first":
        # Inverse quality: lower quality lines get more workers
        inv = {l: max(0.01, 1.0 - qualities[l]) for l in running}
        total_inv = sum(inv.values())
        for l in running:
            alloc[l] = (inv[l] / total_inv) * total_workers
    else:  # balanced
        per_line = total_workers / len(running)
        for l in running:
            alloc[l] = per_line

    # Rush order override: boost rush line by 25%
    if rush_line and rush_line in running:
        boost = total_workers * 0.05
        alloc[rush_line] = alloc.get(rush_line, 0.0) + boost
        # Subtract from others proportionally
        others = [l for l in running if l != rush_line]
        if others:
            per_other = boost / len(others)
            for l in others:
                alloc[l] = max(1.0, alloc.get(l, 0.0) - per_other)

    # Downed lines get 0
    result: dict[str, int] = {}
    for l in _LINES:
        if statuses[l] >= 2:
            result[l] = 0
        else:
            result[l] = max(1, int(round(alloc.get(l, 0.0))))
    return result


def step_workforce_ops(
    df: pd.DataFrame, idx: int, models: dict[str, Any], opts: dict[str, Any]
) -> dict[str, Any]:
    r = df.iloc[idx]
    ts = pd.to_datetime(r["timestamp"])
    warnings: list[str] = []

    # --- Phase 1: Sense ---
    healths: dict[str, float] = {}
    qualities: dict[str, float] = {}
    base_throughputs: dict[str, float] = {}
    statuses: dict[str, int] = {}
    anomaly_scores: dict[str, float] = {}
    health_preds: dict[str, float] = {}

    for line in _LINES:
        h = float(r[f"{line}_health"])
        q = float(r[f"{line}_quality"])
        tp = float(r[f"{line}_throughput"])
        st_val = int(r[f"{line}_status"])
        healths[line] = h
        qualities[line] = q
        base_throughputs[line] = tp
        statuses[line] = st_val

        # Anomaly detection on health
        det = models.get(f"anomaly_{line}")
        if det is not None:
            try:
                x_h = {f"{line}_health": h}
                anomaly_scores[line] = float(det.score_one(x_h))
                det.learn_one(x_h)
            except Exception:
                anomaly_scores[line] = 0.0
        else:
            anomaly_scores[line] = 0.0

        # Health forecast
        fc = models.get(f"health_fc_{line}")
        if fc is not None:
            try:
                x_fc = {f"{line}_health": h, "step": int(r["step"])}
                if hasattr(fc, "predict_with_uncertainty"):
                    pred_h, _ = fc.predict_with_uncertainty(x_fc)
                else:
                    pred_h = fc.predict_one(x_fc) or h
                health_preds[line] = float(pred_h) if pred_h is not None else h
                fc.learn_one(x_fc, h)
            except Exception:
                health_preds[line] = h
        else:
            health_preds[line] = h

    # --- Phase 2: Decide ---
    rush_order = bool(r.get("rush_order", False))
    rush_line = str(r["rush_order_line"]) if rush_order and pd.notna(r.get("rush_order_line")) else None
    total_workers = int(r.get("total_workers", 48))

    bandit = models.get("bandit")
    if bandit is not None:
        try:
            strategy = bandit.select_action()
        except Exception:
            strategy = "balanced"
    else:
        strategy = "balanced"

    crew_alloc = _allocate_workers(
        healths, qualities, base_throughputs, statuses, strategy, total_workers, rush_line
    )

    # --- Phase 3: Evaluate & Learn ---
    total_throughput = 0.0
    overtime_cost = 0.0
    idle_cost = 0.0
    throughput_loss = 0.0

    for line in _LINES:
        crew = crew_alloc[line]
        if statuses[line] >= 2:
            # Downed line: no throughput, idle cost for baseline crew
            idle_cost += _BASE_CREW * _IDLE_RATE * 0.25  # 15-min tick
            throughput_loss += base_throughputs[line] * _REVENUE_PER_UNIT * 0.25
        else:
            # Effective throughput with crew adjustment
            actual = base_throughputs[line]
            total_throughput += actual
            # Overtime: workers above baseline
            extra = max(0, crew - _BASE_CREW)
            overtime_cost += extra * _OVERTIME_RATE * 0.25

    total_cost = overtime_cost + idle_cost + throughput_loss

    # Bandit reward: throughput efficiency vs cost
    if bandit is not None:
        reward = total_throughput / (1.0 + total_cost / 1000.0)
        try:
            bandit.update(strategy, reward)
        except Exception:
            pass

    # Track cost stats
    cost_stats = models.get("cost_stats")
    if cost_stats is not None:
        try:
            cost_stats.update(total_cost)
        except Exception:
            pass

    # --- Phase 4: Output ---
    active_lines = sum(1 for l in _LINES if statuses[l] < 2)

    rec: dict[str, Any] = {
        "ts": ts,
        "active_lines": active_lines,
        "total_throughput": round(total_throughput, 1),
        "strategy": strategy,
        "overtime_cost": round(overtime_cost, 2),
        "idle_cost": round(idle_cost, 2),
        "throughput_loss": round(throughput_loss, 2),
        "total_cost": round(total_cost, 2),
        "rush_order": rush_order,
    }

    for line in _LINES:
        rec[f"{line}_health"] = round(healths[line], 4)
        rec[f"{line}_health_pred"] = round(health_preds[line], 4)
        rec[f"{line}_quality"] = round(qualities[line], 4)
        rec[f"{line}_throughput"] = round(base_throughputs[line], 1)
        rec[f"{line}_crew"] = crew_alloc[line]
        rec[f"{line}_status"] = statuses[line]
        rec[f"{line}_anomaly"] = round(anomaly_scores.get(line, 0.0), 4)

    # Event generation
    events = []
    for line in _LINES:
        if statuses[line] >= 2:
            freed = _BASE_CREW
            events.append(f"Line {line} DOWN \u2014 {freed} workers redistributed via '{strategy}'")
        elif statuses[line] == 1:
            events.append(f"Line {line} degraded (health={healths[line]:.0%})")
        if anomaly_scores.get(line, 0.0) > 0.7:
            events.append(f"Health anomaly on Line {line}")
    if rush_order and rush_line:
        events.append(f"Rush order active on Line {rush_line}")

    if events:
        rec["event"] = "; ".join(events[:3])

    # Explainability: bandit arm performance + per-line anomaly breakdown
    expl: dict[str, Any] = {}
    if bandit is not None:
        expl["bandit_values"] = {
            a: round(v, 3) for a, v in getattr(bandit, "values", {}).items()
        }
        expl["bandit_counts"] = dict(getattr(bandit, "counts", {}))
    line_scores = {f"Line {l}": round(anomaly_scores.get(l, 0.0), 3) for l in _LINES}
    expl["detector_scores"] = line_scores

    return {"record": rec, "explain": expl, "warnings": warnings}


# ============================================================
# Scenario registry
# ============================================================
def scenarios() -> dict[str, Scenario]:
    return {
        "manufacturing": Scenario(
            key="manufacturing",
            title="Manufacturing Quality Early-Warning",
            icon="\U0001f3ed",
            domain="Manufacturing",
            task_type="hybrid",
            dataset_label="SECOM / Bosch-style process telemetry",
            input_columns=["temperature", "vibration", "pressure", "humidity"],
            target_column="defect_label",
            time_column="timestamp",
            loader=lambda n: local_or_fallback(
                "data/manufacturing_quality.csv", gen_mfg, n
            ),
            model_builder=build_mfg_models,
            step_fn=step_mfg,
        ),
        "supply_chain": Scenario(
            key="supply_chain",
            title="Federated Regional Demand Forecasting",
            icon="\U0001f4e6",
            domain="Supply Chain",
            task_type="forecasting",
            dataset_label="M5-style hierarchical demand",
            input_columns=[
                "price_index",
                "promo_flag",
                "lead_time_days",
                "calendar features",
            ],
            target_column="demand",
            time_column="date",
            loader=lambda n: local_or_fallback(
                "data/supply_chain_federated.csv", gen_supply, n
            ),
            model_builder=build_supply_models,
            step_fn=step_supply,
        ),
        "sales": Scenario(
            key="sales",
            title="Sales Revenue & Order Anomaly Monitoring",
            icon="\U0001f4b0",
            domain="Sales / E-Commerce",
            task_type="hybrid",
            dataset_label="Online retail revenue stream",
            input_columns=[
                "traffic",
                "conversion_rate",
                "avg_basket",
                "refund_rate",
                "promo_flag",
            ],
            target_column="revenue",
            time_column="timestamp",
            loader=lambda n: local_or_fallback(
                "data/sales_revenue_monitoring.csv", gen_sales, n
            ),
            model_builder=build_sales_models,
            step_fn=step_sales,
        ),
        "clinical": Scenario(
            key="clinical",
            title="Clinical Deterioration & Triage Risk Stream",
            icon="\U0001f3e5",
            domain="Medicine / Clinical Ops",
            task_type="classification",
            dataset_label="MIMIC-style deidentified vitals replay",
            input_columns=["temp_c", "hr_bpm", "rr_bpm", "spo2_pct", "lactate"],
            target_column="triage_class",
            time_column="timestamp",
            loader=lambda n: local_or_fallback(
                "data/clinical_triage.csv", gen_clinical, n
            ),
            model_builder=build_clin_models,
            step_fn=step_clin,
        ),
        "automotive": Scenario(
            key="automotive",
            title="Connected Vehicle Safety Monitoring",
            icon="\U0001f697",
            domain="Automotive / Connected Vehicles",
            task_type="hybrid",
            dataset_label="Vehicle telemetry stream (1s resolution)",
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
            loader=lambda n: local_or_fallback(
                "data/vehicle_telemetry.csv", gen_auto, n
            ),
            model_builder=build_auto_models,
            step_fn=step_auto,
        ),
        "hr": Scenario(
            key="hr",
            title="API Security Monitoring \u2014 Log Anomaly",
            icon="\U0001f512",
            domain="Cybersecurity / API Security",
            task_type="hybrid",
            dataset_label="API gateway telemetry stream (1-min resolution)",
            input_columns=[
                "request_rate",
                "latency_p95_ms",
                "error_rate",
                "auth_failures",
                "bytes_out_mb",
            ],
            target_column="request_rate",
            time_column="timestamp",
            loader=lambda n: local_or_fallback("data/api_security_monitoring.csv", gen_hr, n),
            model_builder=build_hr_models,
            step_fn=step_hr,
        ),
        "energy": Scenario(
            key="energy",
            title="Smart Building Thermal Forecasting & Energy Ops",
            icon="\U0001f3e2",
            domain="Energy / Facilities",
            task_type="hybrid",
            dataset_label="Appliances-energy / building telemetry style stream",
            input_columns=[
                "outdoor_temp",
                "indoor_temp",
                "hvac_signal",
                "occupancy_flag",
                "power_kw",
            ],
            target_column="indoor_temp",
            time_column="timestamp",
            loader=lambda n: local_or_fallback(
                "data/energy_thermal_ops.csv", gen_energy, n
            ),
            model_builder=build_energy_models,
            step_fn=step_energy,
        ),
        "workforce_ops": Scenario(
            key="workforce_ops",
            title="Plant Workforce Orchestration",
            icon="\U0001f477",
            domain="Manufacturing / Automotive",
            task_type="hybrid",
            dataset_label="Multi-line plant telemetry with crew allocation (15-min)",
            input_columns=[
                "A_health",
                "B_health",
                "C_health",
                "D_health",
                "A_throughput",
                "B_throughput",
                "C_throughput",
                "D_throughput",
            ],
            target_column=None,
            time_column="timestamp",
            loader=lambda n: local_or_fallback(
                "data/plant_workforce.csv", gen_workforce_ops, n
            ),
            model_builder=build_workforce_models,
            step_fn=step_workforce_ops,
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
        pass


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


# ============================================================
# UI: Sidebar
# ============================================================
def sidebar(scs: dict[str, Scenario]) -> tuple[str, dict[str, Any]]:
    st.sidebar.title("incre-ml Studio")
    keys = list(scs.keys())
    labels = [f"{scs[k].icon} {scs[k].title}" for k in keys]
    label = st.sidebar.selectbox("Scenario", labels)
    key = keys[labels.index(label)]

    st.sidebar.markdown("---")
    step_size = st.sidebar.slider("Replay speed (rows/step)", 1, 12, 5)
    chart_window = st.sidebar.slider("Chart window", 60, 300, 180, 10)
    auto_play = st.sidebar.toggle("Auto-play", False)
    auto_ms = st.sidebar.slider(
        "Interval (ms)", 300, 2000, 500, 50, disabled=not auto_play
    )

    physics_scenarios = {"manufacturing", "automotive", "energy"}
    use_physics = st.sidebar.toggle(
        "Physics guard",
        value=key in physics_scenarios,
        disabled=key not in physics_scenarios,
    )

    sync_interval = 14
    if key == "supply_chain":
        sync_interval = st.sidebar.slider("Fed. sync interval", 5, 60, 14)

    st.sidebar.markdown("---")
    if st.sidebar.button("Reset", use_container_width=True):
        reset_runtime(scs[key], use_physics, REPLAY_ROWS)
        st.rerun()

    return key, {
        "chart_window": chart_window,
        "step_size": step_size,
        "auto_play": auto_play,
        "auto_ms": auto_ms,
        "use_physics": use_physics,
        "sync_interval": sync_interval,
    }


# ============================================================
# UI: Rendering
# ============================================================
def render_title(sc: Scenario) -> None:
    st.title(f"{sc.icon} {sc.title}")
    st.caption(f"{sc.domain} \u00b7 {sc.dataset_label}")


def render_controls(sc: Scenario, opts: dict[str, Any]) -> None:
    base = f"rt__{sc.key}"
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        if st.button("Play", use_container_width=True, type="primary"):
            st.session_state[f"{base}__paused"] = False
    with c2:
        if st.button("Pause", use_container_width=True):
            st.session_state[f"{base}__paused"] = True
    with c3:
        if st.button("Step", use_container_width=True):
            process_steps(sc, opts["step_size"], opts)
    with c4:
        if st.button("Reset", use_container_width=True, key="ctrl_reset"):
            reset_runtime(sc, opts["use_physics"], REPLAY_ROWS)
            st.rerun()


# --- Status indicator config (data-driven, no template branching) ---
# Each tuple: (field, label, green_below, red_above)
# None thresholds mean display value only (no color coding)
INDICATOR_CONFIG: dict[str, list[tuple[str, str, float | None, float | None]]] = {
    "manufacturing": [
        ("anomaly_score", "Anomaly", 0.3, 0.7),
        ("defect_prob", "Defect Risk", 0.3, 0.7),
        ("violation", "Physics", 0.5, 1.0),
        ("sigma", "Uncertainty", None, None),
    ],
    "supply_chain": [
        ("sigma", "Disagreement", None, None),
    ],
    "sales": [
        ("anomaly_score", "Anomaly", 0.3, 0.7),
        ("sigma", "Uncertainty", None, None),
    ],
    "clinical": [
        ("confidence", "Confidence", None, None),
        ("anomaly_score", "Anomaly", 0.3, 0.7),
    ],
    "automotive": [
        ("anomaly_score", "Anomaly", 0.3, 0.7),
        ("violation", "Physics", 0.5, 1.0),
    ],
    "hr": [
        ("anomaly_score", "Anomaly", 0.3, 0.7),
        ("sigma", "Uncertainty", None, None),
    ],
    "energy": [
        ("anomaly_score", "Anomaly", 0.3, 0.7),
        ("violation", "Physics", 0.5, 1.0),
        ("sigma", "Uncertainty", None, None),
    ],
    "workforce_ops": [
        ("A_anomaly", "Line A", 0.3, 0.7),
        ("B_anomaly", "Line B", 0.3, 0.7),
        ("C_anomaly", "Line C", 0.3, 0.7),
        ("D_anomaly", "Line D", 0.3, 0.7),
    ],
}


def _status_emoji(
    value: float, field: str, green_below: float | None, red_above: float | None
) -> str:
    if pd.isna(value):
        return ""
    # Confidence is inverted: green when HIGH, red when LOW
    if field == "confidence":
        if value > 0.7:
            return "\U0001f7e2"
        if value < 0.4:
            return "\U0001f534"
        return "\U0001f7e1"
    if green_below is None or red_above is None:
        return ""
    if value < green_below:
        return "\U0001f7e2"
    if value > red_above:
        return "\U0001f534"
    return "\U0001f7e1"


def render_status_panel(sc: Scenario) -> None:
    base = f"rt__{sc.key}"
    hist = st.session_state.get(f"{base}__history", pd.DataFrame())
    if hist.empty:
        st.caption("No data yet.")
        return

    latest = hist.iloc[-1]
    indicators = INDICATOR_CONFIG.get(sc.key, [])

    for field, label, green_below, red_above in indicators:
        raw = latest.get(field, np.nan)
        value = clip_display(raw, lo=0.0, hi=1000.0)
        emoji = _status_emoji(value, field, green_below, red_above)
        display = f"{value:.3f}" if pd.notna(value) else "\u2014"
        st.metric(f"{emoji} {label}", display)

    # Supply chain: also show demand/local_pred/global_pred
    if sc.key == "supply_chain":
        for field in ("y", "local_pred", "global_pred"):
            raw = latest.get(field, np.nan)
            value = clip_display(raw, lo=0.0, hi=10000.0)
            label = snapshot_field_label(sc.key, field)
            display = with_unit(value, "units/day") if pd.notna(value) else "\u2014"
            st.metric(label, display)

    # Workforce ops: show active lines, strategy, cost
    if sc.key == "workforce_ops":
        active = latest.get("active_lines", 4)
        st.metric("Active Lines", f"{int(active)} / 4")
        strategy = latest.get("strategy", "balanced")
        st.metric("Strategy", str(strategy))
        total_cost = latest.get("total_cost", 0.0)
        cost_val = clip_display(total_cost, lo=0.0, hi=100000.0)
        st.metric("Tick Cost", f"${cost_val:,.0f}" if pd.notna(cost_val) else "\u2014")


def render_actions(sc: Scenario) -> None:
    base = f"rt__{sc.key}"
    hist = st.session_state.get(f"{base}__history", pd.DataFrame())
    st.subheader("Recommended Actions")
    if hist.empty:
        st.markdown("- Start replay to generate recommendations.")
        return

    latest = hist.iloc[-1]

    # Workforce ops: scenario-specific actions
    if sc.key == "workforce_ops":
        acts = []
        strategy = latest.get("strategy", "balanced")
        for line in ("A", "B", "C", "D"):
            st_val = int(latest.get(f"{line}_status", 0))
            anom = float(latest.get(f"{line}_anomaly", 0.0) or 0.0)
            health = float(latest.get(f"{line}_health", 1.0) or 1.0)
            if st_val >= 2:
                acts.append(f"Line {line} DOWN \u2014 redistribute crew via '{strategy}'")
            elif st_val == 1:
                acts.append(f"Line {line} degraded (health {health:.0%}) \u2014 prepare standby crew")
            elif anom > 0.7:
                acts.append(f"Health anomaly on Line {line} \u2014 investigate")
        if latest.get("rush_order", False):
            rush_l = latest.get("rush_order_line", "?")
            acts.append(f"Rush order on Line {rush_l} \u2014 priority shift active")
        if not acts:
            acts.append(f"All lines healthy \u2014 strategy: {strategy}")
        for a in acts:
            st.markdown(f"- {a}")
        return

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
        acts.append("Validate sensor/telemetry integrity")
    if anomaly > 0.75:
        acts.append("Investigate anomaly root cause")
    if pd.notna(risk) and float(risk) > 0.7:
        acts.append("Trigger proactive intervention")
    if pd.notna(conf) and float(conf) < 0.55:
        acts.append("Route for human review")
    if not acts:
        acts.append("Continue monitoring")
    for a in acts:
        st.markdown(f"- {a}")


def render_explainability(sc: Scenario) -> None:
    base = f"rt__{sc.key}"
    expl = st.session_state.get(f"{base}__explain", {}) or {}
    with st.expander("Why?", expanded=False):
        if not expl:
            st.caption("Explanations appear after enough learning steps.")
            return
        # Workforce ops: show bandit learning + line anomaly scores
        if "bandit_values" in expl:
            bv = expl["bandit_values"]
            bc = expl.get("bandit_counts", {})
            if bv:
                st.caption("Strategy performance (bandit avg reward)")
                bv_df = pd.DataFrame(
                    [{"strategy": k, "avg_reward": v, "times_used": bc.get(k, 0)} for k, v in bv.items()]
                ).sort_values("avg_reward", ascending=False)
                st.dataframe(bv_df, use_container_width=True, hide_index=True)
        if "feat_z" in expl or "detector_scores" in expl:
            det = expl.get("detector_scores", {})
            fz = expl.get("feat_z", {})
            if det:
                st.caption("Detector scores")
                det_df = (
                    pd.DataFrame(det.items(), columns=["detector", "score"])
                    .sort_values("score", ascending=False)
                )
                st.dataframe(det_df, use_container_width=True, hide_index=True)
            if fz:
                st.caption("Feature z-scores (normalized)")
                fz_df = (
                    pd.DataFrame(fz.items(), columns=["feature", "z_norm"])
                    .sort_values("z_norm", ascending=False)
                )
                st.dataframe(fz_df, use_container_width=True, hide_index=True)
        else:
            edf = (
                pd.DataFrame(expl.items(), columns=["feature", "importance"])
                .sort_values("importance", ascending=False)
            )
            st.dataframe(edf, use_container_width=True, hide_index=True)


def determine_chart_cols(sc: Scenario, h: pd.DataFrame) -> list[str]:
    if sc.key == "supply_chain":
        candidates = ["y", "local_pred", "global_pred"]
    elif sc.key == "clinical":
        candidates = ["confidence", "anomaly_score"]
    elif sc.key == "workforce_ops":
        candidates = ["A_health", "B_health", "C_health", "D_health"]
    else:
        candidates = ["y", "pred", "upper", "lower"]
    return [c for c in candidates if c in h.columns]


def render_scenario_view(sc: Scenario, opts: dict[str, Any]) -> None:
    base = f"rt__{sc.key}"
    hist = st.session_state.get(f"{base}__history", pd.DataFrame())
    df = st.session_state[f"{base}__df"]
    idx = int(st.session_state.get(f"{base}__idx", 0))

    if sc.key == "supply_chain":
        total = len(sorted(pd.to_datetime(df["date"]).unique()))
    else:
        total = len(df)

    st.progress(idx / total if total else 0.0, text=f"Step {idx} / {total}")

    if hist.empty:
        st.info("Press Play or Step to begin.")
        return

    left, right = st.columns([2, 1])

    with left:
        h = hist.tail(opts["chart_window"]).copy()
        x_col = "ts" if "ts" in h.columns else h.columns[0]
        main_cols = determine_chart_cols(sc, h)
        if main_cols:
            for c in main_cols:
                h[c] = pd.to_numeric(h[c], errors="coerce")
            # Prevent single exploded values from flattening the chart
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
                height=360,
                y_title=scenario_axis_title(sc.key, "main"),
            )
            if not rendered:
                st.dataframe(hist.tail(15), use_container_width=True)
        else:
            st.dataframe(hist.tail(15), use_container_width=True)

    with right:
        render_status_panel(sc)
        st.divider()
        render_actions(sc)
        render_explainability(sc)

    # Recent events
    with st.expander("Recent events", expanded=False):
        items = timeline_items(sc.key)
        if not items:
            st.caption("No events yet.")
        for it in reversed(items[-5:]):
            st.markdown(f"**{it['ts']}** \u2014 {it['msg']} ({it['sev']})")

    # Latest data point
    with st.expander("Latest data point", expanded=False):
        latest = hist.iloc[-1].to_dict()
        for key in ["pred", "local_pred", "global_pred", "upper", "lower"]:
            if key in latest:
                latest[key] = clip_display(latest[key], lo=-10000.0, hi=10000.0)
        for key in ["sigma", "confidence", "risk_score", "defect_prob", "anomaly_score"]:
            if key in latest:
                hi = 1.0 if key in {"confidence", "risk_score", "defect_prob", "anomaly_score"} else 1000.0
                latest[key] = clip_display(latest[key], lo=0.0, hi=hi)
        snap_rows = [
            {
                "field": snapshot_field_label(sc.key, k),
                "value": snapshot_field_value(sc.key, k, latest[k], format_snapshot_value),
            }
            for k in latest.keys()
        ]
        snap = pd.DataFrame(snap_rows)
        st.dataframe(snap.head(14), use_container_width=True, hide_index=True)


def auto_tick(sc: Scenario, opts: dict[str, Any]) -> None:
    base = f"rt__{sc.key}"
    if opts["auto_play"] and not st.session_state.get(f"{base}__paused", True):
        process_steps(sc, int(opts["step_size"]), opts)
        time.sleep(float(opts["auto_ms"]) / 1000.0)
        st.rerun()


# ============================================================
# Main app
# ============================================================
def main() -> None:
    st.set_page_config(page_title="incre-ml Studio", layout="wide")
    scs = scenarios()
    selected, opts = sidebar(scs)
    sc = scs[selected]
    init_runtime(sc, opts["use_physics"], REPLAY_ROWS)
    render_title(sc)
    render_controls(sc, opts)
    render_scenario_view(sc, opts)
    auto_tick(sc, opts)


if __name__ == "__main__":
    main()
