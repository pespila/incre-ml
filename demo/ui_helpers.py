from typing import Any

import pandas as pd
import streamlit as st

try:
    import altair as alt
except Exception:
    alt = None

try:
    import numpy as np
except Exception:
    np = None


def format_snapshot_value(v: Any) -> str:
    if isinstance(v, pd.Timestamp):
        return v.strftime("%Y-%m-%d %H:%M:%S")
    if np is not None and isinstance(v, (np.floating, float)):
        if pd.isna(v):
            return "—"
        return f"{float(v):.4f}"
    if np is not None and isinstance(v, (np.integer, int)):
        return str(int(v))
    if isinstance(v, (float, int)):
        return f"{float(v):.4f}" if isinstance(v, float) else str(v)
    if pd.isna(v):
        return "—"
    return str(v)


def render_line_chart_card(
    df: pd.DataFrame,
    x_col: str,
    y_cols: list[str],
    height: int = 320,
    colors: dict[str, str] | None = None,
    y_title: str | None = None,
) -> bool:
    if df.empty:
        return False
    cols = [c for c in y_cols if c in df.columns]
    if not cols:
        return False
    chart_df = df[[x_col] + cols].copy().dropna(how="all", subset=cols)
    if chart_df.empty:
        return False
    if alt is None:
        if x_col in chart_df.columns:
            chart_df = chart_df.set_index(x_col)
        st.line_chart(chart_df[cols])
        return True
    melted = chart_df.melt(
        id_vars=[x_col], value_vars=cols, var_name="series", value_name="value"
    ).dropna()
    if melted.empty:
        return False
    default_palette = {
        "y": "#0e9083",
        "pred": "#1b9b8f",
        "upper": "#a0d5d0",
        "lower": "#6abeb6",
        "anomaly_score": "#d97706",
        "violation": "#dc2626",
        "confidence": "#0e9083",
        "risk_score": "#b45309",
        "defect_prob": "#1f6feb",
        "local_pred": "#0e9083",
        "global_pred": "#1f6feb",
        "sigma": "#5a6b68",
    }
    palette_map = colors or default_palette
    domain = [c for c in cols if c in melted["series"].unique().tolist()]
    rng = [palette_map.get(c, "#0e9083") for c in domain]
    x_type = (
        "temporal"
        if pd.api.types.is_datetime64_any_dtype(chart_df[x_col])
        else "quantitative"
    )
    chart = (
        alt.Chart(melted)
        .mark_line(strokeWidth=2)
        .encode(
            x=alt.X(f"{x_col}:{'T' if x_type == 'temporal' else 'Q'}", title=None),
            y=alt.Y("value:Q", title=y_title),
            color=alt.Color(
                "series:N",
                scale=alt.Scale(domain=domain, range=rng),
                legend=alt.Legend(orient="bottom"),
            ),
            tooltip=[x_col, "series", alt.Tooltip("value:Q", format=".4f")],
        )
        .properties(height=height)
        .configure_view(stroke=None, fill="#ffffff")
        .configure(background="#ffffff")
        .configure_axis(
            gridColor="rgba(0,0,0,0.08)",
            domainColor="rgba(0,0,0,0.14)",
            tickColor="rgba(0,0,0,0.14)",
            labelColor="#2c3e3a",
            titleColor="#2c3e3a",
        )
        .configure_legend(
            labelColor="#2c3e3a", titleColor="#2c3e3a", symbolStrokeWidth=3
        )
    )
    st.altair_chart(chart, use_container_width=True)
    return True
