from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any


def render_operate_tab(
    sc: Any,
    opts: dict[str, Any],
    *,
    render_guided_playbook: Callable[[Any], None],
    render_kpis: Callable[[Any], None],
    render_charts: Callable[[Any, int], None],
    render_exec_summary: Callable[[Any], None],
    render_timeline_and_actions: Callable[[Any], None],
) -> None:
    render_guided_playbook(sc)
    render_kpis(sc)
    render_charts(sc, int(opts["chart_window"]))
    if opts["exec_mode"]:
        render_exec_summary(sc)
    else:
        render_timeline_and_actions(sc)


def render_diagnostics_tab(
    sc: Any,
    *,
    render_problem: Callable[[Any], None],
    render_scenario_model_health: Callable[[Any], None],
    render_runtime_issues_panel: Callable[[Any], None],
    render_capabilities_why: Callable[[Any], None],
) -> None:
    render_problem(sc)
    render_scenario_model_health(sc)
    render_runtime_issues_panel(sc)
    render_capabilities_why(sc)


def render_value_tab(
    st: Any,
    sc: Any,
    opts: dict[str, Any],
    *,
    render_exec_summary: Callable[[Any], None],
    render_bva: Callable[[Any], None],
) -> None:
    if not opts["exec_mode"]:
        render_exec_summary(sc)
    render_bva(sc)
    with st.expander(
        "Governance, validation, and production-readiness notes", expanded=False
    ):
        st.markdown(
            "- **Replay mode** supports local real datasets (`./data/*.csv`) and uses a realistic fallback generator if files are missing.\n"
            "- **Fallback data** includes drift, anomalies, missingness, and delayed-label fields to mirror real operational conditions.\n"
            "- **Clinical/HR** scenarios are decision-support demos, not autonomous decision systems.\n"
            "- **Production rollout** requires domain validation, calibration, monitoring, and governance controls.\n"
            "- **Why flow-ml**: online learning + uncertainty + explainability + anomaly detection + drift awareness + physics constraints in one ecosystem."
        )


def auto_tick(
    st: Any,
    sc: Any,
    opts: dict[str, Any],
    *,
    process_steps: Callable[[Any, int, dict[str, Any]], None],
) -> None:
    base = f"rt__{sc.key}"
    if opts["auto_play"] and not st.session_state.get(f"{base}__paused", True):
        process_steps(sc, int(opts["step_size"]), opts)
        time.sleep(float(opts["auto_ms"]) / 1000.0)
        st.rerun()
