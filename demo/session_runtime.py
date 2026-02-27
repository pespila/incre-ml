from __future__ import annotations

import time
import traceback
from typing import Any


def init_state(st: Any, key: str, default: Any) -> None:
    if key not in st.session_state:
        st.session_state[key] = default


def add_timeline(st: Any, s_key: str, msg: str, sev: str = "info") -> None:
    tkey = f"timeline__{s_key}"
    init_state(st, tkey, [])
    st.session_state[tkey].append(
        {"ts": time.strftime("%H:%M:%S"), "msg": msg, "sev": sev}
    )
    st.session_state[tkey] = st.session_state[tkey][-50:]


def timeline_items(st: Any, s_key: str) -> list[dict[str, str]]:
    return st.session_state.get(f"timeline__{s_key}", [])


def runtime_issue_key(sc_key: str) -> str:
    return f"rt__{sc_key}__issues"


def clear_runtime_issues(st: Any, sc_key: str) -> None:
    st.session_state[runtime_issue_key(sc_key)] = []


def record_runtime_issue(
    st: Any, sc_key: str, scope: str, exc: Exception, sev: str = "error"
) -> None:
    key = runtime_issue_key(sc_key)
    init_state(st, key, [])
    st.session_state[key].append(
        {
            "ts": time.strftime("%H:%M:%S"),
            "scope": scope,
            "severity": sev,
            "message": f"{type(exc).__name__}: {exc}",
            "trace": traceback.format_exc(limit=2),
        }
    )
    st.session_state[key] = st.session_state[key][-40:]


def record_runtime_note(
    st: Any, sc_key: str, scope: str, message: str, sev: str = "warn"
) -> None:
    key = runtime_issue_key(sc_key)
    init_state(st, key, [])
    st.session_state[key].append(
        {
            "ts": time.strftime("%H:%M:%S"),
            "scope": scope,
            "severity": sev,
            "message": message,
            "trace": "",
        }
    )
    st.session_state[key] = st.session_state[key][-40:]


def runtime_issues(st: Any, sc_key: str) -> list[dict[str, str]]:
    return st.session_state.get(runtime_issue_key(sc_key), [])
