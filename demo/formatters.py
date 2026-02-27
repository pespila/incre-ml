from __future__ import annotations

import math
from typing import Any


def finite_or_none(v: Any) -> float | None:
    try:
        f = float(v)
    except Exception:
        return None
    if not math.isfinite(f):
        return None
    return f


def clamp(v: Any, lo: float | None = None, hi: float | None = None) -> float | None:
    f = finite_or_none(v)
    if f is None:
        return None
    if lo is not None:
        f = max(lo, f)
    if hi is not None:
        f = min(hi, f)
    return f


def compact_number(v: Any, decimals: int = 1) -> str:
    f = finite_or_none(v)
    if f is None:
        return "—"
    abs_f = abs(f)
    if abs_f >= 1_000_000_000:
        return f"{f / 1_000_000_000:.{decimals}f}B"
    if abs_f >= 1_000_000:
        return f"{f / 1_000_000:.{decimals}f}M"
    if abs_f >= 1_000:
        return f"{f / 1_000:.{decimals}f}k"
    if abs_f >= 100:
        return f"{f:.0f}"
    if abs_f >= 10:
        return f"{f:.1f}"
    return f"{f:.2f}"


def percent(v: Any, decimals: int = 1) -> str:
    f = finite_or_none(v)
    if f is None:
        return "—"
    return f"{f:.{decimals}%}"


def with_unit(v: Any, unit: str, *, decimals: int = 1) -> str:
    txt = compact_number(v, decimals=decimals)
    if txt == "—":
        return txt
    return f"{txt} {unit}"
