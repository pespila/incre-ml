"""Workforce absenteeism prediction stream generator."""

import math
from typing import Any

from .base import BaseStreamGenerator


class WorkforceAbsenteeismStreamGenerator(BaseStreamGenerator):
    """Simulates daily workforce absenteeism rate in a manufacturing facility.

    Target: absenteeism rate (fraction of workforce absent, 0–1).
    Features: day_of_week, shift, flu_index, recent_overtime, satisfaction_proxy.

    Concept drift: gradual morale decline from 55% (increases absenteeism).
    Seasonality: weekly (Mondays high, Fridays high) + seasonal flu (quarterly).
    """

    def __init__(
        self,
        base_rate: float = 0.05,
        seed: int = 42,
        **kwargs: Any,
    ) -> None:
        super().__init__(seed=seed, ar1_coeff=0.4, noise_scale=0.02, **kwargs)
        self.base_rate = float(base_rate)

    def _base_signal(self) -> float:
        dow = self._step % 7
        # Mondays and Fridays have higher absence
        dow_effect = 0.02 if dow in (0, 4) else 0.0
        # Seasonal flu: quarterly peak
        flu_seasonal = self._seasonality([(90.0, 0.02), (7.0, 0.005)])
        return self.base_rate + dow_effect + flu_seasonal

    def _feature_names(self) -> list[str]:
        return ["flu_index", "recent_overtime_hours", "satisfaction_proxy"]

    def _secondary_features(self, target: float) -> dict[str, Any]:
        t = self._step
        dow = t % 7
        shift = (t // 5) % 3  # 3 rotating shifts
        flu_index = max(
            0.0,
            0.1 + 0.15 * math.sin(2 * math.pi * t / 90.0) + self._rng.gauss(0.0, 0.02),
        )
        overtime = max(
            0.0, 2.0 + self._drift_factor() * 5.0 + self._rng.gauss(0.0, 1.0)
        )
        satisfaction = max(
            0.0,
            min(1.0, 0.75 - self._drift_factor() * 0.3 + self._rng.gauss(0.0, 0.05)),
        )
        return {
            "day_of_week": dow,
            "shift": shift,
            "flu_index": round(flu_index, 3),
            "recent_overtime_hours": round(overtime, 1),
            "satisfaction_proxy": round(satisfaction, 3),
            "is_monday": float(dow == 0),
            "is_friday": float(dow == 4),
            "dow_sin": math.sin(2 * math.pi * dow / 7.0),
            "dow_cos": math.cos(2 * math.pi * dow / 7.0),
        }
