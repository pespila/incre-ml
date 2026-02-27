"""Urban traffic flow stream generator."""

import math
from typing import Any

from .base import BaseStreamGenerator


class TrafficStreamGenerator(BaseStreamGenerator):
    """Simulates urban traffic flow with rush-hour patterns.

    Target: vehicles per hour at a sensor location.
    Features: speed_kmh, occupancy, incidents, weather_factor, hour.

    Concept drift: road construction slowing traffic from 55% onward.
    Seasonality: 24-hour daily + 168-hour weekly (hourly resolution).
    """

    def __init__(
        self,
        base_flow: float = 800.0,
        seed: int = 42,
        **kwargs: Any,
    ) -> None:
        super().__init__(seed=seed, ar1_coeff=0.75, **kwargs)
        self.base_flow = float(base_flow)

    def _base_signal(self) -> float:
        # Morning rush (hour 8), evening rush (hour 17)
        t = self._step
        hour = t % 24
        rush = 400.0 * math.exp(-0.5 * ((hour - 8) / 1.5) ** 2) + 300.0 * math.exp(
            -0.5 * ((hour - 17) / 1.5) ** 2
        )
        weekly = self._seasonality([(168.0, 150.0)])
        return self.base_flow + rush + weekly

    def _feature_names(self) -> list[str]:
        return ["speed_kmh", "occupancy", "incidents", "weather_factor"]

    def _secondary_features(self, target: float) -> dict[str, Any]:
        t = self._step
        hour = t % 24
        # Higher flow → lower speed (fundamental diagram)
        speed = max(
            5.0,
            80.0
            - 0.06 * target * (1.0 + self._drift_factor() * 0.5)
            + self._rng.gauss(0.0, 3.0),
        )
        occupancy = min(1.0, target / 2000.0 + self._rng.gauss(0.0, 0.02))
        incidents = 1 if self._rng.random() < 0.03 + self._drift_factor() * 0.05 else 0
        weather = max(0.0, 1.0 - self._rng.gauss(0.0, 0.1))
        return {
            "speed_kmh": round(speed, 1),
            "occupancy": round(occupancy, 3),
            "incidents": incidents,
            "weather_factor": round(weather, 3),
            "hour": hour,
            "hour_sin": math.sin(2 * math.pi * hour / 24.0),
            "hour_cos": math.cos(2 * math.pi * hour / 24.0),
            "day_of_week": (t // 24) % 7,
        }
