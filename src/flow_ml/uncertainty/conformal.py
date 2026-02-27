import math
from typing import Any

import numpy as np

from ..base.regressor import Regressor
from ..base.uncertainty import UncertaintyRegressor


class ConformalRegressor(UncertaintyRegressor):
    """Wraps a model with Conformal Prediction for valid intervals.

    Uses a sliding window of absolute residuals to determine the
    prediction interval for a given confidence level (alpha).
    """

    def __init__(
        self, model: Regressor, window_size: int = 100, alpha: float = 0.1
    ) -> None:
        if window_size <= 0:
            raise ValueError("window_size must be > 0")
        if not (0.0 < alpha < 1.0):
            raise ValueError("alpha must be in (0, 1)")
        self.model = model
        self.window_size = int(window_size)
        self.alpha = float(alpha)
        self.residuals: list[float] = []

    def learn_one(self, x: dict[str, Any], y: float) -> "ConformalRegressor":
        y_pred = self.model.predict_one(x)
        error = abs(float(y) - float(y_pred))
        if np.isfinite(error):
            self.residuals.append(error)
            if len(self.residuals) > self.window_size:
                self.residuals.pop(0)
        self.model.learn_one(x, y)
        return self

    def predict_one(self, x: dict[str, Any]) -> float:
        return self.model.predict_one(x)

    def predict_with_uncertainty(self, x: dict[str, Any]) -> tuple[float, float]:
        y_pred = float(self.model.predict_one(x))

        if not self.residuals:
            return y_pred, 0.0

        # Finite-sample conformal quantile:
        # k = ceil((n + 1) * (1 - alpha)); use k-th order statistic (1-indexed).
        sorted_res = np.sort(np.asarray(self.residuals, dtype=float))
        n = int(sorted_res.size)
        k = int(math.ceil((n + 1) * (1.0 - self.alpha)))
        # Convert to 0-index and clamp.
        idx = max(0, min(n - 1, k - 1))
        quantile_val = float(sorted_res[idx])
        if not np.isfinite(quantile_val) or quantile_val < 0.0:
            quantile_val = 0.0

        return y_pred, quantile_val

    def explain_one(self, x: dict[str, Any]) -> dict[str, float]:
        expl = self.model.explain_one(x) or {}
        _, std = self.predict_with_uncertainty(x)
        expl["conformal_interval"] = std
        return expl

    def clear(self) -> None:
        self.model.clear()
        self.residuals = []
