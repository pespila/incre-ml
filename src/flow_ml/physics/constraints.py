from typing import Any

from ..base.physics import Constraint


class RangeConstraint(Constraint):
    """Enforces that a prediction stays within [min_val, max_val]."""

    def __init__(
        self, min_val: float = -float("inf"), max_val: float = float("inf")
    ) -> None:
        self.min_val = min_val
        self.max_val = max_val

    def violation_one(self, x: dict[str, Any], y_pred: float) -> float:
        if y_pred < self.min_val:
            return float(self.min_val - y_pred)
        if y_pred > self.max_val:
            return float(y_pred - self.max_val)
        return 0.0

    def project_one(self, x: dict[str, Any], y_pred: float) -> float:
        return float(max(self.min_val, min(self.max_val, y_pred)))


class RateLimitConstraint(Constraint):
    """Limits the maximum change between consecutive predictions."""

    def __init__(self, max_delta: float) -> None:
        self.max_delta = max_delta
        self.last_y: float | None = None

    def learn_one(self, x: dict[str, Any], y: float) -> None:
        self.last_y = y

    def violation_one(self, x: dict[str, Any], y_pred: float) -> float:
        if self.last_y is None:
            return 0.0
        diff = abs(y_pred - self.last_y)
        return float(max(0.0, diff - self.max_delta))

    def project_one(self, x: dict[str, Any], y_pred: float) -> float:
        if self.last_y is None:
            return y_pred

        diff = y_pred - self.last_y
        if abs(diff) > self.max_delta:
            sign = 1 if diff > 0 else -1
            return float(self.last_y + sign * self.max_delta)
        return y_pred


class MonotonicConstraint(Constraint):
    """Enforces that predictions must be non-decreasing or non-increasing."""

    def __init__(self, direction: str = "increasing") -> None:
        self.direction = direction
        self.last_y: float | None = None

    def learn_one(self, x: dict[str, Any], y: float) -> None:
        self.last_y = y

    def violation_one(self, x: dict[str, Any], y_pred: float) -> float:
        if self.last_y is None:
            return 0.0

        if self.direction == "increasing" and y_pred < self.last_y:
            return float(self.last_y - y_pred)
        if self.direction == "decreasing" and y_pred > self.last_y:
            return float(y_pred - self.last_y)
        return 0.0

    def project_one(self, x: dict[str, Any], y_pred: float) -> float:
        if self.last_y is None:
            return y_pred

        if self.direction == "increasing":
            return float(max(self.last_y, y_pred))
        return float(min(self.last_y, y_pred))
