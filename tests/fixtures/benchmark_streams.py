from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class LabeledSample:
    x: dict[str, float]
    y: int


def binary_separable_stream(n: int = 1200, seed: int = 123) -> list[LabeledSample]:
    rng = np.random.default_rng(seed)
    samples: list[LabeledSample] = []
    for i in range(n):
        label = 1 if (i % 2 == 0) else 0
        mean = 2.0 if label == 1 else -2.0
        x1 = float(rng.normal(mean, 0.8))
        x2 = float(rng.normal(mean * 0.6, 0.8))
        samples.append(LabeledSample(x={"x1": x1, "x2": x2}, y=label))
    return samples


def trend_stream(
    n: int = 800, slope: float = 0.25, noise: float = 0.15, seed: int = 222
) -> list[float]:
    rng = np.random.default_rng(seed)
    return [float(5.0 + slope * t + rng.normal(0.0, noise)) for t in range(n)]


def seasonal_stream(
    n: int = 900,
    period: int = 12,
    amplitude: float = 8.0,
    noise: float = 0.2,
    seed: int = 333,
) -> list[float]:
    rng = np.random.default_rng(seed)
    vals = []
    for t in range(n):
        signal = amplitude * np.sin(2.0 * np.pi * (t / period))
        vals.append(float(20.0 + signal + rng.normal(0.0, noise)))
    return vals


def intermittent_stream(n: int = 700, seed: int = 444) -> list[float]:
    rng = np.random.default_rng(seed)
    vals: list[float] = []
    for t in range(n):
        if t % 5 == 0:
            vals.append(float(max(0.0, rng.normal(8.0, 1.0))))
        else:
            vals.append(0.0)
    return vals
