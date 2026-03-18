"""Standard synthetic stream generators for benchmarking."""

import random
from collections.abc import Iterator
from typing import Any


def agrawal_stream(
    n_samples: int = 10000,
    function: int = 1,
    seed: int = 42,
) -> Iterator[tuple[dict[str, Any], int]]:
    """Agrawal stream generator (classification).

    Generates samples with 9 features. The classification function
    determines the concept.
    """
    rng = random.Random(seed)

    for _ in range(n_samples):
        salary = rng.uniform(20000, 150000)
        commission = rng.uniform(0, 75000) if rng.random() < 0.5 else 0.0
        age = rng.randint(20, 80)
        elevel = rng.randint(0, 4)
        car = rng.randint(1, 20)
        zipcode = rng.randint(0, 8)
        hvalue = rng.uniform(50000, 1500000)
        hyears = rng.randint(1, 30)
        loan = rng.uniform(0, 500000)

        x: dict[str, Any] = {
            "salary": salary,
            "commission": commission,
            "age": float(age),
            "elevel": float(elevel),
            "car": float(car),
            "zipcode": float(zipcode),
            "hvalue": hvalue,
            "hyears": float(hyears),
            "loan": loan,
        }

        if function == 1:
            y = 1 if age < 40 and salary >= 50000 else 0
        elif function == 2:
            y = 1 if age < 40 or salary < 40000 else 0
        else:
            y = 1 if age < 40 and 100000 <= salary <= 125000 else 0

        yield x, y


def hyperplane_stream(
    n_samples: int = 10000,
    n_features: int = 10,
    n_drift_features: int = 2,
    mag_change: float = 0.001,
    seed: int = 42,
) -> Iterator[tuple[dict[str, Any], int]]:
    """Rotating hyperplane stream (classification with gradual drift).

    A hyperplane in n-dimensional space that slowly rotates,
    producing gradual concept drift.
    """
    rng = random.Random(seed)
    weights = [rng.random() for _ in range(n_features)]

    for _ in range(n_samples):
        x: dict[str, Any] = {f"f_{i}": rng.random() for i in range(n_features)}

        total = sum(weights[i] * float(x[f"f_{i}"]) for i in range(n_features))
        y = 1 if total >= sum(weights) / 2 else 0

        # Drift: rotate selected weights
        for i in range(n_drift_features):
            weights[i] += mag_change * (1 if rng.random() < 0.5 else -1)

        yield x, y


def sea_stream(
    n_samples: int = 10000,
    threshold: float = 8.0,
    noise: float = 0.1,
    seed: int = 42,
) -> Iterator[tuple[dict[str, Any], int]]:
    """SEA stream generator (classification).

    Three features; classification based on whether f0 + f1 > threshold.
    Feature f2 is irrelevant noise.
    """
    rng = random.Random(seed)

    for _ in range(n_samples):
        f0 = rng.uniform(0, 10)
        f1 = rng.uniform(0, 10)
        f2 = rng.uniform(0, 10)

        x: dict[str, Any] = {"f0": f0, "f1": f1, "f2": f2}

        noise_val = rng.gauss(0, noise)
        y = 1 if (f0 + f1 + noise_val) > threshold else 0

        yield x, y


def random_rbf_stream(
    n_samples: int = 10000,
    n_centroids: int = 50,
    n_features: int = 10,
    seed: int = 42,
) -> Iterator[tuple[dict[str, Any], int]]:
    """Random RBF stream generator (classification).

    Generates data from random radial basis function centroids.
    """
    rng = random.Random(seed)

    # Generate centroids
    centroids = []
    for _ in range(n_centroids):
        center = [rng.gauss(0, 1) for _ in range(n_features)]
        std = rng.uniform(0.1, 1.0)
        label = rng.randint(0, 1)
        centroids.append((center, std, label))

    for _ in range(n_samples):
        # Pick a random centroid
        center, std, label = rng.choice(centroids)

        x: dict[str, Any] = {}
        for i in range(n_features):
            x[f"f_{i}"] = rng.gauss(center[i], std)

        yield x, label


def regression_stream(
    n_samples: int = 10000,
    n_features: int = 5,
    noise: float = 0.1,
    seed: int = 42,
) -> Iterator[tuple[dict[str, Any], float]]:
    """Simple linear regression stream with noise."""
    rng = random.Random(seed)
    weights = [rng.gauss(0, 1) for _ in range(n_features)]
    bias = rng.gauss(0, 1)

    for _ in range(n_samples):
        x: dict[str, Any] = {f"f_{i}": rng.gauss(0, 1) for i in range(n_features)}

        y = bias + sum(weights[i] * float(x[f"f_{i}"]) for i in range(n_features))
        y += rng.gauss(0, noise)

        yield x, y
