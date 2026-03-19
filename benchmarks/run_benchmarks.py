"""Run benchmarks for all models and report accuracy + throughput."""

import time
from typing import Any

from incre_ml.classification.hoeffding import HoeffdingTreeClassifier
from incre_ml.classification.logistic import LogisticRegression
from incre_ml.classification.naive_bayes import NaiveBayes
from incre_ml.linear.regression import LinearRegression as LinReg
from incre_ml.metrics.classification import Accuracy
from incre_ml.metrics.regression import MAE

from .datasets import agrawal_stream, hyperplane_stream, regression_stream, sea_stream


def benchmark_classifier(
    name: str,
    model: Any,
    stream: Any,
    n_samples: int = 10000,
) -> dict[str, Any]:
    """Benchmark a classifier on a stream."""
    metric = Accuracy()
    start = time.perf_counter()

    for x, y in stream:
        y_pred = model.predict_one(x)
        metric.update(y, y_pred)
        model.learn_one(x, y)

    elapsed = time.perf_counter() - start
    throughput = n_samples / elapsed if elapsed > 0 else 0.0

    return {
        "model": name,
        "accuracy": metric.get(),
        "throughput": throughput,
        "time_s": elapsed,
    }


def benchmark_regressor(
    name: str,
    model: Any,
    stream: Any,
    n_samples: int = 10000,
) -> dict[str, Any]:
    """Benchmark a regressor on a stream."""
    metric = MAE()
    start = time.perf_counter()

    for x, y in stream:
        y_pred = model.predict_one(x)
        metric.update(y, y_pred)
        model.learn_one(x, y)

    elapsed = time.perf_counter() - start
    throughput = n_samples / elapsed if elapsed > 0 else 0.0

    return {
        "model": name,
        "mae": metric.get(),
        "throughput": throughput,
        "time_s": elapsed,
    }


def run_all() -> None:
    """Run all benchmarks and print results."""
    n = 10000

    print("=" * 70)
    print("CLASSIFICATION BENCHMARKS")
    print("=" * 70)

    classifiers = [
        ("NaiveBayes", NaiveBayes()),
        ("HoeffdingTree", HoeffdingTreeClassifier()),
        ("LogisticRegression", LogisticRegression()),
    ]

    streams = [
        ("Agrawal", lambda: agrawal_stream(n_samples=n)),
        ("SEA", lambda: sea_stream(n_samples=n)),
        ("Hyperplane", lambda: hyperplane_stream(n_samples=n)),
    ]

    for stream_name, stream_fn in streams:
        print(f"\n--- {stream_name} Stream ---")
        for clf_name, clf in classifiers:
            clf.clear()
            result = benchmark_classifier(clf_name, clf, stream_fn(), n_samples=n)
            print(
                f"  {result['model']:25s} | "
                f"Acc: {result['accuracy']:.4f} | "
                f"Throughput: {result['throughput']:,.0f} obs/s | "
                f"Time: {result['time_s']:.3f}s"
            )

    print(f"\n{'=' * 70}")
    print("REGRESSION BENCHMARKS")
    print("=" * 70)

    regressors = [
        ("LinearRegression", LinReg()),
    ]

    for reg_name, reg in regressors:
        reg.clear()
        result = benchmark_regressor(
            reg_name, reg, regression_stream(n_samples=n), n_samples=n
        )
        print(
            f"  {result['model']:25s} | "
            f"MAE: {result['mae']:.4f} | "
            f"Throughput: {result['throughput']:,.0f} obs/s | "
            f"Time: {result['time_s']:.3f}s"
        )


if __name__ == "__main__":
    run_all()
