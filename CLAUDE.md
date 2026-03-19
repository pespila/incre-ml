# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

```bash
# Install in development mode (requires Python >=3.10; CI tests 3.10 + 3.11)
pip install -e ".[dev]"

# Lint and format (note: app.py, demo/, scripts/ are excluded from ruff via pyproject.toml)
ruff check .
ruff format .

# Type checking (strict)
mypy src

# Run all tests with coverage
pytest

# Run a single test file
pytest tests/test_core.py

# Run a specific test
pytest tests/test_core.py::test_function_name

# Run only baseline tests (40% coverage tier)
pytest tests/test_core.py tests/test_drift.py tests/test_federated.py tests/test_physics.py tests/test_uncertainty.py tests/test_app_demo_smoke.py

# Run math certification tests
pytest -m certification

# Pre-commit hooks
pre-commit install
pre-commit run --all-files

# Launch the Streamlit dashboard
streamlit run app.py
```

## Testing Tiers

The CI pipeline runs three tiers:

| Tier | Coverage Target | Test Files |
|------|----------------|------------|
| Baseline | 40% | test_core, test_drift, test_federated, test_physics, test_uncertainty, test_app_demo_smoke |
| Validation | 80% | 10+ test files for strict non-certification tests |
| Certification | math correctness | `@pytest.mark.certification` marker |

## Architecture

**incre-ml** is an incremental online ML library for streaming data. Every algorithm processes one observation at a time — no batch operations.

### Core Contract

Every model implements the single-observation learning API:

```python
model.learn_one(x: dict[str, Any], y: T) -> Model   # update on one sample
model.predict_one(x: dict[str, Any]) -> Prediction  # infer one sample
model.explain_one(x: dict[str, Any]) -> dict[str, float]  # feature contributions
model.clear() -> None                               # reset state
```

All models use `x: dict[str, Any]` for features (not DataFrames/arrays) to enable sparse, heterogeneous, schema-agnostic streaming.

### Base Classes (`src/incre_ml/base/`)

The `base/` module defines all contracts. Before implementing a new model, identify which base class it extends:

- `Regressor` — regression models
- `Classifier` — classification models
- `Clusterer` — unsupervised clustering via `predict_one()` returning cluster ID
- `Detector` (anomaly.py) — anomaly detection via `score_one()`
- `Transformer` — pipeline steps that transform features
- `UncertaintyRegressor` — models that produce confidence intervals
- `FederatedModel` — distributed/federated learning
- `PhysicsConstraint` — physics law constraints

### Module Map

- **`forecasting/`** — 8 forecasters: Naive, HoltWinters, AR/SNARIMAX, KalmanFilter, RLS, Croston/TSB, BootstrappedRegressor, ModelSelectorEnsemble
- **`anomaly/`** — z-score, Half-Space Trees, predictive ML detectors, AnomalyEnsemble (weighted voting), CUSUM/EWMA industrial detectors
- **`classification/`** — Hoeffding Tree, Logistic Regression, Naive Bayes, SGD, AdaptiveRandomForest, WindowedKNN
- **`clustering/`** — OnlineKMeans, DBSTREAM (density-based stream clustering)
- **`preprocessing/`** — StandardScaler/MinMaxScaler (Welford's), SelectKBest (online correlation), lag/rolling temporal features, OneHotEncoder, TargetEncoder
- **`compose/`** — `Pipeline` chains Transformers with a final Predictor; `AnomalyEnsemble` and `ModelSelectorEnsemble` for ensemble workflows; `OzaBagging`, `OzaBoost` for online bagging/boosting; `StackingRegressor`/`StackingClassifier` for stacking ensembles
- **`drift/`** — ADWIN (exponential histogram, O(log n)), statistical, and advanced drift detectors; `DriftAdaptiveWrapper` for automatic drift adaptation (reset/decay/replacement strategies); residual-based monitors in `drift/monitors/`
- **`federated/`** — FederatedEnsemble with averaging/median aggregation
- **`stats/`** — `RunningStatistics` (Welford's, O(1) memory), `RunningCorrelation` (online Pearson)
- **`uncertainty/`** — ConformalRegressor, AdaptiveConformalRegressor (ACI), BootstrappedRegressor wrappers
- **`physics/`** — PhysicsInformedWrapper that enforces domain constraints on any regressor; CompositeConstraint, SoftConstraintWrapper
- **`evaluate/`** — `prequential_score()` test-then-train evaluation protocol
- **`active/`** — UncertaintySampler for active learning via uncertainty sampling
- **`linear/`** — linear model implementations
- **`tree/`** — tree-based streaming models (Hoeffding Tree internals)
- **`explainability/`** — model explanation utilities
- **`metrics/`** — online evaluation metrics
- **`serving/`**, **`io/`**, **`simulation/`**, **`control/`**, **`model_selection/`** — production serving, serialization (CSV/Kafka/MQTT connectors), synthetic data, control policies, bandit-based AutoML

### Key Design Decisions

- **Welford's algorithm everywhere** — all scalers and statistics use incremental computation; never accumulate full history
- **Lazy state initialization** — internal state is created on first `learn_one()` call, not `__init__`
- **Composition over inheritance** — `Pipeline`, `AnomalyEnsemble`, `ModelSelectorEnsemble` compose components; class hierarchies are shallow (1–2 levels)
- **Strict MyPy** — `disallow_untyped_defs = true`; all new code must pass `mypy src --strict`
- **Return `self` from `learn_one()`** — enables method chaining

### Entry Point

`app.py` is the Streamlit dashboard entry point. Supporting UI code lives in `demo/` (formatters, data_specs, session_runtime, ui_helpers). Both `app.py` and `demo/` are excluded from ruff linting.
