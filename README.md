# flow-ml: Online Machine Learning in Python

`flow-ml` is a lightweight, modular Python library for **online machine learning**. It is designed to process and learn from data streams incrementally, one observation at a time. This makes it ideal for real-time applications such as industrial monitoring, financial forecasting, and streaming classification.

## Key Features

- **Online Forecasting:** Models like Holt-Winters, AR, and SNARIMAX that adapt to trends and seasonality.
- **Anomaly Detection:** A 3-tier approach combining statistical (Z-Score), geometric (Half-Space Trees), and predictive methods.
- **Streaming Classification:** Incremental versions of Logistic Regression, Naive Bayes, and Hoeffding Trees.
- **Data Pipelines:** Chain transformers (like StandardScaler) and predictors into unified streaming workflows.
- **Dynamic Feature Selection:** Online Pearson correlation to identify relevant features in real-time.
- **Interactive Dashboard:** Built-in Streamlit dashboard for live visualization of streams and model performance.

## Installation

### Standard Installation
```bash
pip install flow-ml
```

### Development Setup
To contribute to `flow-ml`, follow these steps to set up a virtual environment and development tools:

1. **Clone and Navigate:**
   ```bash
   git clone https://github.com/your-repo/flow-ml.git
   cd flow-ml
   ```

2. **Create Virtual Environment:**
   ```bash
   python3 -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install in Editable Mode with Dev Tools:**
   ```bash
   pip install --upgrade pip
   pip install -e ".[dev]"
   ```

4. **Initialize Pre-commit Hooks:**
   ```bash
   pre-commit install
   ```

## Development Standards

We strictly adhere to the following tools for code quality:
- **Linting & Formatting:** [Ruff](https://github.com/astral-sh/ruff)
- **Type Checking:** [MyPy](http://mypy-lang.org/) (Strict mode)
- **Testing:** [Pytest](https://pytest.org/) with coverage reporting

Run the full quality suite:
```bash
ruff check .
mypy src
pytest
```

## Quick Start: Forecasting

```python
from flow_ml.forecasting import HoltWinters

# Initialize a seasonal model
model = HoltWinters(season_length=24, alpha=0.3)

# Process a stream
for x, y in stream:
    # 1. Predict the next value
    y_pred = model.predict_one(x)

    # 2. Learn from the actual value
    model.learn_one(x, y)
```

## Industrial Anomaly Detection

```python
from flow_ml.anomaly import AnomalyEnsemble, ZScoreDetector, HalfSpaceTrees

ensemble = AnomalyEnsemble({
    "stat": ZScoreDetector(feature_name="temp"),
    "geom": HalfSpaceTrees(limits={"temp": [0, 100]})
})

# Get a score between 0.0 and 1.0
score = ensemble.score_one({"temp": 95.0})
```

## Real-time Dashboard

Launch the interactive dashboard to see the library in action:

```bash
streamlit run app.py
```

## Project Structure

- `src/flow_ml/base`: Core interfaces for all model types.
- `src/flow_ml/forecasting`: Time series models and ensembles.
- `src/flow_ml/anomaly`: Detectors and multi-model ensembles.
- `src/flow_ml/classification`: Incremental classifiers.
- `src/flow_ml/preprocessing`: Streaming transformers and feature selection.
- `src/flow_ml/compose`: Pipeline implementation.
- `src/flow_ml/stats`: Welford's algorithm and online correlation.

## License

MIT
