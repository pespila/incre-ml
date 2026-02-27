# Recipe: Online Time Series Forecasting with Model Selection

Online machine learning for time series forecasting is a paradigm where models are updated incrementally as new data points arrive. This approach is particularly effective for streaming data where the underlying patterns (trend, seasonality) might change over time (concept drift).

## The Predict-then-Learn Cycle

In a streaming context, we follow a strict sequence for every incoming data point $y_t$:

1.  **Predict ($\hat{y}_t$):** Before the actual value $y_t$ is revealed, the model makes a prediction based on its current state.
2.  **Evaluate:** The true value $y_t$ arrives. We calculate the prediction error: $e_t = y_t - \hat{y}_t$.
3.  **Learn:** The model updates its internal parameters (e.g., smoothing levels, weights) using $e_t$ to improve its future performance.

## Dynamic Model Selection

A single forecasting model might not be the best choice for all segments of a time series. For example, a simple linear model might work well during stable periods, while a seasonal model might be better when a recurring pattern emerges.

The `ModelSelectorEnsemble` addresses this by:
-   Maintaining a pool of diverse candidate models.
-   Tracking the cumulative error (e.g., Mean Absolute Error) for each model.
-   Selecting the prediction from the model that currently has the lowest error.

### Example Usage

```python
from flow_ml.forecasting import ModelSelectorEnsemble, NaiveForecaster, HoltWinters
from flow_ml.base import MeanAbsoluteError

# 1. Define candidate models
models = {
    "naive": NaiveForecaster(),
    "holt_winters": HoltWinters(season_length=12, alpha=0.3, beta=0.1, gamma=0.1)
}

# 2. Initialize the ensemble
ensemble = ModelSelectorEnsemble(models)

# 3. Process a data stream
stream = [10, 11, 12, 13, 14, 15] # Synthetic data
for y in stream:
    # Get the prediction before learning the point
    y_pred = ensemble.predict_one({})

    # Update the ensemble with the actual value
    ensemble.learn_one({}, y)

    print(f"True: {y}, Pred: {y_pred:.2f}, Best Model: {ensemble.get_best_model()}")
```

## Key Benefits
-   **Adaptability:** The system can switch models if the data distribution changes.
-   **Efficiency:** No need to retrain on the entire history; only the most recent point is used for updates.
-   **Robustness:** By combining multiple experts, the system is less prone to catastrophic failures of a single model.
