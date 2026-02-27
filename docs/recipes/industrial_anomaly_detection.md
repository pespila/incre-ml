# Recipe: Industrial Anomaly Detection for Manufacturing

In manufacturing environments, anomaly detection is critical for identifying equipment failure, process drift, and quality issues in real-time. This recipe demonstrates a multi-model approach using statistical, geometric, and predictive models.

## The 3-Tier Strategy

1.  **Statistical (Z-Score):** Detects "spikes" or "out-of-bounds" sensor readings using online mean and standard deviation.
2.  **Geometric (Half-Space Trees):** Detects unusual *combinations* of features (e.g., high pressure with low temperature) that might be missed by single-feature checks.
3.  **Predictive (Forecast-Error):** Detects pattern shifts by monitoring when a forecasting model's prediction error becomes unusually high.

## Example: Monitoring a Motor

```python
from flow_ml.anomaly import AnomalyEnsemble, ZScoreDetector, HalfSpaceTrees, PredictiveAnomalyDetector
from flow_ml.forecasting import HoltWinters

# 1. Initialize the detectors
detectors = {
    "zscore": ZScoreDetector(feature_name="temperature"),
    "hst": HalfSpaceTrees(n_trees=25, limits={"temperature": [20, 100], "vibration": [0, 10]}),
    "predictive": PredictiveAnomalyDetector(model=HoltWinters(season_length=24), feature_name="temperature")
}

# 2. Build the ensemble
ensemble = AnomalyEnsemble(detectors)

# 3. Processing the stream
for sensor_data in motor_stream:
    # Get the anomaly score (0.0 to 1.0)
    score = ensemble.score_one(sensor_data)

    if score > 0.8:
        print(f"CRITICAL ANOMALY: {score:.2f}")
        # Identify the cause
        print(f"Contributions: {ensemble.get_contributions(sensor_data)}")

    # Update models
    ensemble.learn_one(sensor_data)
```

## Mute and Recalibrate

After a maintenance event, you may want to reset the models so they don't treat the previous "broken" state as normal behavior.

```python
# Reset the entire stack after fixing the motor
ensemble.clear()
```

## Key Considerations for Industry
- **False Positives:** Use the ensemble's weighted scoring to reduce noise.
- **Explainability:** Use `get_contributions()` to understand which expert flagged the issue.
- **Normalization:** Ensure that the `limits` for `HalfSpaceTrees` reflect the expected operating range.
