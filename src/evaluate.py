"""Forecast scoring helpers."""

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error


def score_forecast(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    """Calculate MAE, RMSE, and Nash-Sutcliffe efficiency."""
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    if actual.shape != predicted.shape:
        raise ValueError("Actual and predicted values must have identical shapes.")
    if not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError("Actual and predicted values must be finite.")

    denominator = float(np.sum((actual - np.mean(actual)) ** 2))
    nse = float("nan") if denominator == 0 else 1.0 - (
        float(np.sum((actual - predicted) ** 2)) / denominator
    )
    return {
        "MAE": float(mean_absolute_error(actual, predicted)),
        "RMSE": float(np.sqrt(mean_squared_error(actual, predicted))),
        "NSE": nse,
    }
