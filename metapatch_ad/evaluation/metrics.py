"""
__author__ = "Noel Jacob"
__copyright__ = "Copyright 2024, MetaPatch-AD"
__license__ = "MIT"
__version__ = "1.0.0"
__maintainer__ = "Noel Jacob"
__email__ = "noel.jacob@mautourco.com"
"""


import numpy as np


def mse(predictions: np.ndarray, actuals: np.ndarray) -> float:
    """Mean Squared Error."""
    return np.mean((predictions - actuals) ** 2)


def mae(predictions: np.ndarray, actuals: np.ndarray) -> float:
    """Mean Absolute Error."""
    return np.mean(np.abs(predictions - actuals))


def rmse(predictions: np.ndarray, actuals: np.ndarray) -> float:
    """Root Mean Squared Error."""
    return np.sqrt(mse(predictions, actuals))


def mape(predictions: np.ndarray, actuals: np.ndarray, epsilon: float = 1e-8) -> float:
    """Mean Absolute Percentage Error."""
    return np.mean(np.abs((actuals - predictions) / (np.abs(actuals) + epsilon))) * 100


def compute_all_metrics(predictions: np.ndarray, actuals: np.ndarray) -> dict:
    """
    Compute all forecasting metrics.

    Args:
        predictions: Model predictions array.
        actuals: Ground truth array.

    Returns:
        dict: Dictionary with MSE, MAE, RMSE, and MAPE values.
    """
    return {
        "MSE": mse(predictions, actuals),
        "MAE": mae(predictions, actuals),
        "RMSE": rmse(predictions, actuals),
        "MAPE": mape(predictions, actuals),
    }


def compute_windowed_metrics(predictions: np.ndarray, actuals: np.ndarray,
                             drift_indices: list, pre_window: int = 50,
                             post_window: int = 100) -> dict:
    """
    Compute metrics separately for pre-drift and post-drift periods.

    Args:
        predictions: Full predictions array.
        actuals: Full actuals array.
        drift_indices: List of drift detection indices.
        pre_window: Number of steps before first drift for baseline metrics.
        post_window: Number of steps after each drift for post-drift metrics.

    Returns:
        dict: Baseline metrics and per-drift-event post-drift metrics.
    """
    results = {}

    # Baseline metrics (before any drift)
    if drift_indices and drift_indices[0] > pre_window:
        first_drift = drift_indices[0]
        baseline_preds = predictions[:first_drift]
        baseline_actuals = actuals[:first_drift]
        results["baseline"] = compute_all_metrics(baseline_preds, baseline_actuals)
    else:
        results["baseline"] = compute_all_metrics(predictions[:pre_window],
                                                   actuals[:pre_window])

    # Post-drift metrics for each drift event
    drift_metrics = []
    for i, drift_idx in enumerate(drift_indices):
        end_idx = min(drift_idx + post_window, len(predictions))
        if drift_idx < len(predictions):
            post_preds = predictions[drift_idx:end_idx]
            post_actuals = actuals[drift_idx:end_idx]
            if len(post_preds) > 0:
                drift_metrics.append({
                    "drift_index": drift_idx,
                    **compute_all_metrics(post_preds, post_actuals)
                })
    results["post_drift"] = drift_metrics

    # Overall metrics
    results["overall"] = compute_all_metrics(predictions, actuals)

    return results


def print_metrics_table(metrics: dict):
    """Print a formatted metrics table."""
    print("\n" + "=" * 55)
    print("          Forecasting Metrics Summary")
    print("=" * 55)
    print(f"{'Period':<20} {'MSE':>8} {'MAE':>8} {'RMSE':>8} {'MAPE':>8}")
    print("-" * 55)

    for period_name, period_metrics in metrics.items():
        if period_name == "post_drift":
            for i, dm in enumerate(period_metrics):
                label = f"Post-drift #{i+1}"
                print(f"{label:<20} {dm['MSE']:>8.4f} {dm['MAE']:>8.4f} "
                      f"{dm['RMSE']:>8.4f} {dm['MAPE']:>7.1f}%")
        else:
            m = period_metrics
            label = period_name.capitalize()
            print(f"{label:<20} {m['MSE']:>8.4f} {m['MAE']:>8.4f} "
                  f"{m['RMSE']:>8.4f} {m['MAPE']:>7.1f}%")

    print("=" * 55)
