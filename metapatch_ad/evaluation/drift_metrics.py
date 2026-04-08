"""
__author__ = "Noel Jacob"
__copyright__ = "Copyright 2024, MetaPatch-AD"
__license__ = "MIT"
__version__ = "1.0.0"
__maintainer__ = "Noel Jacob"
__email__ = "noel.jacob@mautourco.com"
"""


import numpy as np


def calculate_recovery_time(losses: list, drift_index: int, baseline_error: float,
                            tolerance: float = 0.1, max_window: int = 500) -> int:
    """
    Calculates the number of steps required for the model to recover
    to a stable error range after a drift event.

    Ref: Proposal Section 6.4 (Evaluation Metrics).

    Args:
        losses (list): The sequence of loss values.
        drift_index (int): The index where drift was detected/injected.
        baseline_error (float): The average error before drift occurred.
        tolerance (float): Allowable deviation from baseline (e.g., 10%).
        max_window (int): Maximum steps to look ahead before declaring 'No Recovery'.

    Returns:
        int: Number of steps to recover. Returns max_window if not recovered.
    """
    target_level = baseline_error * (1 + tolerance)

    # Slice loss from the drift point onwards
    post_drift_losses = losses[drift_index : drift_index + max_window]

    # We use a moving average to smooth out noise for recovery detection
    window_size = 10

    for i in range(len(post_drift_losses) - window_size):
        # Calculate moving average of current window
        current_avg = np.mean(post_drift_losses[i : i + window_size])

        if current_avg <= target_level:
            return i  # Found recovery point

    return max_window


def calculate_auec(losses: list, start_index: int, end_index: int) -> float:
    """
    Calculates Area Under the Error Curve (AUEC).

    This metric captures the total cumulative performance degradation
    during a drift episode. Lower is better.

    Args:
        losses (list): List of error values.
        start_index (int): Start of the evaluation window.
        end_index (int): End of the evaluation window.

    Returns:
        float: The integral (sum) of errors over the period.
    """
    segment = losses[start_index:end_index]
    return np.sum(segment)


def calculate_drift_stats(losses: list, drift_indices: list, baseline_window: int = 50):
    """
    Generates a summary report for all drift events in the simulation.

    Args:
        losses (list): Full list of online losses.
        drift_indices (list): Points where drift occurred.

    Returns:
        dict: Summary statistics (Mean Recovery Time, Total AUEC, etc.)
    """
    recovery_times = []
    performance_drops = []

    for drift_idx in drift_indices:
        if drift_idx < baseline_window:
            continue

        # Calculate Baseline (average error of 50 steps before drift)
        baseline = np.mean(losses[drift_idx - baseline_window : drift_idx])

        # Calculate Performance Drop (Peak error immediately after drift - Baseline)
        # We look at the next 10 steps for the peak
        peak_error = np.max(losses[drift_idx : drift_idx + 10])
        drop = peak_error - baseline
        performance_drops.append(drop)

        # Calculate Recovery Time
        rec_time = calculate_recovery_time(losses, drift_idx, baseline)
        recovery_times.append(rec_time)

    return {
        "mean_recovery_time": np.mean(recovery_times) if recovery_times else 0,
        "mean_performance_drop": np.mean(performance_drops) if performance_drops else 0,
        "total_drifts_analyzed": len(recovery_times)
    }
