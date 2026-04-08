"""
__author__ = "Noel Jacob"
__copyright__ = "Copyright 2024, MetaPatch-AD"
__license__ = "MIT"
__version__ = "1.0.0"
__maintainer__ = "Noel Jacob"
__email__ = "noel.jacob@mautourco.com"
"""


class PageHinkley:
    """
    Page-Hinkley Test (PHT) for detecting abrupt changes in signal mean.

    This detector tracks the cumulative sum of the difference between the
    observed values and their running mean. It is particularly effective
    for the 'Sudden Drift' scenario described in the proposal.

    Ref: Page, E. S. (1954). Continuous Inspection Schemes.

    Parameters:
        threshold (float): The detection threshold (lambda). Higher values
                           reduce false alarms but increase detection delay.
        min_instances (int): Minimum number of samples seen before checking.
        delta (float): The magnitude of change to ignore (tolerance).
        alpha (float): Forget factor for the running mean (weight of new data).
    """
    def __init__(self, threshold: float = 50.0, min_instances: int = 30,
                 delta: float = 0.005, alpha: float = 0.99):
        self.threshold = threshold
        self.min_instances = min_instances
        self.delta = delta
        self.alpha = alpha

        self.sum_t = 0.0      # Cumulative sum
        self.x_mean = 0.0     # Running mean
        self.sample_count = 0
        self.min_sum_t = 0.0  # Minimum cumulative sum observed so far

    def update(self, value: float) -> bool:
        """
        Updates the statistics with a new error value and checks for drift.

        Args:
            value (float): The absolute error from the forecasting model.

        Returns:
            bool: True if abrupt drift is detected.
        """
        self.sample_count += 1

        # 1. Update Running Mean
        # We use a fading factor (alpha) to emphasize recent data slightly
        self.x_mean = self.alpha * self.x_mean + (1 - self.alpha) * value

        # 2. Update Cumulative Sum (CUSUM style)
        # sum_t accumulates deviations from the mean
        self.sum_t += (value - self.x_mean - self.delta)

        # 3. Track Minimum Sum
        if self.sum_t < self.min_sum_t:
            self.min_sum_t = self.sum_t

        # 4. Check Threshold Condition
        # If the current sum rises significantly above the minimum observed sum,
        # it indicates a systematic upward shift in error.
        drift_detected = False
        if self.sample_count > self.min_instances:
            if self.sum_t - self.min_sum_t > self.threshold:
                drift_detected = True

        return drift_detected

    def reset(self):
        """Resets the detector statistics after a drift is confirmed."""
        self.sum_t = 0.0
        self.min_sum_t = 0.0
        self.sample_count = 0
        # We generally do NOT reset x_mean entirely, or we reset it to the current value
        # to start the new regime fresh.
        self.x_mean = 0.0
