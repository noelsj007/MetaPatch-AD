"""
__author__ = "Noel Jacob"
__copyright__ = "Copyright 2024, MetaPatch-AD"
__license__ = "MIT"
__version__ = "1.0.0"
__maintainer__ = "Noel Jacob"
__email__ = "noel.jacob@mautourco.com"
"""


import numpy as np
from collections import deque


class ADWIN:
    """
    ADaptive WINdowing (ADWIN) drift detector.

    This algorithm maintains a variable-length window of recent data stream items.
    It automatically cuts the window when the means of two sub-windows differ
    significantly, signaling a concept drift.

    Reference: Bifet, A., & Gavalda, R. (2007). Learning from Time-Changing Data with Adaptive Windowing.

    Parameters:
        delta (float): Confidence value (0 < delta < 1). Lower values make it less sensitive.
    """
    def __init__(self, delta: float = 0.002):
        self.delta = delta
        self.window = deque()
        self.total = 0.0
        self.variance = 0.0
        self.width = 0
        self.bucket_size = 0

    def update(self, value: float) -> bool:
        """
        Adds a new value to the window and checks for drift.

        Args:
            value (float): The error or residual from the forecasting model.

        Returns:
            bool: True if drift is detected (window was cut), False otherwise.
        """
        self.window.append(value)
        self.width += 1
        self.total += value

        drift_detected = False

        # Check for cut condition
        if self.width > 1:
            drift_detected = self._check_cut()

        return drift_detected

    def _check_cut(self) -> bool:
        """
        Internal method to check if the window needs to be shrunk.
        Checks all possible split points of the current window.
        """
        # Efficient implementation note:
        # In a production C++ implementation, we use buckets.
        # For this Python thesis version, we perform a linear scan which is
        # readable and sufficient for the ETT dataset scale.

        has_cut = False
        n1 = 0
        n0 = self.width
        sum1 = 0.0
        sum0 = self.total

        # Iterate backwards to find the optimal cut point
        # We look for significant difference between "old" (0) and "recent" (1) sub-windows
        for i in range(self.width - 1, 0, -1):
            val = self.window[i]
            sum1 += val
            sum0 -= val
            n1 += 1
            n0 -= 1

            mu1 = sum1 / n1
            mu0 = sum0 / n0

            # Harmonic mean of window sizes
            m = 1.0 / (1.0/n0 + 1.0/n1)

            # Hoeffding bound calculation (The "ADWIN Cut" threshold)
            # larger differences require smaller epsilon to trigger
            delta_prime = self.delta / self.width
            epsilon = np.sqrt((1.0 / (2 * m)) * np.log(4 / delta_prime))

            if np.abs(mu0 - mu1) > epsilon:
                # Drift Detected: The means are statistically different
                # Drop the "old" data (index 0 to i)
                self._shrink_window(i)
                has_cut = True
                break

        return has_cut

    def _shrink_window(self, split_index: int):
        """
        Shrinks the window by removing the oldest elements up to split_index.
        """
        # Remove elements from the left (oldest)
        # In deque, we popleft()
        remove_count = split_index
        for _ in range(remove_count):
            val = self.window.popleft()
            self.total -= val
            self.width -= 1

    def reset(self):
        """Resets the detector statistics."""
        self.window.clear()
        self.total = 0.0
        self.width = 0
