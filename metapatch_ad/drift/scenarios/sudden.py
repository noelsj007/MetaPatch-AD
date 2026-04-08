"""
__author__ = "Noel Jacob"
__copyright__ = "Copyright 2024, MetaPatch-AD"
__license__ = "MIT"
__version__ = "1.0.0"
__maintainer__ = "Noel Jacob"
__email__ = "noel.jacob@mautourco.com"
"""


import numpy as np
from .base import DriftScenario


class SuddenDrift(DriftScenario):
    """
    Implements sudden distribution shifts in time-series data.

    This class simulates abrupt changes in the mean or variance
    at a specific timestamp.

    Parameters:
        start_index (int): The index where the abrupt shift occurs.
        shift_value (float): The constant value added to the mean.
        scale_factor (float): The multiplier applied to the variance.
    """
    def __init__(self, start_index: int, shift_value: float = 0.0, scale_factor: float = 1.0):
        super().__init__(start_index)
        self.shift_value = shift_value
        self.scale_factor = scale_factor

    def apply(self, data: np.ndarray) -> np.ndarray:
        """
        Applies a sharp mean shift or variance change to the data segment.

        Parameters:
            data (np.ndarray): The input stationary time-series array.

        Returns:
            np.ndarray: The modified array with sudden drift injected.
        """
        # Create a copy to avoid modifying the original stationary dataset
        drifted_data = data.copy()

        # Apply the transformation only from the start_index onwards
        segment = drifted_data[self.start_index:]

        # Apply variance scaling first, then the mean shift
        drifted_data[self.start_index:] = (segment * self.scale_factor) + self.shift_value

        return drifted_data

    def __overview__(self):
        """
        Overview of the SuddenDrift class.
        - Purpose: To simulate immediate distributional changes (Section 6.1).
        - Parameters: start_index (int), shift_value (float), scale_factor (float).
        - Returns: Transformed numpy array with the applied shift.
        """
        pass
