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


class GradualDrift(DriftScenario):
    """
    Simulates a slow, linear transition in the data distribution.
    """
    def __init__(self, start_index: int, duration: int, final_shift: float):
        super().__init__(start_index)
        self.duration = duration
        self.final_shift = final_shift

    def apply(self, data: np.ndarray) -> np.ndarray:
        drifted_data = data.copy()
        end_index = self.start_index + self.duration

        # Linear slope calculation for the drift transition
        for i in range(self.start_index, min(end_index, len(data))):
            progress = (i - self.start_index) / self.duration
            drifted_data[i] += progress * self.final_shift

        # Maintain the final shift for all data after the duration
        if end_index < len(data):
            drifted_data[end_index:] += self.final_shift

        return drifted_data
