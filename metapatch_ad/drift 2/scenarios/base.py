"""
__author__ = "Noel Jacob"
__copyright__ = "Copyright 2024, MetaPatch-AD"
__license__ = "MIT"
__version__ = "1.0.0"
__maintainer__ = "Noel Jacob"
__email__ = "noel.jacob@mautourco.com"
"""


from abc import ABC, abstractmethod
import numpy as np


class DriftScenario(ABC):
    """
    Abstract Base Class for all concept drift scenarios.

    This class defines the interface for injecting distribution shifts into
    time-series data. It is used to simulate non-stationary environments
    as described in Research Proposal Section 6.1.

    Parameters:
        start_index (int): The index in the time series where drift begins.
    """
    def __init__(self, start_index: int):
        self.start_index = start_index

    @abstractmethod
    def apply(self, data: np.ndarray) -> np.ndarray:
        """
        Applies a specific drift transformation to the provided data.

        Parameters:
            data (np.ndarray): The original stationary data array.

        Returns:
            np.ndarray: The transformed data containing concept drift.
        """
        pass

    def __repr__(self):
        return f"{self.__class__.__name__}(start_index={self.start_index})"
