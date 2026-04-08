"""
__author__ = "Noel Jacob"
__copyright__ = "Copyright 2024, MetaPatch-AD"
__license__ = "MIT"
__version__ = "1.0.0"
__maintainer__ = "Noel Jacob"
__email__ = "noel.jacob@mautourco.com"
"""


import torch
from torch.utils.data import Dataset
from .ett import ETTHourlyDataset
from ..drift.scenarios.base import DriftScenario


class DriftedDatasetWrapper(Dataset):
    """
    A wrapper to inject concept drift into an existing ETT dataset.

    This class takes a stationary dataset and applies a specified
    DriftScenario to the data values before they are returned.
    This allows for dynamic simulation of non-stationary environments
    as described in Research Proposal Section 6.1.

    Parameters:
        base_dataset (ETTHourlyDataset): The underlying stationary ETT dataset.
        scenario (DriftScenario): The drift transformation to apply.
    """
    def __init__(self, base_dataset: ETTHourlyDataset, scenario: DriftScenario):
        self.base_dataset = base_dataset
        self.scenario = scenario

        # We apply the drift to the entire data pool of the base dataset
        # to ensure consistency across windowed samples.
        # ETTHourlyDataset stores all values in a single array (data_values),
        # from which both input and target windows are sliced.
        self.drifted_data = self.scenario.apply(self.base_dataset.data_values)

    def __overview__(self):
        """
        Overview of the DriftedDatasetWrapper class.
        - Purpose: Merges stationary data with drift scenarios for on-the-fly simulation.
        - Parameters: base_dataset (ETTHourlyDataset), scenario (DriftScenario).
        - Returns: Drifted tensors (input, target) and original temporal marks.
        """
        pass

    def __getitem__(self, index: int):
        """
        Retrieves a windowed sample with drift applied to the values.

        Parameters:
            index (int): The starting index of the window.

        Returns:
            tuple: (drifted_input, drifted_target, temporal_input, temporal_target)
        """
        # Calculate indices using the same logic as the base dataset
        input_start = index
        input_end = input_start + self.base_dataset.sequence_length
        target_start = input_end - self.base_dataset.label_length
        target_end = target_start + self.base_dataset.label_length + self.base_dataset.prediction_length

        # Extract drifted values from the single data array
        sequence_input = self.drifted_data[input_start:input_end]
        sequence_target = self.drifted_data[target_start:target_end]

        # Extract original temporal marks (drift does not change time)
        temporal_input = self.base_dataset.temporal_marks[input_start:input_end]
        temporal_target = self.base_dataset.temporal_marks[target_start:target_end]

        return (torch.tensor(sequence_input, dtype=torch.float32),
                torch.tensor(sequence_target, dtype=torch.float32),
                torch.tensor(temporal_input, dtype=torch.long),
                torch.tensor(temporal_target, dtype=torch.long))

    def __len__(self) -> int:
        """
        Returns the total number of windowed samples available.
        """
        return len(self.base_dataset)
