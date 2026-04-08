"""
__author__ = "Noel Jacob"
__copyright__ = "Copyright 2024, MetaPatch-AD"
__license__ = "MIT"
__version__ = "1.0.0"
__maintainer__ = "Noel Jacob"
__email__ = "noel.jacob@mautourco.com"
"""


import os
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset
from sklearn.preprocessing import StandardScaler


class ETTHourlyDataset(Dataset):
    """
    Handles loading, preprocessing, and windowing for the ETT Hourly datasets.

    Parameters:
        root_path (str): Directory containing the raw CSV files.
        data_filename (str): Name of the specific ETT file (e.g., 'ETTh1.csv').
        flag (str): Data split mode ('train', 'val', or 'test').
        size (list): List containing [sequence_length, label_length, prediction_length].
        features (str): Forecasting strategy ('M' for multivariate, 'S' for univariate).
        target_column (str): Name of the variable to be predicted.
        scale (bool): Whether to apply Z-score standardization.

    Returns:
        tuple: (input_sequence, target_sequence, input_time_marks, target_time_marks)
    """
    def __init__(self, root_path: str, data_filename: str = 'ETTh1.csv',
                 flag: str = 'train', size: list = None,
                 features: str = 'M', target_column: str = 'OT', scale: bool = True):

        if size is None:
            self.sequence_length = 96
            self.label_length = 48
            self.prediction_length = 24
        else:
            self.sequence_length = size[0]
            self.label_length = size[1]
            self.prediction_length = size[2]

        split_map = {'train': 0, 'val': 1, 'test': 2}
        self.set_type = split_map[flag]

        self.features = features
        self.target_column = target_column
        self.scale = scale
        self.root_path = root_path
        self.data_filename = data_filename

        self.__read_data__()

    def __read_data__(self):
        """
        Internal method to load CSV, apply standardization, and generate time features.
        """
        self.data_scaler = StandardScaler()
        file_path = os.path.join(self.root_path, self.data_filename)
        raw_dataframe = pd.read_csv(file_path)

        # Standard ETT split boundaries: 12 months train, 4 months val, 4 months test
        border_start_indices = [0, 12 * 30 * 24, 16 * 30 * 24]
        border_end_indices = [12 * 30 * 24, 16 * 30 * 24, 20 * 30 * 24]

        current_border_start = border_start_indices[self.set_type]
        current_border_end = border_end_indices[self.set_type]

        if self.features in ['M', 'MS']:
            data_columns = raw_dataframe.columns[1:]
            processed_dataframe = raw_dataframe[data_columns]
        elif self.features == 'S':
            processed_dataframe = raw_dataframe[[self.target_column]]
        else:
            processed_dataframe = raw_dataframe

        if self.scale:
            training_segment = processed_dataframe[border_start_indices[0]:border_end_indices[0]]
            self.data_scaler.fit(training_segment.values)
            normalized_values = self.data_scaler.transform(processed_dataframe.values)
        else:
            normalized_values = processed_dataframe.values

        # Hierarchical Time Features: Month, Day, Weekday, Hour
        timestamp_segment = raw_dataframe[['date']][current_border_start:current_border_end]
        timestamp_segment['date'] = pd.to_datetime(timestamp_segment['date'])

        hierarchical_time_data = timestamp_segment['date'].apply(
            lambda row: [row.month, row.day, row.dayofweek, row.hour]
        ).values

        self.temporal_marks = np.array(hierarchical_time_data.tolist())
        self.data_values = normalized_values[current_border_start:current_border_end]

    def __getitem__(self, index: int):
        """
        Retrieves a windowed sample and its corresponding timestamps.
        """
        input_start = index
        input_end = input_start + self.sequence_length
        target_start = input_end - self.label_length
        target_end = target_start + self.label_length + self.prediction_length

        sequence_input = self.data_values[input_start:input_end]
        sequence_target = self.data_values[target_start:target_end]
        temporal_input = self.temporal_marks[input_start:input_end]
        temporal_target = self.temporal_marks[target_start:target_end]

        return (torch.tensor(sequence_input, dtype=torch.float32),
                torch.tensor(sequence_target, dtype=torch.float32),
                torch.tensor(temporal_input, dtype=torch.long),
                torch.tensor(temporal_target, dtype=torch.long))

    def __len__(self) -> int:
        return len(self.data_values) - self.sequence_length - self.prediction_length + 1

    def inverse_transform(self, data: np.ndarray) -> np.ndarray:
        """
        Converts normalized data back to original physical units.
        """
        return self.data_scaler.inverse_transform(data)
