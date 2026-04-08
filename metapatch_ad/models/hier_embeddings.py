"""
__author__ = "Noel Jacob"
__copyright__ = "Copyright 2024, MetaPatch-AD"
__license__ = "MIT"
__version__ = "1.0.0"
__maintainer__ = "Noel Jacob"
__email__ = "noel.jacob@mautourco.com"
"""


import torch
import torch.nn as nn


class HierarchicalEmbedding(nn.Module):
    """
    Implements Hierarchical Temporal and Variable Embeddings.

    This class encodes multiscale temporal patterns and variable-specific
    identities to guide selective adaptation under concept drift.
    Ref: Research Proposal Section 6.2e.

    Parameters:
        num_variables (int): The number of multivariate channels in the dataset.
        d_model (int): The dimension of the latent space (hidden state).
        embed_type (str): Type of temporal encoding ('fixed' or 'learned').
    """
    def __init__(self, num_variables: int, d_model: int, embed_type: str = 'learned'):
        super(HierarchicalEmbedding, self).__init__()

        self.d_model = d_model
        self.num_variables = num_variables

        # Variable-specific embeddings (Source 293: Relational dependencies)
        self.variable_embedding = nn.Embedding(num_variables, d_model)

        # Temporal Hierarchy (Source 31: Multi-scale temporal structure)
        # Month (1-12), Day (1-31), Weekday (0-6), Hour (0-23)
        self.month_embedding = nn.Embedding(13, d_model)
        self.day_embedding = nn.Embedding(32, d_model)
        self.weekday_embedding = nn.Embedding(7, d_model)
        self.hour_embedding = nn.Embedding(24, d_model)

    def forward(self, temporal_marks: torch.Tensor) -> torch.Tensor:
        """
        Generates hierarchical embeddings based on time features.

        Parameters:
            temporal_marks (torch.Tensor): Tensor containing [Month, Day, Weekday, Hour].
                                           Shape: [Batch, Seq_Len, 4]

        Returns:
            torch.Tensor: Aggregated temporal embeddings.
                          Shape: [Batch, Seq_Len, d_model]
        """
        # Extract hierarchical components from temporal_marks
        month_idx = temporal_marks[:, :, 0]
        day_idx = temporal_marks[:, :, 1]
        weekday_idx = temporal_marks[:, :, 2]
        hour_idx = temporal_marks[:, :, 3]

        # Sum the embeddings across scales
        temporal_embedding = (self.month_embedding(month_idx) +
                              self.day_embedding(day_idx) +
                              self.weekday_embedding(weekday_idx) +
                              self.hour_embedding(hour_idx))

        return temporal_embedding

    def get_variable_context(self) -> torch.Tensor:
        """
        Provides embeddings for each variable to the adapter modules.

        Returns:
            torch.Tensor: Embeddings for all variables.
                          Shape: [num_variables, d_model]
        """
        indices = torch.arange(self.num_variables).to(self.variable_embedding.weight.device)
        return self.variable_embedding(indices)
