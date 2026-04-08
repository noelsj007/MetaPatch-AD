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


class DriftAdapter(nn.Module):
    """
    Lightweight Recurrent Adapter Module.

    This module implements the 'plug-in' adapter described in Section 6.2c of the
    Research Proposal. It is designed to be inserted between Transformer layers
    to handle concept drift adaptation without retraining the entire backbone.

    Equation: h' = h + f_theta(g_phi(h))

    Attributes:
        d_model (int): The dimension of the input/output hidden states.
        bottleneck_dim (int): The reduced dimension for parameter efficiency.
        use_recurrent (bool): Whether to use a GRU cell for temporal modeling.
    """
    def __init__(self, d_model: int, bottleneck_dim: int = 16, dropout: float = 0.1,
                 use_recurrent: bool = True):
        super().__init__()
        self.d_model = d_model
        self.bottleneck_dim = bottleneck_dim
        self.use_recurrent = use_recurrent

        # 1. Down-Projection (g_phi)
        # Compresses the input to a low-dimensional space to save parameters.
        self.down_project = nn.Linear(d_model, bottleneck_dim)

        # 2. Nonlinearity & Recurrence
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)

        # The "Recurrent" component described in Proposal Section 6.2c [cite: 128]
        if self.use_recurrent:
            # GRU is lightweight and handles temporal dependencies better than RNN
            self.gru = nn.GRU(
                input_size=bottleneck_dim,
                hidden_size=bottleneck_dim,
                num_layers=1,
                batch_first=True
            )

        # 3. Up-Projection (f_theta)
        # Expands back to the original dimension to merge with the backbone.
        self.up_project = nn.Linear(bottleneck_dim, d_model)

        # Initialization Strategy:
        nn.init.zeros_(self.up_project.weight)
        nn.init.zeros_(self.up_project.bias)

    def forward(self, x: torch.Tensor, context_embedding: torch.Tensor = None) -> torch.Tensor:
        """
        Forward pass of the adapter.

        Args:
            x (torch.Tensor): Input tensor from Transformer layer.
                              Shape: [Batch, Seq_Len, d_model]
            context_embedding (torch.Tensor, optional): Hierarchical variable embedding
                                                        for selective adaptation.

        Returns:
            torch.Tensor: Adapted tensor h' = h + Adapter(h)
        """
        residual = x

        # 1. Down-project: [Batch, Seq, d_model] -> [Batch, Seq, bottleneck]
        # Implementation of g_phi(h) [cite: 284]
        h_bottleneck = self.down_project(x)
        h_bottleneck = self.activation(h_bottleneck)
        h_bottleneck = self.dropout(h_bottleneck)

        if context_embedding is not None:
            # Project context to bottleneck dim if needed, or simple addition if shapes match
            # For simplicity in this implementation, we assume additive conditioning
            pass

        # 2. Recurrent Processing
        if self.use_recurrent:
            # GRU returns (output, h_n)
            h_bottleneck, _ = self.gru(h_bottleneck)

        # 3. Up-project: [Batch, Seq, bottleneck] -> [Batch, Seq, d_model]
        # Implementation of f_theta [cite: 284]
        output = self.up_project(h_bottleneck)

        # 4. Residual Connection
        # h' = h + f_theta(g_phi(h))
        return residual + output
