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
import torch.nn.functional as F
from .attention import FullAttention, AttentionLayer


class TransformerAdapterLayer(nn.Module):
    """
    Custom Transformer Encoder Layer using Custom Attention and Adapter Injection.

    This layer replaces the standard PyTorch MultiheadAttention with our 
    custom 'AttentionLayer' to allow for attention map visualization and 
    strict adherence to the research proposal's mathematical formulation.

    Parameters:
        d_model (int): The number of expected features in the input.
        n_heads (int): The number of heads in the multihead attention models.
        d_ff (int): The dimension of the feedforward network model.
        dropout (float): The dropout value.
        activation (str): The activation function ('relu' or 'gelu').
        output_attention (bool): Whether to return attention weights for analysis.
    """

    def __init__(self, d_model: int, n_heads: int, d_ff: int = 256,
                 dropout: float = 0.1, activation: str = "relu",
                 output_attention: bool = False):
        super(TransformerAdapterLayer, self).__init__()

        # USE CUSTOM ATTENTION (Equation 1)
        self.self_attn = AttentionLayer(
            FullAttention(attention_dropout=dropout, output_attention=output_attention),
            d_model, n_heads
        )

        # Feed Forward Block
        self.linear1 = nn.Linear(d_model, d_ff)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(d_ff, d_model)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

        self.activation = F.relu if activation == "relu" else F.gelu

    def forward(self, src: torch.Tensor, src_mask: torch.Tensor = None,
                adapter_module: nn.Module = None):
        """
        Forward pass with custom attention and adapter injection.
        """
        # 1. Self-Attention Block
        # We pass src as Query, Key, and Value (Self-Attention)
        new_src, attn_weights = self.self_attn(src, src, src, attn_mask=src_mask)

        src = src + self.dropout1(new_src)
        src = self.norm1(src)

        # 2. Feed Forward Block
        src2 = self.linear2(self.dropout(self.activation(self.linear1(src))))
        src = src + self.dropout2(src2)
        src = self.norm2(src)

        # 3. Adapter Injection (Post-FFN, Post-Norm)
        if adapter_module is not None:
            src = adapter_module(src)

        return src, attn_weights
