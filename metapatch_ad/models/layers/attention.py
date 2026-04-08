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
import math


class FullAttention(nn.Module):
    """
    Implements Scaled Dot-Product Attention (Equation 1 in Proposal).

    Formula: Attention(Q, K, V) = softmax(QK^T / sqrt(d_k))V
    Ref:

    Parameters:
        scale (float): Scaling factor (usually sqrt(d_k)).
        attention_dropout (float): Dropout probability for attention weights.
        output_attention (bool): Whether to return the attention weights for visualization.
    """
    def __init__(self, scale: float = None, attention_dropout: float = 0.1, output_attention: bool = False):
        super(FullAttention, self).__init__()
        self.scale = scale
        self.output_attention = output_attention
        self.dropout = nn.Dropout(attention_dropout)

    def forward(self, queries: torch.Tensor, keys: torch.Tensor, values: torch.Tensor,
                attn_mask: torch.Tensor = None):
        """
        Args:
            queries: [Batch, L, H, D]
            keys: [Batch, S, H, D]
            values: [Batch, S, H, D]
            attn_mask: Mask for attention (optional).

        Returns:
            torch.Tensor: Context vector.
            torch.Tensor: Attention weights (if output_attention is True).
        """
        B, L, H, E = queries.shape
        _, S, _, _ = keys.shape
        scale = self.scale or (1. / math.sqrt(E))

        # 1. Dot Product (QK^T)
        scores = torch.einsum("blhe,bshe->bhls", queries, keys)

        # 2. Scaling
        scores = scores * scale

        # 3. Masking (Optional)
        if attn_mask is not None:
            scores.masked_fill_(attn_mask, -np.inf)

        # 4. Softmax (Equation 1)
        A = self.dropout(torch.softmax(scores, dim=-1))

        # 5. Weighted Sum (V)
        V = torch.einsum("bhls,bshe->blhe", A, values)

        if self.output_attention:
            return V.contiguous(), A
        else:
            return V.contiguous(), None


class AttentionLayer(nn.Module):
    """
    Multi-Head Attention Layer wrapper.

    Manages the linear projections for Queries, Keys, and Values before
    passing them to the FullAttention mechanism.

    Parameters:
        d_model (int): Input dimension.
        n_heads (int): Number of attention heads.
        d_keys (int): Dimension of keys (optional).
        d_values (int): Dimension of values (optional).
    """
    def __init__(self, attention_mechanism: nn.Module, d_model: int, n_heads: int,
                 d_keys: int = None, d_values: int = None):
        super(AttentionLayer, self).__init__()

        d_keys = d_keys or (d_model // n_heads)
        d_values = d_values or (d_model // n_heads)

        self.inner_attention = attention_mechanism
        self.query_projection = nn.Linear(d_model, d_keys * n_heads)
        self.key_projection = nn.Linear(d_model, d_keys * n_heads)
        self.value_projection = nn.Linear(d_model, d_values * n_heads)
        self.out_projection = nn.Linear(d_values * n_heads, d_model)

        self.n_heads = n_heads

    def forward(self, queries: torch.Tensor, keys: torch.Tensor, values: torch.Tensor,
                attn_mask: torch.Tensor = None):
        B, L, _ = queries.shape
        _, S, _ = keys.shape
        H = self.n_heads

        # Project and reshape to [Batch, Len, Heads, Dim]
        Q = self.query_projection(queries).view(B, L, H, -1)
        K = self.key_projection(keys).view(B, S, H, -1)
        V = self.value_projection(values).view(B, S, H, -1)

        # Apply Attention Mechanism
        out, attn = self.inner_attention(Q, K, V, attn_mask)

        # Reshape back and project output
        out = out.view(B, L, -1)
        return self.out_projection(out), attn
