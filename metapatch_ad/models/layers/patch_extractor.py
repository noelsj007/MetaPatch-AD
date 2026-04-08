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


class PositionalEmbedding(nn.Module):
    """
    Learnable Positional Embedding.

    Adds a learnable vector to each patch token to retain sequence order information,
    as Transformers are permutation invariant.

    Parameters:
        d_model (int): The dimension of the embeddings.
        max_len (int): Maximum sequence length supported.

    Returns:
        torch.Tensor: Positional embedding tensor broadcastable to input.
    """
    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        self.position_embedding = nn.Parameter(torch.zeros(1, max_len, d_model))
        nn.init.uniform_(self.position_embedding, -0.02, 0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Slice to match the current sequence length (number of patches)
        return x + self.position_embedding[:, :x.size(1), :]


class PatchEmbedding(nn.Module):
    """
    Transforms time-series data into patch embeddings.

    Implements the segmentation described in Section 6.2a:
    X [L x C] -> Patches [P x N]

    Parameters:
        d_model (int): The dimension of the Transformer latent space.
        patch_len (int): The length of each patch segment (P).
        stride (int): The step size between patches (non-overlapping if stride=patch_len).
        padding (int): Padding applied to the end of the sequence.
        dropout (float): Dropout probability.

    Returns:
        tuple: (embeddings, n_vars)
               embeddings: [Batch * Channels, Num_Patches, d_model]
               n_vars: Number of input channels (needed for reshaping later).
    """
    def __init__(self, d_model: int, patch_len: int, stride: int, padding: int, dropout: float):
        super().__init__()
        self.patch_len = patch_len
        self.stride = stride
        self.padding_patch = padding

        # Linear projection: maps a vector of size 'patch_len' to 'd_model'
        self.value_embedding = nn.Linear(patch_len, d_model, bias=False)
        self.position_embedding = PositionalEmbedding(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> tuple:
        """
        Args:
            x (torch.Tensor): Input sequence [Batch, Seq_Len, Channels]
        """
        # 1. Channel Independence: Flatten Batch and Channels
        n_vars = x.shape[2]
        x = x.permute(0, 2, 1)  # [Batch, Channels, Seq_Len]
        x = x.reshape(-1, x.shape[-1])  # [Batch * Channels, Seq_Len]

        # 2. Patching: Unfold the sequence into patches
        if self.padding_patch > 0:
            x = nn.functional.pad(x, (0, self.padding_patch))

        # Unfold creates [Batch * Channels, Num_Patches, Patch_Len]
        x = x.unfold(dimension=1, size=self.patch_len, step=self.stride)

        # 3. Projection: Map patches to latent space
        # [Batch * Channels, Num_Patches, d_model]
        x = self.value_embedding(x)

        # 4. Add Positional Encodings
        x = self.position_embedding(x)

        return self.dropout(x), n_vars
