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
from collections import OrderedDict


def functional_forward(model: nn.Module, adapter_params: OrderedDict,
                       x: torch.Tensor, x_mark: torch.Tensor = None) -> torch.Tensor:
    """
    Stateless forward pass through PatchTST using explicit adapter parameters.

    MAML requires differentiating through inner-loop gradient steps. Standard
    in-place parameter updates break the computation graph. This function uses
    torch.func.functional_call to run the model with replacement adapter
    parameters while keeping the backbone's own (frozen) parameters.

    Args:
        model (nn.Module): PatchTST backbone with adapters.
        adapter_params (OrderedDict): Adapter parameters to use instead of model's own.
            Keys are full parameter names (e.g. 'adapters.0.down_project.weight').
        x (torch.Tensor): Input sequence [Batch, Seq_Len, Channels].
        x_mark (torch.Tensor): Temporal marks [Batch, Seq_Len, 4].

    Returns:
        torch.Tensor: Forecast [Batch, Pred_Len, Channels].
    """
    # functional_call replaces only the parameters present in the dict;
    # all other parameters (frozen backbone) are used as-is from the module.
    return torch.func.functional_call(model, adapter_params, (x, x_mark))
