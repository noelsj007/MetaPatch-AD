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
import numpy as np


def count_parameters(model: nn.Module):
    """
    Calculates the total and trainable parameters of the model.

    Ref: Research Proposal Section 6.4 (Computational Efficiency).

    Args:
        model (nn.Module): The PyTorch model to evaluate.

    Returns:
        dict: Contains 'total', 'trainable', 'frozen', and 'ratio' (percentage).
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen_params = total_params - trainable_params

    ratio = (trainable_params / total_params) * 100 if total_params > 0 else 0

    return {
        "total_params": total_params,
        "trainable_params": trainable_params,
        "frozen_params": frozen_params,
        "trainable_ratio_percent": f"{ratio:.2f}%"
    }


def estimate_flops(model: nn.Module, input_shape: tuple):
    """
    Estimates Floating Point Operations (FLOPs) for a single forward pass.

    Note: This provides a theoretical estimate based on linear layer dimensions.
    For precise hardware counters, external tools like 'thop' or 'fvcore' are recommended.

    Args:
        model (nn.Module): The model.
        input_shape (tuple): Input tensor shape (Batch, Seq_Len, Channels).

    Returns:
        float: Estimated GFLOPs (Giga FLOPs).
    """
    # Create dummy input
    dummy_input = torch.randn(*input_shape).to(next(model.parameters()).device)

    # Store hooks to count operations
    flops_count = []

    def linear_hook(module, input, output):
        # Linear layer FLOPs ~= 2 * Input_Dim * Output_Dim * Batch_Size
        # (Multiplication + Addition)
        if isinstance(module, nn.Linear):
            inp = input[0]
            batch_size = inp.shape[0]
            # Handle sequence dimensions if present
            if inp.dim() > 2:
                # Flatten batch and sequence
                num_elements = np.prod(inp.shape[:-1])
            else:
                num_elements = batch_size

            in_features = module.in_features
            out_features = module.out_features

            # 2 ops (mul + add) per element
            layer_flops = 2 * num_elements * in_features * out_features
            flops_count.append(layer_flops)

    # Register hooks on all Linear layers
    hooks = []
    for layer in model.modules():
        if isinstance(layer, nn.Linear):
            hooks.append(layer.register_forward_hook(linear_hook))

    # Run forward pass
    with torch.no_grad():
        model(dummy_input)

    # Remove hooks
    for h in hooks:
        h.remove()

    total_flops = sum(flops_count)
    return total_flops / 1e9  # Convert to GFLOPs


def print_model_efficiency(model: nn.Module):
    """
    Prints a formatted report of the model's efficiency statistics.
    Useful for the 'Results' section of the thesis.
    """
    stats = count_parameters(model)
    print("="*40)
    print("      Model Efficiency Report      ")
    print("="*40)
    print(f"Total Parameters:     {stats['total_params']:,}")
    print(f"Frozen Parameters:    {stats['frozen_params']:,}")
    print(f"Trainable Parameters: {stats['trainable_params']:,}")
    print(f"Trainable Ratio:      {stats['trainable_ratio_percent']}")
    print("="*40)

    if stats['trainable_params'] < 100000:
        print("✅ ADAPTER EFFICIENCY CONFIRMED")
        print("   (Trainable params < 100k implies rapid adaptation capability)")
    else:
        print("⚠️ HIGH PARAMETER COUNT")
        print("   (Check if backbone layers are correctly frozen)")
    print("="*40)
