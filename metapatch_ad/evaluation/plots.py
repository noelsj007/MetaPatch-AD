"""
__author__ = "Noel Jacob"
__copyright__ = "Copyright 2024, MetaPatch-AD"
__license__ = "MIT"
__version__ = "1.0.0"
__maintainer__ = "Noel Jacob"
__email__ = "noel.jacob@mautourco.com"
"""


import numpy as np
import matplotlib.pyplot as plt
import os


def plot_loss_with_drift(losses: list, drift_indices: list,
                         title: str = "Online Loss with Drift Events",
                         save_path: str = None):
    """
    Plot per-step loss with vertical markers at drift detection points.

    Args:
        losses: List of per-step loss values.
        drift_indices: List of indices where drift was detected.
        title: Plot title.
        save_path: If provided, save figure to this path.
    """
    fig, ax = plt.subplots(figsize=(14, 5))

    ax.plot(losses, linewidth=0.8, color='steelblue', alpha=0.7, label='MSE Loss')

    # Smoothed line
    window = 20
    if len(losses) > window:
        smoothed = np.convolve(losses, np.ones(window)/window, mode='valid')
        ax.plot(range(window-1, len(losses)), smoothed,
                linewidth=2, color='navy', label=f'Moving Avg (w={window})')

    for i, idx in enumerate(drift_indices):
        label = 'Drift Detected' if i == 0 else None
        ax.axvline(x=idx, color='red', linestyle='--', alpha=0.6, label=label)

    ax.set_xlabel('Timestep')
    ax.set_ylabel('MSE Loss')
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {save_path}")
    plt.close(fig)
    return fig


def plot_comparison(results_dict: dict, title: str = "Method Comparison",
                    save_path: str = None):
    """
    Compare loss curves from multiple experimental configurations.

    Args:
        results_dict: Dict mapping config names to their loss lists.
            e.g., {"Baseline": [...], "MetaPatch-AD (MAML)": [...]}
        title: Plot title.
        save_path: If provided, save figure to this path.
    """
    fig, ax = plt.subplots(figsize=(14, 5))

    colors = ['steelblue', 'darkorange', 'forestgreen', 'crimson', 'purple']
    window = 20

    for i, (name, losses) in enumerate(results_dict.items()):
        color = colors[i % len(colors)]
        ax.plot(losses, linewidth=0.4, alpha=0.3, color=color)
        if len(losses) > window:
            smoothed = np.convolve(losses, np.ones(window)/window, mode='valid')
            ax.plot(range(window-1, len(losses)), smoothed,
                    linewidth=2, color=color, label=name)

    ax.set_xlabel('Timestep')
    ax.set_ylabel('MSE Loss')
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {save_path}")
    plt.close(fig)
    return fig


def plot_recovery_analysis(losses: list, drift_indices: list,
                           baseline_window: int = 50,
                           analysis_window: int = 200,
                           save_path: str = None):
    """
    Detailed view of each drift event showing recovery behavior.

    Creates a subplot for each drift event with baseline, peak, and recovery marked.

    Args:
        losses: Full list of per-step losses.
        drift_indices: Drift detection indices.
        baseline_window: Steps before drift to show as baseline.
        analysis_window: Steps after drift to analyze.
        save_path: If provided, save figure to this path.
    """
    n_drifts = len(drift_indices)
    if n_drifts == 0:
        print("No drift events to plot.")
        return None

    n_cols = min(n_drifts, 3)
    n_rows = (n_drifts + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(6*n_cols, 4*n_rows),
                             squeeze=False)

    for i, drift_idx in enumerate(drift_indices):
        row, col = i // n_cols, i % n_cols
        ax = axes[row][col]

        start = max(0, drift_idx - baseline_window)
        end = min(len(losses), drift_idx + analysis_window)
        segment = losses[start:end]
        x_range = range(start, end)

        # Baseline level
        pre_drift = losses[start:drift_idx]
        baseline = np.mean(pre_drift) if pre_drift else 0

        ax.plot(x_range, segment, linewidth=1, color='steelblue')
        ax.axvline(x=drift_idx, color='red', linestyle='--', alpha=0.7,
                   label='Drift')
        ax.axhline(y=baseline, color='green', linestyle=':', alpha=0.7,
                   label=f'Baseline ({baseline:.3f})')
        ax.axhline(y=baseline * 1.1, color='orange', linestyle=':',
                   alpha=0.5, label='Recovery Threshold')

        ax.set_title(f'Drift Event #{i+1} (step {drift_idx})')
        ax.set_xlabel('Timestep')
        ax.set_ylabel('MSE Loss')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    # Hide unused subplots
    for i in range(n_drifts, n_rows * n_cols):
        row, col = i // n_cols, i % n_cols
        axes[row][col].set_visible(False)

    plt.suptitle('Recovery Analysis per Drift Event', fontsize=14)
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {save_path}")
    plt.close(fig)
    return fig


def plot_ablation_bar_chart(ablation_results: dict, metric: str = "MSE",
                            save_path: str = None):
    """
    Bar chart comparing a metric across ablation configurations.

    Args:
        ablation_results: Dict mapping config names to metric dicts.
            e.g., {"No Adapters": {"MSE": 0.5}, "With MAML": {"MSE": 0.3}}
        metric: Which metric to plot.
        save_path: If provided, save figure to this path.
    """
    names = list(ablation_results.keys())
    values = [ablation_results[n][metric] for n in names]

    fig, ax = plt.subplots(figsize=(10, 5))

    colors = ['#4C72B0', '#DD8452', '#55A868', '#C44E52', '#8172B3']
    bars = ax.bar(names, values, color=colors[:len(names)], edgecolor='black',
                  linewidth=0.5)

    # Value labels on bars
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                f'{val:.4f}', ha='center', va='bottom', fontsize=10)

    ax.set_ylabel(metric)
    ax.set_title(f'Ablation Study: {metric} Comparison')
    ax.grid(True, axis='y', alpha=0.3)

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {save_path}")
    plt.close(fig)
    return fig


def plot_forecast_vs_actual(predictions: np.ndarray, actuals: np.ndarray,
                            channel: int = 0, start: int = 0, length: int = 200,
                            save_path: str = None):
    """
    Plot predicted vs actual values for a specific channel and time range.

    Args:
        predictions: Predictions array [N, Pred_Len, Channels].
        actuals: Actuals array [N, Pred_Len, Channels].
        channel: Which variable channel to plot.
        start: Start index in the sequence.
        length: Number of steps to plot.
        save_path: If provided, save figure to this path.
    """
    end = min(start + length, len(predictions))

    # Take the first prediction step for each window
    pred_series = predictions[start:end, 0, channel]
    actual_series = actuals[start:end, 0, channel]

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(actual_series, linewidth=1.5, color='steelblue', label='Actual')
    ax.plot(pred_series, linewidth=1.5, color='darkorange', alpha=0.8,
            label='Predicted')

    ax.set_xlabel('Timestep')
    ax.set_ylabel('Value')
    ax.set_title(f'Forecast vs Actual (Channel {channel})')
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {save_path}")
    plt.close(fig)
    return fig
