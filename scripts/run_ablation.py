"""
__author__ = "Noel Jacob"
__copyright__ = "Copyright 2024, MetaPatch-AD"
__license__ = "MIT"
__version__ = "1.0.0"
__maintainer__ = "Noel Jacob"
__email__ = "noel.jacob@mautourco.com"
"""


import sys
import os

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np
from torch.utils.data import DataLoader

from metapatch_ad.datasets.ett import ETTHourlyDataset
from metapatch_ad.datasets.drift_wrappers import DriftedDatasetWrapper
from metapatch_ad.drift.scenarios.sudden import SuddenDrift
from metapatch_ad.drift.scenarios.gradual import GradualDrift
from metapatch_ad.drift.detectors.adwin import ADWIN
from metapatch_ad.drift.detectors.page_hinkley import PageHinkley
from metapatch_ad.models.patchtst import PatchTSTBackbone
from metapatch_ad.training.online_loop import OnlineEvaluationLoop
from metapatch_ad.evaluation.metrics import compute_all_metrics, print_metrics_table
from metapatch_ad.evaluation.drift_metrics import calculate_drift_stats
from metapatch_ad.evaluation.complexity import print_model_efficiency
from metapatch_ad.evaluation.plots import (
    plot_loss_with_drift, plot_comparison,
    plot_recovery_analysis, plot_ablation_bar_chart
)
from metapatch_ad.evaluation.stats import print_significance_report
from metapatch_ad.utils.seed import set_seed

# --- Configuration ---
SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
FIGURES_DIR = os.path.join(RESULTS_DIR, "figures")

SEQ_LEN = 96
LABEL_LEN = 48
PRED_LEN = 24
NUM_CHANNELS = 7


def build_model(use_adapters: bool, checkpoint_path: str) -> PatchTSTBackbone:
    """Build PatchTST model and load checkpoint."""
    model = PatchTSTBackbone(
        c_in=NUM_CHANNELS, seq_len=SEQ_LEN, pred_len=PRED_LEN,
        patch_len=16, stride=8, d_model=128, n_heads=8, n_layers=3,
        d_ff=256, dropout=0.1,
        use_adapters=use_adapters, adapter_bottleneck=16
    ).to(DEVICE)

    if os.path.exists(checkpoint_path):
        state_dict = torch.load(checkpoint_path, map_location=DEVICE, weights_only=True)
        model.load_state_dict(state_dict, strict=False)

    # Freeze backbone, unfreeze adapters
    for name, param in model.named_parameters():
        if 'adapters' in name:
            param.requires_grad = True
        else:
            param.requires_grad = False

    return model


def build_drifted_loader(drift_type: str):
    """Create test DataLoader with specified drift type."""
    root_path = os.path.join(PROJECT_ROOT, "data", "raw")
    base_test_set = ETTHourlyDataset(
        root_path=root_path, flag='test',
        size=[SEQ_LEN, LABEL_LEN, PRED_LEN], features='M'
    )

    if drift_type == "sudden":
        scenario = SuddenDrift(start_index=500, shift_value=2.0, scale_factor=1.5)
    elif drift_type == "gradual":
        scenario = GradualDrift(start_index=500, duration=1000, final_shift=3.0)
    else:
        raise ValueError(f"Unknown drift type: {drift_type}")

    test_set = DriftedDatasetWrapper(base_test_set, scenario)
    return DataLoader(test_set, batch_size=1, shuffle=False)


def run_single_config(config_name: str, model: PatchTSTBackbone,
                      test_loader: DataLoader, detector) -> dict:
    """Run one online evaluation configuration and return results."""
    print(f"\n--- Running: {config_name} ---")

    loop = OnlineEvaluationLoop(
        model=model, dataloader=test_loader, detector=detector,
        adaptation_steps=5, lr=0.005
    )
    results = loop.run()

    # Compute metrics
    drift_stats = calculate_drift_stats(results['losses'], results['drift_indices'])

    return {
        "losses": results['losses'],
        "predictions": results['predictions'],
        "actuals": results['actuals'],
        "drift_indices": results['drift_indices'],
        "drift_stats": drift_stats,
        "mean_loss": np.mean(results['losses']),
    }


# ============================================================
# Ablation Studies
# ============================================================

def ablation_adapter_init(drift_type: str = "sudden"):
    """
    Ablation 1: Compare adapter initialization strategies.
    - No adapters (backbone only)
    - Random adapter init (baseline checkpoint)
    - MAML adapter init (meta checkpoint)
    """
    print("\n" + "=" * 60)
    print(f"ABLATION 1: Adapter Initialization ({drift_type} drift)")
    print("=" * 60)

    baseline_path = os.path.join(PROJECT_ROOT, "models", "baseline_checkpoint.pth")
    meta_path = os.path.join(PROJECT_ROOT, "models", "meta_checkpoint.pth")

    configs = {}

    # Config A: No adapters
    model_a = build_model(use_adapters=False, checkpoint_path=baseline_path)
    # No adapters means no online adaptation — just frozen backbone
    # We still run the loop but nothing adapts
    loader = build_drifted_loader(drift_type)
    detector = ADWIN(delta=0.002)
    configs["No Adapters"] = run_single_config("No Adapters", model_a, loader, detector)

    # Config B: Random adapter init (from baseline)
    model_b = build_model(use_adapters=True, checkpoint_path=baseline_path)
    loader = build_drifted_loader(drift_type)
    detector = ADWIN(delta=0.002)
    configs["Random Init"] = run_single_config("Random Init", model_b, loader, detector)

    # Config C: MAML adapter init
    if os.path.exists(meta_path):
        model_c = build_model(use_adapters=True, checkpoint_path=meta_path)
        loader = build_drifted_loader(drift_type)
        detector = ADWIN(delta=0.002)
        configs["MAML Init"] = run_single_config("MAML Init", model_c, loader, detector)
    else:
        print("Skipping MAML Init (meta_checkpoint.pth not found)")

    return configs


def ablation_detector(drift_type: str = "sudden"):
    """
    Ablation 2: Compare drift detectors.
    - ADWIN
    - Page-Hinkley
    """
    print("\n" + "=" * 60)
    print(f"ABLATION 2: Drift Detector Comparison ({drift_type} drift)")
    print("=" * 60)

    meta_path = os.path.join(PROJECT_ROOT, "models", "meta_checkpoint.pth")
    baseline_path = os.path.join(PROJECT_ROOT, "models", "baseline_checkpoint.pth")
    ckpt = meta_path if os.path.exists(meta_path) else baseline_path

    configs = {}

    # ADWIN
    model = build_model(use_adapters=True, checkpoint_path=ckpt)
    loader = build_drifted_loader(drift_type)
    configs["ADWIN"] = run_single_config("ADWIN", model, loader, ADWIN(delta=0.002))

    # Page-Hinkley
    model = build_model(use_adapters=True, checkpoint_path=ckpt)
    loader = build_drifted_loader(drift_type)
    configs["Page-Hinkley"] = run_single_config("Page-Hinkley", model, loader,
                                                 PageHinkley(threshold=50.0))

    return configs


def ablation_drift_type():
    """
    Ablation 3: Compare performance across drift types.
    - Sudden drift
    - Gradual drift
    """
    print("\n" + "=" * 60)
    print("ABLATION 3: Drift Type Comparison")
    print("=" * 60)

    meta_path = os.path.join(PROJECT_ROOT, "models", "meta_checkpoint.pth")
    baseline_path = os.path.join(PROJECT_ROOT, "models", "baseline_checkpoint.pth")
    ckpt = meta_path if os.path.exists(meta_path) else baseline_path

    configs = {}

    for drift_type in ["sudden", "gradual"]:
        model = build_model(use_adapters=True, checkpoint_path=ckpt)
        loader = build_drifted_loader(drift_type)
        detector = ADWIN(delta=0.002)
        label = f"{drift_type.capitalize()} Drift"
        configs[label] = run_single_config(label, model, loader, detector)

    return configs


# ============================================================
# Report Generation
# ============================================================

def print_summary_table(all_configs: dict):
    """Print a summary table of all configurations."""
    print("\n" + "=" * 75)
    print("                    ABLATION RESULTS SUMMARY")
    print("=" * 75)
    print(f"{'Config':<25} {'Mean MSE':>10} {'Drifts':>8} "
          f"{'Recovery':>10} {'Perf Drop':>10}")
    print("-" * 75)

    for name, res in all_configs.items():
        stats = res['drift_stats']
        print(f"{name:<25} {res['mean_loss']:>10.4f} "
              f"{stats['total_drifts_analyzed']:>8d} "
              f"{stats['mean_recovery_time']:>10.1f} "
              f"{stats['mean_performance_drop']:>10.4f}")

    print("=" * 75)


def generate_all_plots(all_configs: dict, study_name: str):
    """Generate and save all plots for a study."""
    study_dir = os.path.join(FIGURES_DIR, study_name)

    # Individual loss curves with drift markers
    for name, res in all_configs.items():
        safe_name = name.lower().replace(" ", "_").replace("(", "").replace(")", "")
        plot_loss_with_drift(
            res['losses'], res['drift_indices'],
            title=f"Online Loss: {name}",
            save_path=os.path.join(study_dir, f"loss_{safe_name}.png")
        )
        plot_recovery_analysis(
            res['losses'], res['drift_indices'],
            save_path=os.path.join(study_dir, f"recovery_{safe_name}.png")
        )

    # Comparison plot
    loss_dict = {name: res['losses'] for name, res in all_configs.items()}
    plot_comparison(
        loss_dict, title=f"Method Comparison: {study_name}",
        save_path=os.path.join(study_dir, "comparison.png")
    )

    # Bar chart
    bar_data = {name: {"MSE": res['mean_loss']} for name, res in all_configs.items()}
    plot_ablation_bar_chart(
        bar_data, metric="MSE",
        save_path=os.path.join(study_dir, "bar_mse.png")
    )


def main():
    set_seed(SEED)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(FIGURES_DIR, exist_ok=True)

    print("=" * 60)
    print("MetaPatch-AD: Ablation Studies & Analysis")
    print("=" * 60)
    print(f"Device: {DEVICE}")
    print(f"Results dir: {RESULTS_DIR}")

    all_results = {}

    # --- Ablation 1: Adapter Initialization ---
    init_results = ablation_adapter_init("sudden")
    all_results.update({f"[Init] {k}": v for k, v in init_results.items()})
    print_summary_table(init_results)
    generate_all_plots(init_results, "adapter_init")

    # Statistical significance (if we have both baseline and MAML)
    if "Random Init" in init_results and "MAML Init" in init_results:
        print_significance_report(
            "Random Init", "MAML Init",
            np.array(init_results["Random Init"]["losses"]),
            np.array(init_results["MAML Init"]["losses"])
        )

    # --- Ablation 2: Detector Comparison ---
    det_results = ablation_detector("sudden")
    all_results.update({f"[Det] {k}": v for k, v in det_results.items()})
    print_summary_table(det_results)
    generate_all_plots(det_results, "detector")

    # --- Ablation 3: Drift Type ---
    drift_results = ablation_drift_type()
    all_results.update({f"[Drift] {k}": v for k, v in drift_results.items()})
    print_summary_table(drift_results)
    generate_all_plots(drift_results, "drift_type")

    # --- Final Summary ---
    print("\n\n")
    print_summary_table(all_results)

    # Save raw results
    for name, res in all_results.items():
        safe_name = name.lower().replace(" ", "_").replace("[", "").replace("]", "")
        np.save(os.path.join(RESULTS_DIR, f"losses_{safe_name}.npy"),
                np.array(res['losses']))

    print(f"\nAll figures saved to: {FIGURES_DIR}")
    print(f"All results saved to: {RESULTS_DIR}")
    print("Done.")


if __name__ == "__main__":
    main()
