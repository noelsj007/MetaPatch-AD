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
import torch
from torch.utils.data import DataLoader
import numpy as np

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from metapatch_ad.datasets.ett import ETTHourlyDataset
from metapatch_ad.datasets.drift_wrappers import DriftedDatasetWrapper
from metapatch_ad.drift.scenarios.sudden import SuddenDrift
from metapatch_ad.drift.scenarios.gradual import GradualDrift
from metapatch_ad.drift.detectors.adwin import ADWIN
from metapatch_ad.drift.detectors.page_hinkley import PageHinkley
from metapatch_ad.models.patchtst import PatchTSTBackbone
from metapatch_ad.training.online_loop import OnlineEvaluationLoop
from metapatch_ad.evaluation.drift_metrics import calculate_drift_stats
from metapatch_ad.evaluation.complexity import print_model_efficiency

# --- Configuration ---
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEQ_LEN = 96
PRED_LEN = 24
DRIFT_TYPE = "sudden"  # Options: 'sudden', 'gradual'
DETECTOR_TYPE = "adwin" # Options: 'adwin', 'page_hinkley'


def load_pretrained_model(path):
    """Loads the baseline weights and prepares the model for adaptation."""
    # Initialize model WITH adapters enabled
    model = PatchTSTBackbone(
        c_in=7, seq_len=SEQ_LEN, pred_len=PRED_LEN,
        use_adapters=True, adapter_bottleneck=16
    ).to(DEVICE)

    # Load backbone weights (ignoring missing adapter keys)
    # This works because we saved the state_dict of a model WITHOUT adapters
    # strict=False allows loading partial matches
    if os.path.exists(path):
        state_dict = torch.load(path, map_location=DEVICE)
        model.load_state_dict(state_dict, strict=False)
        print(f"Loaded baseline weights from {path}")
    else:
        print("Warning: Checkpoint not found. Using random initialization.")

    # FREEZE Backbone, UNFREEZE Adapters
    for name, param in model.named_parameters():
        if "adapters" in name:
            param.requires_grad = True
        else:
            param.requires_grad = False

    return model


def main():
    print(f"--- Running Online Evaluation ({DRIFT_TYPE.upper()} Drift) ---")

    # 1. Setup Data & Drift Scenario
    root_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "raw")
    base_test_set = ETTHourlyDataset(root_path=root_path, flag='test', size=[SEQ_LEN, 48, PRED_LEN])

    # Define Drift
    if DRIFT_TYPE == "sudden":
        # Inject shift starting at index 500
        scenario = SuddenDrift(start_index=500, shift_value=2.0, scale_factor=1.5)
    elif DRIFT_TYPE == "gradual":
        scenario = GradualDrift(start_index=500, duration=1000, final_shift=3.0)

    # Wrap Data
    test_set = DriftedDatasetWrapper(base_test_set, scenario)
    test_loader = DataLoader(test_set, batch_size=1, shuffle=False) # Sequential stream

    # 2. Setup Model
    checkpoint_path = os.path.join("models", "baseline_checkpoint.pth")
    model = load_pretrained_model(checkpoint_path)
    print_model_efficiency(model) # Verify we are only training adapters

    # 3. Setup Detector
    if DETECTOR_TYPE == "adwin":
        detector = ADWIN(delta=0.002)
    else:
        detector = PageHinkley(threshold=50.0)

    # 4. Run Online Loop
    loop = OnlineEvaluationLoop(
        model=model,
        dataloader=test_loader,
        detector=detector,
        adaptation_steps=5, # Fast adaptation
        lr=0.005
    )

    results = loop.run()

    # 5. Calculate & Print Metrics
    print("--- Evaluation Results ---")
    metrics = calculate_drift_stats(results['losses'], results['drift_indices'])

    print(f"Total Drifts Detected: {metrics['total_drifts_analyzed']}")
    print(f"Mean Recovery Time:    {metrics['mean_recovery_time']:.2f} steps")
    print(f"Performance Drop:      {metrics['mean_performance_drop']:.4f} MSE")

    # Optional: Save results for plotting
    np.save("results_losses.npy", np.array(results['losses']))
    np.save("results_drifts.npy", np.array(results['drift_indices']))
    print("Results saved to .npy files for analysis.")


if __name__ == "__main__":
    main()
