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

from metapatch_ad.datasets.ett import ETTHourlyDataset
from metapatch_ad.models.patchtst import PatchTSTBackbone
from metapatch_ad.models.meta_learner import MAMLMetaLearner
from metapatch_ad.training.train_meta import DriftTaskSampler, MetaTrainingLoop
from metapatch_ad.evaluation.complexity import print_model_efficiency
from metapatch_ad.utils.seed import set_seed

# --- Configuration ---
SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Data
SEQ_LEN = 96
LABEL_LEN = 48
PRED_LEN = 24
FEATURES = 'M'
NUM_CHANNELS = 7

# Model (matches configs/model/patchtst.yaml)
PATCH_LEN = 16
STRIDE = 8
D_MODEL = 128
N_HEADS = 8
N_LAYERS = 3
D_FF = 256
DROPOUT = 0.1
ADAPTER_BOTTLENECK = 16

# Meta-learning (matches configs/model/meta_learn.yaml)
INNER_LR = 0.01
OUTER_LR = 0.001
INNER_STEPS = 5
TASKS_PER_EPISODE = 4
NUM_EPISODES = 500
SUPPORT_SIZE = 16
QUERY_SIZE = 16
FIRST_ORDER = True   # FOMAML: faster, nearly as effective

# Early stopping
VAL_INTERVAL = 50
PATIENCE = 10


def load_baseline_with_adapters(baseline_path: str) -> PatchTSTBackbone:
    """
    Load baseline checkpoint and initialize model with adapters.

    The baseline was trained WITHOUT adapters. We create a new model WITH
    adapters and load the baseline weights (strict=False ignores missing
    adapter keys). Then freeze backbone, unfreeze adapters.
    """
    model = PatchTSTBackbone(
        c_in=NUM_CHANNELS, seq_len=SEQ_LEN, pred_len=PRED_LEN,
        patch_len=PATCH_LEN, stride=STRIDE,
        d_model=D_MODEL, n_heads=N_HEADS, n_layers=N_LAYERS,
        d_ff=D_FF, dropout=DROPOUT,
        use_adapters=True, adapter_bottleneck=ADAPTER_BOTTLENECK
    ).to(DEVICE)

    if os.path.exists(baseline_path):
        state_dict = torch.load(baseline_path, map_location=DEVICE, weights_only=True)
        model.load_state_dict(state_dict, strict=False)
        print(f"Loaded baseline weights from {baseline_path}")
    else:
        print(f"WARNING: Baseline checkpoint not found at {baseline_path}")
        print("         Meta-learning will start from random initialization.")

    # Freeze backbone, unfreeze adapters
    for name, param in model.named_parameters():
        if 'adapters' in name:
            param.requires_grad = True
        else:
            param.requires_grad = False

    return model


def main():
    set_seed(SEED)

    print("=" * 60)
    print("MetaPatch-AD: Meta-Learning Training (MAML)")
    print("=" * 60)
    print(f"Device: {DEVICE}")

    # --- Load baseline model with adapters ---
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    baseline_path = os.path.join(project_root, "models", "baseline_checkpoint.pth")
    model = load_baseline_with_adapters(baseline_path)
    print_model_efficiency(model)

    # --- Load datasets ---
    root_path = os.path.join(project_root, "data", "raw")

    print("\nLoading ETTh1 dataset...")
    train_set = ETTHourlyDataset(
        root_path=root_path, data_filename='ETTh1.csv', flag='train',
        size=[SEQ_LEN, LABEL_LEN, PRED_LEN], features=FEATURES
    )
    val_set = ETTHourlyDataset(
        root_path=root_path, data_filename='ETTh1.csv', flag='val',
        size=[SEQ_LEN, LABEL_LEN, PRED_LEN], features=FEATURES
    )
    print(f"Train samples: {len(train_set)} | Val samples: {len(val_set)}")

    # --- Create task samplers ---
    train_sampler = DriftTaskSampler(
        dataset=train_set, device=DEVICE,
        support_size=SUPPORT_SIZE, query_size=QUERY_SIZE,
        shift_range=(-3.0, 3.0), scale_range=(0.5, 2.0)
    )
    val_sampler = DriftTaskSampler(
        dataset=val_set, device=DEVICE,
        support_size=SUPPORT_SIZE, query_size=QUERY_SIZE,
        shift_range=(-3.0, 3.0), scale_range=(0.5, 2.0)
    )

    # --- Create meta-learner ---
    meta_learner = MAMLMetaLearner(
        model=model,
        inner_lr=INNER_LR,
        inner_steps=INNER_STEPS,
        outer_lr=OUTER_LR,
        first_order=FIRST_ORDER
    )

    # --- Meta-training loop ---
    checkpoint_path = os.path.join(project_root, "models", "meta_checkpoint.pth")

    loop = MetaTrainingLoop(
        meta_learner=meta_learner,
        task_sampler=train_sampler,
        val_task_sampler=val_sampler,
        num_episodes=NUM_EPISODES,
        tasks_per_episode=TASKS_PER_EPISODE,
        val_interval=VAL_INTERVAL,
        patience=PATIENCE,
        checkpoint_path=checkpoint_path
    )

    print("\n" + "=" * 60)
    print("Starting Meta-Training")
    print("=" * 60)
    history = loop.train()

    print("\n" + "=" * 60)
    print("Meta-Training Complete")
    print(f"Best val meta-loss: {history['best_val_loss']:.6f} "
          f"at episode {history['best_episode']}")
    print(f"Meta-checkpoint: {checkpoint_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
