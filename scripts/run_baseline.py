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
from torch.utils.data import DataLoader

from metapatch_ad.datasets.ett import ETTHourlyDataset
from metapatch_ad.models.patchtst import PatchTSTBackbone
from metapatch_ad.training.train_baseline import BaselineTrainer
from metapatch_ad.evaluation.complexity import print_model_efficiency
from metapatch_ad.utils.seed import set_seed

# --- Configuration ---
SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Data
SEQ_LEN = 96
LABEL_LEN = 48
PRED_LEN = 24
BATCH_SIZE = 32
FEATURES = 'M'       # Multivariate
NUM_CHANNELS = 7     # ETTh1 has 7 variables

# Model (matches configs/model/patchtst.yaml)
PATCH_LEN = 16
STRIDE = 8
D_MODEL = 128
N_HEADS = 8
N_LAYERS = 3
D_FF = 256
DROPOUT = 0.1

# Training
LEARNING_RATE = 1e-3
NUM_EPOCHS = 50
PATIENCE = 5


def main():
    set_seed(SEED)

    print("=" * 60)
    print("MetaPatch-AD: Baseline Training (PatchTST without Adapters)")
    print("=" * 60)
    print(f"Device: {DEVICE}")

    # --- Data ---
    root_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                             "data", "raw")

    print("\nLoading ETTh1 dataset...")
    train_set = ETTHourlyDataset(
        root_path=root_path, data_filename='ETTh1.csv', flag='train',
        size=[SEQ_LEN, LABEL_LEN, PRED_LEN], features=FEATURES
    )
    val_set = ETTHourlyDataset(
        root_path=root_path, data_filename='ETTh1.csv', flag='val',
        size=[SEQ_LEN, LABEL_LEN, PRED_LEN], features=FEATURES
    )

    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=0, drop_last=True)
    val_loader = DataLoader(val_set, batch_size=BATCH_SIZE, shuffle=False,
                            num_workers=0, drop_last=False)

    print(f"Train samples: {len(train_set)} | Val samples: {len(val_set)}")
    print(f"Train batches: {len(train_loader)} | Val batches: {len(val_loader)}")

    # --- Model ---
    print("\nInitializing PatchTST backbone (no adapters)...")
    model = PatchTSTBackbone(
        c_in=NUM_CHANNELS, seq_len=SEQ_LEN, pred_len=PRED_LEN,
        patch_len=PATCH_LEN, stride=STRIDE,
        d_model=D_MODEL, n_heads=N_HEADS, n_layers=N_LAYERS,
        d_ff=D_FF, dropout=DROPOUT,
        use_adapters=False
    )

    print_model_efficiency(model)

    # --- Training ---
    checkpoint_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                  "models")
    os.makedirs(checkpoint_dir, exist_ok=True)
    checkpoint_path = os.path.join(checkpoint_dir, "baseline_checkpoint.pth")

    trainer = BaselineTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=DEVICE,
        lr=LEARNING_RATE,
        num_epochs=NUM_EPOCHS,
        patience=PATIENCE,
        checkpoint_path=checkpoint_path,
    )

    print("\n" + "=" * 60)
    print("Starting Training")
    print("=" * 60)
    history = trainer.train()

    print("\n" + "=" * 60)
    print("Training Complete")
    print(f"Best val loss: {history['best_val_loss']:.6f} at epoch {history['best_epoch']}")
    print(f"Checkpoint: {checkpoint_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
