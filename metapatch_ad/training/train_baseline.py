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
from torch.utils.data import DataLoader
import numpy as np
from tqdm import tqdm


class BaselineTrainer:
    """
    Standard supervised training loop for the PatchTST backbone on stationary data.

    Trains the full model (without adapters) using MSE loss on the ETT dataset.
    Implements early stopping based on validation loss and saves the best checkpoint.

    Parameters:
        model (nn.Module): PatchTST backbone (use_adapters=False).
        train_loader (DataLoader): Training data loader.
        val_loader (DataLoader): Validation data loader.
        device (torch.device): Device to train on.
        lr (float): Learning rate.
        num_epochs (int): Maximum number of training epochs.
        patience (int): Early stopping patience (epochs without improvement).
        checkpoint_path (str): Path to save the best model weights.
    """
    def __init__(self, model: nn.Module, train_loader: DataLoader,
                 val_loader: DataLoader, device: torch.device,
                 lr: float = 1e-3, num_epochs: int = 50,
                 patience: int = 5, checkpoint_path: str = "baseline_checkpoint.pth"):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.num_epochs = num_epochs
        self.patience = patience
        self.checkpoint_path = checkpoint_path

        self.criterion = nn.MSELoss()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', factor=0.5, patience=2
        )

    def _train_one_epoch(self) -> float:
        """Run one training epoch and return average loss."""
        self.model.train()
        total_loss = 0.0
        num_batches = 0

        for batch_x, batch_y, batch_x_mark, _ in self.train_loader:
            batch_x = batch_x.to(self.device)
            batch_y = batch_y.to(self.device)
            batch_x_mark = batch_x_mark.to(self.device)

            self.optimizer.zero_grad()
            pred = self.model(batch_x, batch_x_mark)

            # Compare prediction with last pred_len steps of target
            true_val = batch_y[:, -self.model.pred_len:, :]
            pred_val = pred[:, -self.model.pred_len:, :]

            loss = self.criterion(pred_val, true_val)
            loss.backward()

            # Gradient clipping for stability
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)

            self.optimizer.step()

            total_loss += loss.item()
            num_batches += 1

        return total_loss / num_batches

    @torch.no_grad()
    def _validate(self) -> float:
        """Run validation and return average loss."""
        self.model.eval()
        total_loss = 0.0
        num_batches = 0

        for batch_x, batch_y, batch_x_mark, _ in self.val_loader:
            batch_x = batch_x.to(self.device)
            batch_y = batch_y.to(self.device)
            batch_x_mark = batch_x_mark.to(self.device)

            pred = self.model(batch_x, batch_x_mark)

            true_val = batch_y[:, -self.model.pred_len:, :]
            pred_val = pred[:, -self.model.pred_len:, :]

            loss = self.criterion(pred_val, true_val)
            total_loss += loss.item()
            num_batches += 1

        return total_loss / num_batches

    def train(self) -> dict:
        """
        Execute the full training loop with early stopping.

        Returns:
            dict: Training history with train_losses, val_losses, and best_epoch.
        """
        best_val_loss = float('inf')
        epochs_without_improvement = 0
        train_losses = []
        val_losses = []
        best_epoch = 0

        print(f"Training on {self.device} | {self.num_epochs} epochs | patience={self.patience}")
        print(f"Train batches: {len(self.train_loader)} | Val batches: {len(self.val_loader)}")
        print("-" * 60)

        for epoch in range(1, self.num_epochs + 1):
            train_loss = self._train_one_epoch()
            val_loss = self._validate()

            train_losses.append(train_loss)
            val_losses.append(val_loss)

            self.scheduler.step(val_loss)

            current_lr = self.optimizer.param_groups[0]['lr']
            print(f"Epoch {epoch:3d}/{self.num_epochs} | "
                  f"Train Loss: {train_loss:.6f} | "
                  f"Val Loss: {val_loss:.6f} | "
                  f"LR: {current_lr:.2e}")

            # Early stopping check
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                epochs_without_improvement = 0
                best_epoch = epoch
                torch.save(self.model.state_dict(), self.checkpoint_path)
                print(f"  -> New best model saved (val_loss={val_loss:.6f})")
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement >= self.patience:
                    print(f"\nEarly stopping at epoch {epoch} "
                          f"(no improvement for {self.patience} epochs)")
                    break

        print("-" * 60)
        print(f"Best epoch: {best_epoch} | Best val loss: {best_val_loss:.6f}")
        print(f"Checkpoint saved to: {self.checkpoint_path}")

        return {
            "train_losses": train_losses,
            "val_losses": val_losses,
            "best_epoch": best_epoch,
            "best_val_loss": best_val_loss,
        }
