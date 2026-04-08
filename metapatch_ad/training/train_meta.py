"""
__author__ = "Noel Jacob"
__copyright__ = "Copyright 2024, MetaPatch-AD"
__license__ = "MIT"
__version__ = "1.0.0"
__maintainer__ = "Noel Jacob"
__email__ = "noel.jacob@mautourco.com"
"""


import random
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
import numpy as np


class DriftTaskSampler:
    """
    Generates meta-learning tasks by applying random drift patterns to training data.

    Each task represents an adaptation scenario: the model receives a small
    support set of drifted data and must generalize to a query set under the
    same drift. The diversity of drift parameters across tasks teaches the
    adapters a versatile initialization.

    Parameters:
        dataset: Training dataset (ETTHourlyDataset).
        device (torch.device): Device for tensors.
        support_size (int): Number of samples in the support set per task.
        query_size (int): Number of samples in the query set per task.
        shift_range (tuple): Range for random shift magnitude (min, max).
        scale_range (tuple): Range for random scale factor (min, max).
    """
    def __init__(self, dataset, device: torch.device,
                 support_size: int = 16, query_size: int = 16,
                 shift_range: tuple = (-3.0, 3.0),
                 scale_range: tuple = (0.5, 2.0)):
        self.dataset = dataset
        self.device = device
        self.support_size = support_size
        self.query_size = query_size
        self.shift_range = shift_range
        self.scale_range = scale_range
        self.total_size = support_size + query_size

    def _apply_random_drift(self, x: torch.Tensor, y: torch.Tensor):
        """Apply a random affine drift (shift + scale) to a batch."""
        drift_type = random.choice(['sudden', 'gradual', 'scale'])

        if drift_type == 'sudden':
            shift = random.uniform(*self.shift_range)
            x = x + shift
            y = y + shift

        elif drift_type == 'gradual':
            final_shift = random.uniform(*self.shift_range)
            # Linearly increasing shift across the sequence length
            seq_len = x.shape[1]
            ramp = torch.linspace(0, final_shift, seq_len, device=x.device)
            x = x + ramp.unsqueeze(0).unsqueeze(-1)
            # Apply full shift to target
            y = y + final_shift

        elif drift_type == 'scale':
            scale = random.uniform(*self.scale_range)
            x = x * scale
            y = y * scale

        return x, y

    def sample_task(self):
        """
        Sample a single meta-learning task.

        Returns:
            tuple: (support_x, support_y, support_x_mark,
                    query_x, query_y, query_x_mark)
        """
        n = len(self.dataset)
        indices = random.sample(range(n), min(self.total_size, n))

        # Collect samples
        batch_x, batch_y, batch_x_mark = [], [], []
        for idx in indices:
            x, y, xm, _ = self.dataset[idx]
            batch_x.append(x)
            batch_y.append(y)
            batch_x_mark.append(xm)

        batch_x = torch.stack(batch_x).to(self.device)
        batch_y = torch.stack(batch_y).to(self.device)
        batch_x_mark = torch.stack(batch_x_mark).to(self.device)

        # Apply random drift to the entire batch (same drift for support + query)
        batch_x, batch_y = self._apply_random_drift(batch_x, batch_y)

        # Split into support and query
        support_x = batch_x[:self.support_size]
        support_y = batch_y[:self.support_size]
        support_x_mark = batch_x_mark[:self.support_size]

        query_x = batch_x[self.support_size:]
        query_y = batch_y[self.support_size:]
        query_x_mark = batch_x_mark[self.support_size:]

        return (support_x, support_y, support_x_mark,
                query_x, query_y, query_x_mark)


class MetaTrainingLoop:
    """
    Meta-training loop that generates drift episodes and runs MAML.

    Orchestrates task sampling and meta-learner updates across episodes.
    Validates periodically on held-out drift tasks and saves the best
    meta-learned adapter initialization.

    Parameters:
        meta_learner: MAMLMetaLearner instance.
        task_sampler: DriftTaskSampler for training tasks.
        val_task_sampler: DriftTaskSampler for validation tasks (optional).
        num_episodes (int): Total number of meta-training episodes.
        tasks_per_episode (int): Number of tasks per outer-loop step.
        val_interval (int): Validate every N episodes.
        patience (int): Early stopping patience based on validation meta-loss.
        checkpoint_path (str): Path to save the best meta-learned checkpoint.
    """
    def __init__(self, meta_learner, task_sampler: DriftTaskSampler,
                 val_task_sampler: DriftTaskSampler = None,
                 num_episodes: int = 1000, tasks_per_episode: int = 4,
                 val_interval: int = 50, patience: int = 10,
                 checkpoint_path: str = "meta_checkpoint.pth"):
        self.meta_learner = meta_learner
        self.task_sampler = task_sampler
        self.val_task_sampler = val_task_sampler
        self.num_episodes = num_episodes
        self.tasks_per_episode = tasks_per_episode
        self.val_interval = val_interval
        self.patience = patience
        self.checkpoint_path = checkpoint_path

    def _validate(self, num_val_tasks: int = 8) -> float:
        """Evaluate meta-learner on held-out drift tasks."""
        if self.val_task_sampler is None:
            return float('inf')

        val_losses = []
        criterion = nn.MSELoss()
        model = self.meta_learner.model
        model.eval()

        for _ in range(num_val_tasks):
            (support_x, support_y, support_x_mark,
             query_x, query_y, query_x_mark) = self.val_task_sampler.sample_task()

            # For validation, do inner-loop adaptation without graph tracking
            from ..models.functional import functional_forward
            adapted_params = self.meta_learner.get_adapter_params()

            for _ in range(self.meta_learner.inner_steps):
                pred = functional_forward(model, adapted_params,
                                          support_x, support_x_mark)
                loss = criterion(
                    pred[:, -model.pred_len:, :],
                    support_y[:, -model.pred_len:, :]
                )
                grads = torch.autograd.grad(loss, adapted_params.values(),
                                            allow_unused=True)
                adapted_params = OrderedDict(
                    (name, param - self.meta_learner.inner_lr *
                     (grad if grad is not None else torch.zeros_like(param)))
                    for (name, param), grad in zip(adapted_params.items(), grads)
                )

            # Query evaluation
            query_pred = functional_forward(model, adapted_params,
                                            query_x, query_x_mark)
            val_loss = criterion(
                query_pred[:, -model.pred_len:, :],
                query_y[:, -model.pred_len:, :]
            )
            val_losses.append(val_loss.item())

        return np.mean(val_losses)

    def train(self) -> dict:
        """
        Execute the full meta-training loop.

        Returns:
            dict: Training history with episode_losses, val_losses, and best_episode.
        """
        episode_losses = []
        val_losses = []
        best_val_loss = float('inf')
        episodes_without_improvement = 0
        best_episode = 0

        print(f"Meta-training: {self.num_episodes} episodes | "
              f"{self.tasks_per_episode} tasks/episode | "
              f"inner_steps={self.meta_learner.inner_steps} | "
              f"inner_lr={self.meta_learner.inner_lr}")
        print(f"First-order MAML: {self.meta_learner.first_order}")
        print("-" * 60)

        for episode in range(1, self.num_episodes + 1):
            self.meta_learner.model.train()

            # Sample tasks for this episode
            tasks = [self.task_sampler.sample_task()
                     for _ in range(self.tasks_per_episode)]

            # Meta-update
            meta_loss = self.meta_learner.meta_train_step(tasks)
            episode_losses.append(meta_loss)

            # Logging
            if episode % 10 == 0 or episode == 1:
                print(f"Episode {episode:4d}/{self.num_episodes} | "
                      f"Meta-Loss: {meta_loss:.6f}")

            # Validation
            if episode % self.val_interval == 0 and self.val_task_sampler is not None:
                val_loss = self._validate()
                val_losses.append(val_loss)
                print(f"  [Val] Meta-Loss: {val_loss:.6f}")

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_episode = episode
                    episodes_without_improvement = 0
                    torch.save(self.meta_learner.model.state_dict(),
                               self.checkpoint_path)
                    print(f"  -> New best meta-checkpoint saved")
                else:
                    episodes_without_improvement += 1
                    if episodes_without_improvement >= self.patience:
                        print(f"\nMeta early stopping at episode {episode}")
                        break

            # Save periodically even without validation
            elif self.val_task_sampler is None and episode % self.val_interval == 0:
                torch.save(self.meta_learner.model.state_dict(),
                           self.checkpoint_path)

        # Final save if no validation was used
        if self.val_task_sampler is None:
            torch.save(self.meta_learner.model.state_dict(), self.checkpoint_path)

        print("-" * 60)
        print(f"Best episode: {best_episode} | Best val meta-loss: {best_val_loss:.6f}")
        print(f"Meta-checkpoint saved to: {self.checkpoint_path}")

        return {
            "episode_losses": episode_losses,
            "val_losses": val_losses,
            "best_episode": best_episode,
            "best_val_loss": best_val_loss,
        }


# Needed for the validation method
from collections import OrderedDict
from ..models.functional import functional_forward
