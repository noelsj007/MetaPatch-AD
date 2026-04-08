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
from .functional import functional_forward


class MAMLMetaLearner:
    """
    Model-Agnostic Meta-Learning (MAML) for adapter initialization.

    Learns an adapter parameter initialization that can rapidly adapt to
    new drift patterns with only a few gradient steps. Implements the
    meta-learning framework from Research Proposal Section 6.2d.

    The inner loop adapts adapter parameters on a support set (drifted data).
    The outer loop updates the initialization by backpropagating through
    the inner loop using the query set loss.

    Parameters:
        model (nn.Module): PatchTST backbone with adapters (backbone frozen).
        inner_lr (float): Learning rate for inner-loop adaptation.
        inner_steps (int): Number of gradient steps in the inner loop.
        outer_lr (float): Learning rate for outer-loop meta-update.
        first_order (bool): If True, use first-order MAML (FOMAML) which
            ignores second-order gradients for faster training.
    """
    def __init__(self, model: nn.Module, inner_lr: float = 0.01,
                 inner_steps: int = 5, outer_lr: float = 0.001,
                 first_order: bool = False):
        self.model = model
        self.inner_lr = inner_lr
        self.inner_steps = inner_steps
        self.first_order = first_order

        self.criterion = nn.MSELoss()

        # Only meta-optimize adapter parameters
        adapter_params = [p for n, p in model.named_parameters() if 'adapters' in n]
        self.outer_optimizer = torch.optim.Adam(adapter_params, lr=outer_lr)

    def get_adapter_params(self) -> OrderedDict:
        """Extract current adapter parameters as an OrderedDict."""
        return OrderedDict(
            (name, param) for name, param in self.model.named_parameters()
            if 'adapters' in name
        )

    def inner_loop(self, support_x: torch.Tensor, support_y: torch.Tensor,
                   support_x_mark: torch.Tensor) -> OrderedDict:
        """
        MAML inner loop: adapt adapter parameters on the support set.

        Performs K gradient descent steps on the support set loss,
        creating a computation graph for outer-loop differentiation
        (unless first_order=True).

        Args:
            support_x: Input sequences [Batch, Seq_Len, Channels].
            support_y: Target sequences [Batch, Label_Len+Pred_Len, Channels].
            support_x_mark: Temporal marks [Batch, Seq_Len, 4].

        Returns:
            OrderedDict: Adapted adapter parameters after K steps.
        """
        adapted_params = self.get_adapter_params()
        create_graph = not self.first_order

        for _ in range(self.inner_steps):
            pred = functional_forward(self.model, adapted_params,
                                      support_x, support_x_mark)

            loss = self.criterion(
                pred[:, -self.model.pred_len:, :],
                support_y[:, -self.model.pred_len:, :]
            )

            grads = torch.autograd.grad(
                loss, adapted_params.values(),
                create_graph=create_graph,
                allow_unused=True
            )

            # Manual SGD update — creates new tensors in the computation graph
            adapted_params = OrderedDict(
                (name, param - self.inner_lr * (grad if grad is not None else torch.zeros_like(param)))
                for (name, param), grad in zip(adapted_params.items(), grads)
            )

        return adapted_params

    def meta_train_step(self, tasks: list) -> float:
        """
        One outer-loop meta-update over a batch of tasks.

        Each task is a tuple:
            (support_x, support_y, support_x_mark,
             query_x, query_y, query_x_mark)

        Args:
            tasks: List of task tuples.

        Returns:
            float: Average meta-loss across tasks.
        """
        self.outer_optimizer.zero_grad()
        meta_loss = torch.tensor(0.0, device=next(self.model.parameters()).device)

        for (support_x, support_y, support_x_mark,
             query_x, query_y, query_x_mark) in tasks:

            # Inner loop: adapt on support set
            adapted_params = self.inner_loop(support_x, support_y, support_x_mark)

            # Evaluate adapted model on query set
            query_pred = functional_forward(self.model, adapted_params,
                                            query_x, query_x_mark)

            query_loss = self.criterion(
                query_pred[:, -self.model.pred_len:, :],
                query_y[:, -self.model.pred_len:, :]
            )

            meta_loss = meta_loss + query_loss

        meta_loss = meta_loss / len(tasks)

        # Outer-loop update: backprop through inner loop to update initialization
        meta_loss.backward()

        torch.nn.utils.clip_grad_norm_(
            [p for n, p in self.model.named_parameters() if 'adapters' in n],
            max_norm=1.0
        )

        self.outer_optimizer.step()

        return meta_loss.item()
