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
import torch.optim as optim


class DriftAwareModel(nn.Module):
    """
    A unified wrapper that combines Forecasting, Drift Detection, and Online Adaptation.

    Instead of manually managing the loop, this class acts as a 'Smart Model' that:
    1. Makes a prediction.
    2. Accepts the true label (feedback).
    3. Internally checks for drift.
    4. Automatically updates its adapters if drift is found.

    Ref: Research Proposal Section 6.3 (Unified Framework).

    Parameters:
        backbone (nn.Module): The Pre-trained PatchTST model (frozen).
        detector (object): The Drift Detector (ADWIN/Page-Hinkley).
        learning_rate (float): LR for online adaptation.
        adaptation_steps (int): How many gradient steps to take when drift is found.
    """
    def __init__(self, backbone: nn.Module, detector, learning_rate: float = 0.005, adaptation_steps: int = 5):
        super().__init__()
        self.backbone = backbone
        self.detector = detector
        self.adaptation_steps = adaptation_steps
        self.criterion = nn.MSELoss()

        # We only optimize the adapters, never the backbone
        self.adapter_params = [p for p in self.backbone.parameters() if p.requires_grad]
        self.optimizer = optim.Adam(self.adapter_params, lr=learning_rate)

        # Replay buffer for stable updates
        self.buffer = []
        self.buffer_size = 32
        self.drift_history = [] # To track when adaptation happened

    def forward(self, x, x_mark):
        """Standard forward pass for prediction."""
        self.backbone.eval()
        return self.backbone(x, x_mark)

    def observe_and_update(self, x, y, x_mark):
        """
        The core 'Drift Aware' step.
        Takes input (x) and true label (y), calculates error, and adapts if needed.

        Returns:
            dict: Status report {'loss': float, 'drift_detected': bool}
        """
        device = next(self.backbone.parameters()).device

        # 1. Predict (Inference)
        with torch.no_grad():
            pred = self.backbone(x, x_mark)

        # 2. Calculate Error (Feedback)
        # Assuming multivariate prediction, we take mean across channels
        f_dim = -1 if self.backbone.c_in == 1 else 0
        true_val = y[:, -self.backbone.pred_len:, f_dim:]
        pred_val = pred[:, -self.backbone.pred_len:, f_dim:]
        loss = self.criterion(pred_val, true_val)
        loss_val = loss.item()

        # 3. Store in Buffer
        self.buffer.append((x, y, x_mark))
        if len(self.buffer) > self.buffer_size:
            self.buffer.pop(0)

        # 4. Check for Drift
        drift_detected = self.detector.update(loss_val)

        if drift_detected:
            self._adapt()
            self.detector.reset() # Reset detector after handling the drift

        return {"loss": loss_val, "drift_detected": drift_detected}

    def _adapt(self):
        """Internal method to fine-tune adapters using the replay buffer."""
        self.backbone.train() # Switch adapters to training mode

        # Run local gradient descent
        for _ in range(self.adaptation_steps):
            for bx, by, bx_mark in self.buffer:
                self.optimizer.zero_grad()
                out = self.backbone(bx, bx_mark)

                f_dim = -1 if self.backbone.c_in == 1 else 0
                l = self.criterion(out[:, -self.backbone.pred_len:, f_dim:],
                                 by[:, -self.backbone.pred_len:, f_dim:])
                l.backward()
                self.optimizer.step()

        self.backbone.eval() # Switch back to eval mode
