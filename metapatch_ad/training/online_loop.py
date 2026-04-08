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


class OnlineEvaluationLoop:
    """
    Simulates a real-time online forecasting environment.

    This class orchestrates the interaction between the Model, the Data Stream,
    and the Drift Detectors. It implements the 'Test-Then-Train' protocol:
    1. Predict the next step.
    2. Reveal true label and calculate error.
    3. Feed error to Drift Detectors (ADWIN/Page-Hinkley).
    4. If Drift Detected -> Trigger Adaptation (Fine-tune Adapters).

    Parameters:
        model (nn.Module): The PatchTST backbone with adapters.
        dataloader (DataLoader): Stream of test data (drifted).
        detector (object): Instance of ADWIN or PageHinkley.
        adaptation_steps (int): Gradient steps to take upon drift detection.
        lr (float): Learning rate for online adaptation.
        buffer_size (int): Number of recent samples to keep for adaptation replay.
    """
    def __init__(self, model: nn.Module, dataloader: DataLoader, detector,
                 adaptation_steps: int = 5, lr: float = 0.001, buffer_size: int = 32):
        self.model = model
        self.dataloader = dataloader
        self.detector = detector
        self.adaptation_steps = adaptation_steps
        self.lr = lr

        # Buffer to store recent data for few-shot adaptation
        self.data_buffer = []
        self.buffer_size = buffer_size

        self.criterion = nn.MSELoss()

        # Metrics storage
        self.predictions = []
        self.actuals = []
        self.drift_points = []  # Indices where drift was detected
        self.running_loss = []

    def run(self):
        """
        Executes the online evaluation loop.

        Returns:
            dict: Results containing predictions, actuals, and drift indices.
        """
        self.model.eval() # Start in eval mode
        device = next(self.model.parameters()).device

        # We define a specific optimizer for the adapters only
        # This ensures the backbone remains frozen during online updates
        has_adapters = self.model.adapters is not None
        if has_adapters:
            adapter_params = [p for p in self.model.adapters.parameters() if p.requires_grad]
            optimizer = torch.optim.Adam(adapter_params, lr=self.lr)

        print("Starting Online Evaluation Loop...")

        for i, (batch_x, batch_y, batch_x_mark, _) in enumerate(tqdm(self.dataloader)):

            # Move data to device
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            batch_x_mark = batch_x_mark.to(device)

            # 1. Inference (Test)
            with torch.no_grad():
                pred = self.model(batch_x, batch_x_mark)

            # 2. Evaluation
            # Compare prediction vs actual (using last steps prediction)
            f_dim = -1 if self.model.c_in == 1 else 0
            true_val = batch_y[:, -self.model.pred_len:, f_dim:]
            pred_val = pred[:, -self.model.pred_len:, f_dim:]

            loss = self.criterion(pred_val, true_val)
            loss_val = loss.item()

            self.running_loss.append(loss_val)
            self.predictions.append(pred_val.cpu().numpy())
            self.actuals.append(true_val.cpu().numpy())

            # 3. Update Buffer
            # Store current sample for potential training
            self.data_buffer.append((batch_x, batch_y, batch_x_mark))
            if len(self.data_buffer) > self.buffer_size:
                self.data_buffer.pop(0)

            # 4. Drift Detection
            # Pass the error to the detector
            drift_detected = self.detector.update(loss_val)

            if drift_detected:
                self.drift_points.append(i)

                # 5. Adaptation Phase (Train) — only if adapters exist
                if has_adapters:
                    self.model.train()

                    for _ in range(self.adaptation_steps):
                        for bx, by, bx_mark in self.data_buffer:
                            optimizer.zero_grad()
                            out = self.model(bx, bx_mark)
                            l = self.criterion(out[:, -self.model.pred_len:, f_dim:],
                                             by[:, -self.model.pred_len:, f_dim:])
                            l.backward()
                            optimizer.step()

                    self.model.eval()

                self.detector.reset()

        return {
            "predictions": np.array(self.predictions),
            "actuals": np.array(self.actuals),
            "drift_indices": self.drift_points,
            "losses": self.running_loss
        }
