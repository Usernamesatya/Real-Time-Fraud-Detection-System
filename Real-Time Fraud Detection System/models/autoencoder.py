"""
models/autoencoder.py — Autoencoder-based anomaly detection.

Trains only on legitimate transactions. At inference time, fraudulent
transactions produce higher reconstruction errors because the model
has not learned to reconstruct them.

Architecture: encoder → bottleneck → decoder (symmetric MLP).
"""

import logging
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from config import AUTOENCODER_CONFIG

logger = logging.getLogger(__name__)


class _AutoencoderNet(nn.Module):
    def __init__(self, input_dim: int, hidden_dims: list, bottleneck_dim: int, dropout: float):
        super().__init__()

        # Encoder
        enc_layers = []
        in_d = input_dim
        for h in hidden_dims:
            enc_layers += [nn.Linear(in_d, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(dropout)]
            in_d = h
        enc_layers.append(nn.Linear(in_d, bottleneck_dim))
        self.encoder = nn.Sequential(*enc_layers)

        # Decoder (mirror of encoder)
        dec_layers = []
        in_d = bottleneck_dim
        for h in reversed(hidden_dims):
            dec_layers += [nn.Linear(in_d, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(dropout)]
            in_d = h
        dec_layers.append(nn.Linear(in_d, input_dim))
        self.decoder = nn.Sequential(*dec_layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))

    def reconstruction_error(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            recon = self.forward(x)
        return ((x - recon) ** 2).mean(dim=1)


class AutoencoderDetector:
    """Autoencoder-based anomaly detector for fraud."""

    def __init__(self, config: dict = None):
        self.cfg = config or AUTOENCODER_CONFIG
        self._net: Optional[_AutoencoderNet] = None
        self._threshold: float = 0.0
        self._error_min: float = 0.0
        self._error_max: float = 1.0
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.is_fitted = False

    def fit(self, X: np.ndarray, y: np.ndarray = None) -> "AutoencoderDetector":
        """Train on legitimate transactions only (y=0 rows if y is provided)."""
        logger.info("Training Autoencoder on device=%s…", self._device)

        X_train = X[y == 0] if y is not None else X
        logger.info("  → %d legitimate samples", len(X_train))

        input_dim = X_train.shape[1]
        self._net = _AutoencoderNet(
            input_dim=input_dim,
            hidden_dims=self.cfg["hidden_dims"],
            bottleneck_dim=self.cfg["bottleneck_dim"],
            dropout=self.cfg["dropout"],
        ).to(self._device)

        optimizer = torch.optim.Adam(
            self._net.parameters(),
            lr=self.cfg["learning_rate"],
            weight_decay=self.cfg["weight_decay"],
        )
        criterion = nn.MSELoss()
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)

        tensor = torch.tensor(X_train, dtype=torch.float32)
        dataset = TensorDataset(tensor)
        loader = DataLoader(dataset, batch_size=self.cfg["batch_size"], shuffle=True)

        best_loss = float("inf")
        patience_counter = 0

        for epoch in range(self.cfg["epochs"]):
            self._net.train()
            epoch_loss = 0.0
            for (batch,) in loader:
                batch = batch.to(self._device)
                recon = self._net(batch)
                loss = criterion(recon, batch)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item() * len(batch)

            epoch_loss /= len(X_train)
            scheduler.step(epoch_loss)

            if epoch_loss < best_loss - 1e-6:
                best_loss = epoch_loss
                patience_counter = 0
            else:
                patience_counter += 1

            if (epoch + 1) % 10 == 0:
                logger.info("  Epoch %d/%d  loss=%.6f", epoch + 1, self.cfg["epochs"], epoch_loss)

            if patience_counter >= self.cfg["patience"]:
                logger.info("  Early stopping at epoch %d", epoch + 1)
                break

        # Compute anomaly threshold on training data
        train_errors = self._get_errors(X_train)
        self._error_min = float(train_errors.min())
        self._error_max = float(train_errors.max())
        self._threshold = float(np.percentile(train_errors, self.cfg["anomaly_percentile"]))

        logger.info(
            "Autoencoder ready. Threshold=%.6f (p%d of train errors)",
            self._threshold, self.cfg["anomaly_percentile"],
        )
        self.is_fitted = True
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return fraud probability in [0,1] based on reconstruction error."""
        if not self.is_fitted:
            raise RuntimeError("Call fit() first.")
        errors = self._get_errors(X)
        # Normalise: errors above threshold map toward 1
        probs = np.clip(
            (errors - self._error_min) / (self._error_max - self._error_min + 1e-9),
            0, 1,
        )
        return probs.astype(np.float32)

    def predict(self, X: np.ndarray) -> np.ndarray:
        errors = self._get_errors(X)
        return (errors > self._threshold).astype(int)

    def _get_errors(self, X: np.ndarray) -> np.ndarray:
        self._net.eval()
        tensor = torch.tensor(X, dtype=torch.float32).to(self._device)
        with torch.no_grad():
            errors = self._net.reconstruction_error(tensor).cpu().numpy()
        return errors
