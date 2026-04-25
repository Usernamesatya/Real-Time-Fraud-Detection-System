"""
models/isolation_forest.py — Unsupervised anomaly detection via Isolation Forest.

Trains only on non-fraud (or all) data to learn the "normal" transaction
distribution. Anomaly scores are mapped to [0,1] fraud probability.
"""

import logging

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import MinMaxScaler

from config import ISO_FOREST_CONFIG

logger = logging.getLogger(__name__)


class IsolationForestDetector:
    """
    Isolation Forest fraud detector.

    Higher output score → more anomalous → more likely fraud.
    """

    def __init__(self, config: dict = None):
        self.cfg = config or ISO_FOREST_CONFIG
        self._model: IsolationForest = None
        self._score_scaler = MinMaxScaler()
        self.is_fitted = False

    def fit(self, X: np.ndarray, y: np.ndarray = None) -> "IsolationForestDetector":
        """
        Fit the Isolation Forest.
        If labels y are provided, train only on legitimate transactions (y=0)
        so the model learns the normal distribution explicitly.
        """
        logger.info("Training IsolationForest on %d samples…", X.shape[0])

        X_train = X[y == 0] if y is not None else X
        logger.info("  → using %d legitimate samples for fitting", len(X_train))

        self._model = IsolationForest(
            n_estimators=self.cfg["n_estimators"],
            max_samples=self.cfg["max_samples"],
            contamination=self.cfg["contamination"],
            max_features=self.cfg["max_features"],
            random_state=self.cfg["random_state"],
            n_jobs=self.cfg["n_jobs"],
        )
        self._model.fit(X_train)

        # Calibrate score scaler on full training set
        raw_scores = -self._model.score_samples(X)   # higher = more anomalous
        self._score_scaler.fit(raw_scores.reshape(-1, 1))

        self.is_fitted = True
        logger.info("IsolationForest training complete.")
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return fraud probability in [0, 1] for each sample."""
        if not self.is_fitted:
            raise RuntimeError("Call fit() first.")
        raw = -self._model.score_samples(X)
        scaled = self._score_scaler.transform(raw.reshape(-1, 1)).flatten()
        return np.clip(scaled, 0, 1).astype(np.float32)

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """Return binary predictions (1 = fraud)."""
        return (self.predict_proba(X) >= threshold).astype(int)

    def anomaly_score(self, X: np.ndarray) -> np.ndarray:
        """Raw isolation forest anomaly score (before scaling)."""
        if not self.is_fitted:
            raise RuntimeError("Call fit() first.")
        return -self._model.score_samples(X)
