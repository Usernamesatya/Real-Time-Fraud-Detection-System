"""
models/xgboost_model.py — Supervised XGBoost fraud classifier with SHAP explanations.

Handles severe class imbalance via scale_pos_weight.
Exposes SHAP-based feature importance for explainability.
"""

import logging
from typing import Optional

import numpy as np
import pandas as pd
import xgboost as xgb

from config import XGBOOST_CONFIG

logger = logging.getLogger(__name__)


class XGBoostFraudClassifier:
    """XGBoost binary classifier for fraud detection."""

    def __init__(self, config: dict = None, feature_names: list = None):
        self.cfg = config or XGBOOST_CONFIG
        self.feature_names = feature_names or []
        self._model: Optional[xgb.XGBClassifier] = None
        self._shap_explainer = None
        self.is_fitted = False

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray = None,
        y_val: np.ndarray = None,
    ) -> "XGBoostFraudClassifier":
        logger.info(
            "Training XGBoost: %d samples, fraud rate=%.2f%%",
            len(y_train), 100 * y_train.mean(),
        )

        eval_set = [(X_val, y_val)] if X_val is not None else None
        verbose = 50 if eval_set else False

        self._model = xgb.XGBClassifier(
            n_estimators=self.cfg["n_estimators"],
            max_depth=self.cfg["max_depth"],
            learning_rate=self.cfg["learning_rate"],
            subsample=self.cfg["subsample"],
            colsample_bytree=self.cfg["colsample_bytree"],
            scale_pos_weight=self.cfg["scale_pos_weight"],
            eval_metric=self.cfg["eval_metric"],
            early_stopping_rounds=self.cfg["early_stopping_rounds"] if eval_set else None,
            random_state=self.cfg["random_state"],
            n_jobs=self.cfg["n_jobs"],
            tree_method=self.cfg["tree_method"],
            use_label_encoder=False,
        )
        self._model.fit(
            X_train, y_train,
            eval_set=eval_set,
            verbose=verbose,
        )

        if eval_set:
            best_iter = self._model.best_iteration
            logger.info("XGBoost best iteration: %d", best_iter)

        self.is_fitted = True
        logger.info("XGBoost training complete.")
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return fraud probability for each sample."""
        if not self.is_fitted:
            raise RuntimeError("Call fit() first.")
        return self._model.predict_proba(X)[:, 1].astype(np.float32)

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X) >= threshold).astype(int)

    def feature_importance(self, importance_type: str = "gain") -> pd.DataFrame:
        """Return feature importances as a sorted DataFrame."""
        if not self.is_fitted:
            raise RuntimeError("Call fit() first.")
        scores = self._model.get_booster().get_score(importance_type=importance_type)
        names = self.feature_names or list(scores.keys())
        fi = pd.DataFrame(list(scores.items()), columns=["feature", "importance"])
        return fi.sort_values("importance", ascending=False).reset_index(drop=True)

    def explain(self, X: np.ndarray, top_k: int = 5) -> list[dict]:
        """
        Return SHAP-based explanations for each sample.
        Each entry is {"feature": name, "shap_value": float, "direction": "risk"/"safe"}.
        """
        try:
            import shap
        except ImportError:
            logger.warning("shap not installed — explanations unavailable.")
            return [{}] * len(X)

        if self._shap_explainer is None:
            self._shap_explainer = shap.TreeExplainer(self._model)

        shap_values = self._shap_explainer.shap_values(X)
        explanations = []
        names = self.feature_names or [f"f{i}" for i in range(X.shape[1])]

        for i in range(len(X)):
            row_shap = shap_values[i]
            top_idx = np.argsort(np.abs(row_shap))[::-1][:top_k]
            reasons = [
                {
                    "feature": names[j] if j < len(names) else f"f{j}",
                    "shap_value": float(row_shap[j]),
                    "direction": "risk" if row_shap[j] > 0 else "safe",
                }
                for j in top_idx
            ]
            explanations.append(reasons)

        return explanations
