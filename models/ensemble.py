"""
models/ensemble.py — Weighted ensemble decision layer.

Combines scores from:
  - XGBoost classifier       (supervised)
  - Isolation Forest          (unsupervised)
  - Autoencoder               (deep reconstruction)
  - Rule Engine               (deterministic hard-blocks)

Produces a unified fraud_score ∈ [0,1] and a decision:
  "block" | "review" | "allow"

Also the top-level FraudDetector class that orchestrates the full pipeline:
  raw transaction dict → features → models → decision
"""

import logging
import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from config import ENSEMBLE_CONFIG
from data.feature_engineering import FeatureEngineer
from models.autoencoder import AutoencoderDetector
from models.isolation_forest import IsolationForestDetector
from models.xgboost_model import XGBoostFraudClassifier
from rules.rule_engine import RuleEngine

logger = logging.getLogger(__name__)


@dataclass
class FraudDecision:
    transaction_id: str
    fraud_score: float           # 0–1
    decision: str                # "allow" | "review" | "block"
    model_scores: dict           # per-model breakdown
    rule_triggered: bool
    rule_reasons: list[str]
    explanation: list[dict]      # SHAP reasons from XGBoost
    latency_ms: float


class EnsembleScorer:
    """Weighted average of model fraud probabilities."""

    def __init__(self, config: dict = None):
        self.cfg = config or ENSEMBLE_CONFIG
        self.weights = self.cfg["weights"]

    def score(
        self,
        p_xgb: np.ndarray,
        p_iso: np.ndarray,
        p_ae:  np.ndarray,
    ) -> np.ndarray:
        w = self.weights
        combined = (
            w["xgboost"]          * p_xgb
            + w["isolation_forest"] * p_iso
            + w["autoencoder"]      * p_ae
        )
        return np.clip(combined, 0, 1).astype(np.float32)

    def decide(self, score: float, rule_action: str = "pass") -> str:
        if self.cfg["rule_engine_override"] and rule_action == "block":
            return "block"
        if score >= self.cfg["block_threshold"]:
            return "block"
        if score >= self.cfg["review_threshold"] or rule_action == "review":
            return "review"
        return "allow"


class FraudDetector:
    """
    Full fraud detection pipeline.

    Usage
    -----
    detector = FraudDetector()
    detector.fit(train_df)

    result = detector.predict_one(transaction_dict)
    results_df = detector.predict_batch(df)
    """

    def __init__(self, config: dict = None):
        self.cfg = config or ENSEMBLE_CONFIG
        self.feature_engineer = FeatureEngineer()
        self.iso_forest = IsolationForestDetector()
        self.xgb_model  = XGBoostFraudClassifier()
        self.autoencoder = AutoencoderDetector()
        self.rule_engine = RuleEngine()
        self.ensemble    = EnsembleScorer(config)
        self.is_fitted   = False
        self._train_df: Optional[pd.DataFrame] = None

    # ── Fit ────────────────────────────────────────────────────────────────────

    def fit(self, train_df: pd.DataFrame, val_df: pd.DataFrame = None) -> "FraudDetector":
        logger.info("=== FraudDetector: starting fit ===")
        self._train_df = train_df.copy()

        y_train = train_df["is_fraud"].values.astype(int)
        X_train = self.feature_engineer.fit_transform(train_df)
        self.xgb_model.feature_names = self.feature_engineer.feature_names

        X_val, y_val = None, None
        if val_df is not None:
            X_val = self.feature_engineer.transform(val_df)
            y_val = val_df["is_fraud"].values.astype(int)

        self.iso_forest.fit(X_train, y_train)
        self.xgb_model.fit(X_train, y_train, X_val, y_val)
        self.autoencoder.fit(X_train, y_train)

        self.is_fitted = True
        logger.info("=== FraudDetector ready ===")
        return self

    # ── Inference ──────────────────────────────────────────────────────────────

    def predict_one(self, tx: dict) -> FraudDecision:
        """Score a single transaction dict in real time."""
        t0 = time.perf_counter()
        tx_id = tx.get("transaction_id", "unknown")

        # Rule engine (fast, deterministic — runs first)
        rule_decision = self.rule_engine.evaluate(tx)

        # Feature transform (single row)
        df = pd.DataFrame([tx])
        X = self.feature_engineer.transform(df)

        # Model scores
        p_iso = float(self.iso_forest.predict_proba(X)[0])
        p_xgb = float(self.xgb_model.predict_proba(X)[0])
        p_ae  = float(self.autoencoder.predict_proba(X)[0])

        fraud_score = float(self.ensemble.score(
            np.array([p_xgb]), np.array([p_iso]), np.array([p_ae])
        )[0])

        decision = self.ensemble.decide(fraud_score, rule_decision.action)

        # SHAP explanation (XGBoost only, top-3 factors)
        explanation = self.xgb_model.explain(X, top_k=3)[0]

        latency = (time.perf_counter() - t0) * 1000

        return FraudDecision(
            transaction_id=tx_id,
            fraud_score=round(fraud_score, 4),
            decision=decision,
            model_scores={
                "xgboost": round(p_xgb, 4),
                "isolation_forest": round(p_iso, 4),
                "autoencoder": round(p_ae, 4),
            },
            rule_triggered=bool(rule_decision.triggered_rules),
            rule_reasons=[r.reason for r in rule_decision.triggered_rules],
            explanation=explanation,
            latency_ms=round(latency, 2),
        )

    def predict_batch(self, df: pd.DataFrame) -> pd.DataFrame:
        """Score a batch DataFrame; returns original df with score/decision columns."""
        if not self.is_fitted:
            raise RuntimeError("Call fit() first.")

        X = self.feature_engineer.transform(df)
        p_iso = self.iso_forest.predict_proba(X)
        p_xgb = self.xgb_model.predict_proba(X)
        p_ae  = self.autoencoder.predict_proba(X)
        scores = self.ensemble.score(p_xgb, p_iso, p_ae)

        rule_decisions = self.rule_engine.evaluate_batch(df)
        decisions = [
            self.ensemble.decide(float(s), rd.action)
            for s, rd in zip(scores, rule_decisions)
        ]

        result = df.copy()
        result["fraud_score"]          = scores
        result["decision"]             = decisions
        result["score_xgboost"]        = p_xgb
        result["score_isolation_forest"] = p_iso
        result["score_autoencoder"]    = p_ae
        result["rule_triggered"]       = [bool(rd.triggered_rules) for rd in rule_decisions]
        return result

    # ── Persistence ────────────────────────────────────────────────────────────

    def save(self, path: str) -> None:
        import joblib, os
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        joblib.dump(self, path)
        logger.info("FraudDetector saved → %s", path)

    @staticmethod
    def load(path: str) -> "FraudDetector":
        import joblib
        detector = joblib.load(path)
        logger.info("FraudDetector loaded ← %s", path)
        return detector
