"""
data/feature_engineering.py — Feature engineering for fraud detection.

Builds velocity features, behavioral aggregates, risk indicators,
and encodes categoricals. Designed to run both in batch (training)
and single-row (real-time inference) modes.
"""

import logging
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler

from config import FEATURE_CONFIG

logger = logging.getLogger(__name__)

HIGH_RISK_COUNTRIES = set(FEATURE_CONFIG["geo_risk_countries"])
HIGH_RISK_MERCHANTS = set(FEATURE_CONFIG["high_risk_merchants"])
VELOCITY_WINDOWS = FEATURE_CONFIG["velocity_windows"]


class FeatureEngineer:
    """
    Transforms raw transaction DataFrames into ML-ready feature matrices.

    Two modes:
      - fit_transform(df)  : fit scalers/encoders on training data, then transform
      - transform(df)      : apply fitted transforms (inference / test)
    """

    def __init__(self, config: dict = None):
        self.cfg = config or FEATURE_CONFIG
        self._scaler = StandardScaler()
        self._label_encoders: dict[str, LabelEncoder] = {}
        self.feature_names: list[str] = []
        self.is_fitted = False

    # ── Public API ─────────────────────────────────────────────────────────────

    def fit_transform(self, df: pd.DataFrame) -> np.ndarray:
        """Fit on training data and return feature matrix."""
        df = self._base_features(df)
        df = self._velocity_features(df)
        df = self._behavioral_features(df)
        df = self._risk_flags(df)
        X = self._encode_and_scale(df, fit=True)
        self.is_fitted = True
        logger.info("Features ready: %d samples × %d features", X.shape[0], X.shape[1])
        return X

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """Transform using fitted encoders/scaler (no refitting)."""
        if not self.is_fitted:
            raise RuntimeError("Call fit_transform() first.")
        df = self._base_features(df)
        df = self._velocity_features(df)
        df = self._behavioral_features(df)
        df = self._risk_flags(df)
        return self._encode_and_scale(df, fit=False)

    def transform_single(self, tx: dict) -> np.ndarray:
        """Transform a single transaction dict to a (1, n_features) array."""
        return self.transform(pd.DataFrame([tx]))

    # ── Feature builders ───────────────────────────────────────────────────────

    def _base_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df = df.sort_values(["user_id", "timestamp"]).reset_index(drop=True)

        df["amount_log"] = np.log1p(df["amount"])
        df["hour_of_day"] = df["timestamp"].dt.hour
        df["day_of_week"] = df["timestamp"].dt.dayofweek
        df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
        df["is_night"] = df["hour_of_day"].isin(range(1, 5)).astype(int)
        return df

    def _velocity_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Count and sum transactions per user within rolling time windows."""
        for window_h in VELOCITY_WINDOWS:
            tx_counts = []
            amount_sums = []

            for _, row in df.iterrows():
                cutoff = row["timestamp"] - pd.Timedelta(hours=window_h)
                user_mask = (
                    (df["user_id"] == row["user_id"])
                    & (df["timestamp"] >= cutoff)
                    & (df["timestamp"] < row["timestamp"])
                )
                user_txs = df[user_mask]
                tx_counts.append(len(user_txs))
                amount_sums.append(float(user_txs["amount"].sum()))

            df[f"tx_count_{window_h}h"]    = tx_counts
            df[f"amount_sum_{window_h}h"]  = amount_sums

        return df

    def _behavioral_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Per-user aggregate statistics to detect deviations from baseline."""
        user_stats = (
            df.groupby("user_id")
            .agg(
                avg_amount_30d=("amount", "mean"),
                std_amount_30d=("amount", "std"),
                unique_merchants_7d=("merchant_category", "nunique"),
                days_since_first_tx=("timestamp", lambda x: (x.max() - x.min()).days),
            )
            .reset_index()
        )
        user_stats["std_amount_30d"] = user_stats["std_amount_30d"].fillna(0)
        df = df.merge(user_stats, on="user_id", how="left")

        df["amount_vs_avg_ratio"] = df["amount"] / (df["avg_amount_30d"] + 1e-9)

        # Time since user's last transaction
        df = df.sort_values(["user_id", "timestamp"])
        df["prev_timestamp"] = df.groupby("user_id")["timestamp"].shift(1)
        df["time_since_last_tx"] = (
            (df["timestamp"] - df["prev_timestamp"])
            .dt.total_seconds()
            .fillna(86400)
            .clip(0, 86400 * 30)
        )
        return df

    def _risk_flags(self, df: pd.DataFrame) -> pd.DataFrame:
        """Categorical risk indicators."""
        df["country_risk"] = df["country"].apply(
            lambda c: "high" if c in HIGH_RISK_COUNTRIES else "low"
        )
        df["high_risk_merchant"] = df["merchant_category"].isin(HIGH_RISK_MERCHANTS).astype(int)
        df["online_tx"] = (df["entry_mode"] == "online").astype(int)
        return df

    # ── Encode & scale ─────────────────────────────────────────────────────────

    def _encode_and_scale(self, df: pd.DataFrame, fit: bool) -> np.ndarray:
        num_cols = [c for c in self.cfg["numerical_features"] if c in df.columns]
        cat_cols = [c for c in self.cfg["categorical_features"] if c in df.columns]

        # Also include derived binary flags
        extra_flags = ["is_weekend", "is_night", "high_risk_merchant", "online_tx"]
        extra = [c for c in extra_flags if c in df.columns]

        X_num = df[num_cols].fillna(0).values.astype(np.float32)
        X_extra = df[extra].fillna(0).values.astype(np.float32) if extra else np.zeros((len(df), 0))

        cat_parts = []
        for col in cat_cols:
            if fit:
                le = LabelEncoder()
                encoded = le.fit_transform(df[col].fillna("unknown").astype(str))
                self._label_encoders[col] = le
            else:
                le = self._label_encoders.get(col)
                if le is None:
                    encoded = np.zeros(len(df))
                else:
                    vals = df[col].fillna("unknown").astype(str)
                    # Handle unseen categories
                    encoded = np.array([
                        le.transform([v])[0] if v in le.classes_ else 0
                        for v in vals
                    ])
            cat_parts.append(encoded.reshape(-1, 1).astype(np.float32))

        X_cat = np.hstack(cat_parts) if cat_parts else np.zeros((len(df), 0))
        X = np.hstack([X_num, X_cat, X_extra])

        if fit:
            X_scaled = self._scaler.fit_transform(X)
            self.feature_names = num_cols + cat_cols + extra
        else:
            X_scaled = self._scaler.transform(X)

        return X_scaled.astype(np.float32)
