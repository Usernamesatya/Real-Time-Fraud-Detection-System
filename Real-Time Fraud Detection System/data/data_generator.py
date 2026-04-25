"""
data/data_generator.py — Synthetic fraud transaction dataset generator.

Generates realistic transactional data with:
  - Legitimate transaction patterns (normal amount distributions, business hours)
  - Fraud patterns (high amounts, unusual hours, velocity bursts, geo anomalies)
  - User behavioral profiles for velocity feature computation
"""

import logging
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from config import DATA_CONFIG

logger = logging.getLogger(__name__)

CARD_TYPES = ["visa", "mastercard", "amex", "discover"]
MERCHANT_CATS = [
    "grocery", "restaurant", "gas", "retail", "travel",
    "entertainment", "healthcare", "gambling", "crypto", "wire_transfer",
]
ENTRY_MODES = ["chip", "swipe", "contactless", "online", "manual"]
COUNTRIES = ["US", "GB", "CA", "DE", "FR", "AU", "JP", "MX", "BR", "IN",
             "NG", "RO", "UA", "PK", "VN", "KP", "IR"]


class FraudDataGenerator:
    """Generates a labelled synthetic transaction dataset."""

    def __init__(self, config: dict = None):
        self.cfg = config or DATA_CONFIG
        self.rng = np.random.default_rng(self.cfg["random_state"])

    def generate(
        self,
        n_samples: int = None,
        fraud_rate: float = None,
    ) -> pd.DataFrame:
        n = n_samples or self.cfg["n_samples"]
        rate = fraud_rate or self.cfg["fraud_rate"]
        n_fraud = int(n * rate)
        n_legit = n - n_fraud

        logger.info("Generating %d transactions (%d fraud, %d legit)…", n, n_fraud, n_legit)

        legit = self._generate_legitimate(n_legit)
        fraud = self._generate_fraud(n_fraud)

        df = pd.concat([legit, fraud], ignore_index=True)
        df = df.sample(frac=1, random_state=self.cfg["random_state"]).reset_index(drop=True)
        df["transaction_id"] = [f"TXN{str(i).zfill(8)}" for i in range(len(df))]

        logger.info("Dataset ready: %d rows, fraud rate=%.2f%%", len(df), 100 * df["is_fraud"].mean())
        return df

    def _generate_legitimate(self, n: int) -> pd.DataFrame:
        rng = self.rng
        base_date = datetime(2024, 1, 1)

        # Business-hours-weighted hour distribution
        hour_probs = np.array([0.5, 0.3, 0.2, 0.2, 0.3, 0.5,
                               1.0, 2.0, 3.0, 4.0, 4.5, 5.0,
                               5.0, 5.5, 5.0, 4.5, 4.0, 4.0,
                               3.5, 3.0, 2.5, 2.0, 1.5, 1.0])
        hour_probs /= hour_probs.sum()

        timestamps = [
            base_date + timedelta(
                days=int(rng.integers(0, 365)),
                hours=int(rng.choice(24, p=hour_probs)),
                minutes=int(rng.integers(0, 60)),
            )
            for _ in range(n)
        ]

        amounts = np.clip(rng.lognormal(3.5, 1.2, n), 1, 5000)
        n_users = max(1, n // 20)

        return pd.DataFrame({
            "timestamp":         timestamps,
            "user_id":           rng.integers(1, n_users + 1, n).astype(str),
            "amount":            amounts.round(2),
            "card_type":         rng.choice(CARD_TYPES, n, p=[0.45, 0.35, 0.15, 0.05]),
            "merchant_category": rng.choice(MERCHANT_CATS[:7], n),
            "entry_mode":        rng.choice(ENTRY_MODES, n, p=[0.4, 0.2, 0.25, 0.1, 0.05]),
            "country":           rng.choice(COUNTRIES[:10], n, p=[0.5, 0.1, 0.1, 0.05, 0.05,
                                                                    0.05, 0.05, 0.03, 0.04, 0.03]),
            "is_fraud":          np.zeros(n, dtype=int),
        })

    def _generate_fraud(self, n: int) -> pd.DataFrame:
        rng = self.rng
        base_date = datetime(2024, 1, 1)

        # Fraud skews toward late night
        hour_probs = np.array([3.0, 4.0, 5.0, 4.0, 3.0, 2.0,
                               1.5, 1.0, 1.0, 1.0, 1.0, 1.0,
                               1.0, 1.0, 1.0, 1.0, 1.5, 2.0,
                               2.0, 2.0, 2.5, 2.5, 3.0, 3.0])
        hour_probs /= hour_probs.sum()

        # Fraud patterns
        fraud_types = rng.choice(
            ["high_amount", "velocity", "geo_anomaly", "card_testing", "account_takeover"],
            n, p=[0.25, 0.30, 0.20, 0.15, 0.10],
        )
        n_users = max(1, n // 50)   # fewer users → more velocity per user

        amounts = []
        for ft in fraud_types:
            if ft == "high_amount":
                amounts.append(float(np.clip(rng.lognormal(7.5, 0.8), 500, 15000)))
            elif ft == "card_testing":
                amounts.append(float(rng.choice([0.01, 0.10, 1.00, 1.99])))
            else:
                amounts.append(float(np.clip(rng.lognormal(5.0, 1.5), 10, 8000)))

        timestamps = [
            base_date + timedelta(
                days=int(rng.integers(0, 365)),
                hours=int(rng.choice(24, p=hour_probs)),
                minutes=int(rng.integers(0, 60)),
            )
            for _ in range(n)
        ]

        country_choices = []
        for ft in fraud_types:
            if ft == "geo_anomaly":
                country_choices.append(rng.choice(["NG", "RO", "UA", "PK", "VN", "KP", "IR"]))
            else:
                country_choices.append(rng.choice(COUNTRIES))

        merchant_choices = []
        for ft in fraud_types:
            if ft in ("high_amount", "account_takeover"):
                merchant_choices.append(rng.choice(["crypto", "wire_transfer", "gambling"]))
            else:
                merchant_choices.append(rng.choice(MERCHANT_CATS))

        return pd.DataFrame({
            "timestamp":         timestamps,
            "user_id":           rng.integers(1, n_users + 1, n).astype(str),
            "amount":            np.round(amounts, 2),
            "card_type":         rng.choice(CARD_TYPES, n),
            "merchant_category": merchant_choices,
            "entry_mode":        rng.choice(ENTRY_MODES, n, p=[0.1, 0.1, 0.1, 0.6, 0.1]),
            "country":           country_choices,
            "is_fraud":          np.ones(n, dtype=int),
        })
