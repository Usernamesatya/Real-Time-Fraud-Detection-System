"""
demo.py — Full end-to-end demonstration of the Fraud Detection System.

Runs without external data:
  1. Generates synthetic transaction dataset (100K rows, ~1.5% fraud)
  2. Trains Isolation Forest, XGBoost, Autoencoder + rule engine
  3. Evaluates: AUC-ROC, AUC-PR, KS, F1, cost, latency
  4. Shows real-time single-transaction decisions (legit, fraud, rule-block)
  5. Prints SHAP-based explanations for flagged transactions

Run:
    python demo.py
"""

import logging
from datetime import datetime

import numpy as np
from sklearn.model_selection import train_test_split

from config import DATA_CONFIG
from data.data_generator import FraudDataGenerator
from evaluation.metrics import FraudEvaluator
from models.ensemble import FraudDetector
from utils.helpers import Timer, format_decision, setup_logging

setup_logging(level=logging.WARNING)
logging.getLogger("demo").setLevel(logging.INFO)
logger = logging.getLogger("demo")


def sep(char="─", w=58):
    print(char * w)


def main():
    print()
    sep("═")
    print("  Real-Time Fraud Detection System — Demo")
    sep("═")

    # ── 1. Data ────────────────────────────────────────────────────────────────
    print("\n[1/4] Generating synthetic dataset …")
    gen = FraudDataGenerator()
    with Timer("Data generation"):
        df = gen.generate(n_samples=50_000, fraud_rate=0.015)

    train_val, test_df = train_test_split(df, test_size=0.2, stratify=df["is_fraud"], random_state=42)
    train_df, val_df   = train_test_split(train_val, test_size=0.125, stratify=train_val["is_fraud"], random_state=42)

    fraud_count = int(df["is_fraud"].sum())
    print(f"      Total rows  : {len(df):,}")
    print(f"      Fraud rows  : {fraud_count:,}  ({100*fraud_count/len(df):.2f}%)")
    print(f"      Train/Val/Test : {len(train_df):,} / {len(val_df):,} / {len(test_df):,}")

    # ── 2. Train ───────────────────────────────────────────────────────────────
    print("\n[2/4] Training models …")
    detector = FraudDetector()
    with Timer("Training"):
        detector.fit(train_df, val_df)

    # ── 3. Evaluate ────────────────────────────────────────────────────────────
    print("\n[3/4] Evaluating on held-out test set …")
    evaluator = FraudEvaluator(detector)
    with Timer("Evaluation"):
        report = evaluator.run(test_df, max_latency_samples=100)

    sep()
    print("  Evaluation Results")
    sep()
    key_metrics = [
        ("AUC-ROC",        "auc_roc"),
        ("AUC-PR",         "auc_pr"),
        ("KS statistic",   "ks_statistic"),
        ("F1 @ threshold", "f1_at_threshold"),
        ("Best F1",        "best_f1"),
        ("Precision",      "precision"),
        ("Recall",         "recall"),
        ("Business cost",  "business_cost"),
        ("Latency p50 ms", "latency_p50_ms"),
        ("Latency p99 ms", "latency_p99_ms"),
        ("XGBoost AUC",    "score_xgboost_auc"),
        ("IsoForest AUC",  "score_isolation_forest_auc"),
        ("Autoencoder AUC","score_autoencoder_auc"),
    ]
    for label, key in key_metrics:
        v = report.get(key)
        if v is not None:
            bar = "█" * int(min(v, 1.0) * 20) if v <= 1.0 else ""
            print(f"  {label:<22}  {v:>8.4f}  {bar}")
    sep()

    # ── 4. Real-time decisions ─────────────────────────────────────────────────
    print("\n[4/4] Real-time transaction decisions\n")

    scenarios = [
        {
            "label": "Normal grocery purchase",
            "tx": {
                "transaction_id": "TXN_DEMO_001",
                "user_id": "user_stable_01",
                "amount": 45.50,
                "country": "US",
                "merchant_category": "grocery",
                "entry_mode": "chip",
                "card_type": "visa",
                "timestamp": datetime.now().isoformat(),
                "tx_count_1h": 1, "tx_count_6h": 2, "tx_count_24h": 4,
                "amount_sum_1h": 45.5, "amount_sum_24h": 120.0,
                "days_since_first_tx": 540, "unique_merchants_7d": 5,
                "avg_amount_30d": 55.0, "std_amount_30d": 20.0,
                "amount_vs_avg_ratio": 0.83, "time_since_last_tx": 18000,
                "hour_of_day": 14, "day_of_week": 1,
            },
        },
        {
            "label": "High-amount crypto transfer at 2 AM",
            "tx": {
                "transaction_id": "TXN_DEMO_002",
                "user_id": "user_new_99",
                "amount": 4800.00,
                "country": "US",
                "merchant_category": "crypto",
                "entry_mode": "online",
                "card_type": "visa",
                "timestamp": datetime.now().isoformat(),
                "tx_count_1h": 3, "tx_count_6h": 7, "tx_count_24h": 12,
                "amount_sum_1h": 9600.0, "amount_sum_24h": 15000.0,
                "days_since_first_tx": 3, "unique_merchants_7d": 1,
                "avg_amount_30d": 120.0, "std_amount_30d": 30.0,
                "amount_vs_avg_ratio": 40.0, "time_since_last_tx": 180,
                "hour_of_day": 2, "day_of_week": 5,
            },
        },
        {
            "label": "Sanctioned country hard-block",
            "tx": {
                "transaction_id": "TXN_DEMO_003",
                "user_id": "user_geo_01",
                "amount": 200.00,
                "country": "KP",     # North Korea — hard block
                "merchant_category": "retail",
                "entry_mode": "online",
                "card_type": "mastercard",
                "timestamp": datetime.now().isoformat(),
                "tx_count_1h": 1, "tx_count_6h": 1, "tx_count_24h": 2,
                "amount_sum_1h": 200.0, "amount_sum_24h": 350.0,
                "days_since_first_tx": 100, "unique_merchants_7d": 3,
                "avg_amount_30d": 180.0, "std_amount_30d": 40.0,
                "amount_vs_avg_ratio": 1.1, "time_since_last_tx": 3600,
                "hour_of_day": 10, "day_of_week": 2,
            },
        },
        {
            "label": "Card testing pattern (tiny amount, rapid fire)",
            "tx": {
                "transaction_id": "TXN_DEMO_004",
                "user_id": "user_probe_07",
                "amount": 0.01,
                "country": "US",
                "merchant_category": "retail",
                "entry_mode": "online",
                "card_type": "visa",
                "timestamp": datetime.now().isoformat(),
                "tx_count_1h": 9, "tx_count_6h": 18, "tx_count_24h": 25,
                "amount_sum_1h": 0.15, "amount_sum_24h": 0.35,
                "days_since_first_tx": 1, "unique_merchants_7d": 9,
                "avg_amount_30d": 0.05, "std_amount_30d": 0.02,
                "amount_vs_avg_ratio": 0.2, "time_since_last_tx": 35,
                "hour_of_day": 23, "day_of_week": 6,
            },
        },
    ]

    for scenario in scenarios:
        sep()
        print(f"  Scenario: {scenario['label']}")
        sep()
        result = detector.predict_one(scenario["tx"])
        print(format_decision(result))
        print()

    sep("═")
    print("  Demo complete.")
    sep("═")
    print()


if __name__ == "__main__":
    main()
