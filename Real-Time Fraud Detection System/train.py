"""
train.py — Training pipeline CLI.

Usage:
    python train.py                              # synthetic data
    python train.py --data path/to/txns.csv --label is_fraud
    python train.py --n-samples 200000 --fraud-rate 0.02
"""

import argparse
import logging
import os

import pandas as pd
from sklearn.model_selection import train_test_split

from config import DATA_CONFIG, PATHS
from data.data_generator import FraudDataGenerator
from evaluation.metrics import FraudEvaluator
from models.ensemble import FraudDetector
from utils.helpers import Timer, save_json, setup_logging

logger = logging.getLogger(__name__)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data",         default=None,  help="CSV path (optional)")
    p.add_argument("--label",        default="is_fraud")
    p.add_argument("--n-samples",    type=int,   default=DATA_CONFIG["n_samples"])
    p.add_argument("--fraud-rate",   type=float, default=DATA_CONFIG["fraud_rate"])
    p.add_argument("--output-dir",   default=PATHS["models_dir"])
    p.add_argument("--no-eval",      action="store_true")
    return p.parse_args()


def main():
    setup_logging()
    args = parse_args()

    # ── Load / generate data ───────────────────────────────────────────────────
    with Timer("Data preparation"):
        if args.data:
            df = pd.read_csv(args.data)
            if args.label != "is_fraud":
                df = df.rename(columns={args.label: "is_fraud"})
        else:
            gen = FraudDataGenerator()
            df = gen.generate(n_samples=args.n_samples, fraud_rate=args.fraud_rate)

        # 70/10/20 split
        train_val, test_df = train_test_split(df, test_size=0.2,
                                              stratify=df["is_fraud"],
                                              random_state=42)
        train_df, val_df   = train_test_split(train_val, test_size=0.125,
                                              stratify=train_val["is_fraud"],
                                              random_state=42)
        logger.info("Train %d  Val %d  Test %d", len(train_df), len(val_df), len(test_df))

    # ── Train ──────────────────────────────────────────────────────────────────
    detector = FraudDetector()
    with Timer("Training"):
        detector.fit(train_df, val_df)

    # ── Evaluate ───────────────────────────────────────────────────────────────
    report = {}
    if not args.no_eval:
        with Timer("Evaluation"):
            evaluator = FraudEvaluator(detector)
            report = evaluator.run(test_df)
            print(evaluator.report_str(report))

    # ── Save ───────────────────────────────────────────────────────────────────
    os.makedirs(args.output_dir, exist_ok=True)
    model_path = os.path.join(args.output_dir, "fraud_detector.pkl")
    detector.save(model_path)
    if report:
        save_json(report, os.path.join(args.output_dir, "eval_report.json"))

    logger.info("Done. Model saved to: %s", model_path)
    return detector


if __name__ == "__main__":
    main()
