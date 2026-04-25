"""
predict.py — Real-time inference CLI.

Usage:
    python predict.py --model saved_models/fraud_detector.pkl --amount 9999 --country NG
    python predict.py --batch path/to/new_transactions.csv
"""

import argparse
import json
import logging
from datetime import datetime

import pandas as pd

from models.ensemble import FraudDetector
from utils.helpers import format_decision, setup_logging

logger = logging.getLogger(__name__)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model",     default="saved_models/fraud_detector.pkl")
    p.add_argument("--batch",     default=None, help="CSV of transactions to score")
    p.add_argument("--amount",    type=float, default=150.0)
    p.add_argument("--country",   default="US")
    p.add_argument("--merchant",  default="grocery")
    p.add_argument("--entry",     default="chip")
    p.add_argument("--user",      default="user_001")
    p.add_argument("--output",    default=None, help="Save batch results CSV")
    return p.parse_args()


def main():
    setup_logging(level=logging.WARNING)
    args = parse_args()

    detector = FraudDetector.load(args.model)

    if args.batch:
        df = pd.read_csv(args.batch)
        results = detector.predict_batch(df)
        print(results[["transaction_id", "fraud_score", "decision"]].to_string(index=False))
        if args.output:
            results.to_csv(args.output, index=False)
            print(f"\nResults saved → {args.output}")
        return

    # Single transaction
    tx = {
        "transaction_id":  "TXN_LIVE_001",
        "user_id":         args.user,
        "amount":          args.amount,
        "country":         args.country,
        "merchant_category": args.merchant,
        "entry_mode":      args.entry,
        "card_type":       "visa",
        "timestamp":       datetime.now().isoformat(),
    }

    result = detector.predict_one(tx)
    print(f"\n{'─'*50}")
    print(format_decision(result))
    print(f"{'─'*50}\n")
    return result


if __name__ == "__main__":
    main()
