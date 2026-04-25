"""
evaluation/metrics.py — Comprehensive evaluation for fraud detection systems.

Metrics:
  - AUC-ROC          (overall discrimination power)
  - AUC-PR           (precision-recall curve area; better for imbalanced data)
  - KS Statistic     (max separation between fraud / legit score distributions)
  - F1 at optimal threshold
  - Confusion matrix at configurable threshold
  - Business cost    (weighted FP/FN cost model)
  - Per-model score distributions
  - Latency statistics
"""

import logging
import time

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from config import EVAL_CONFIG

logger = logging.getLogger(__name__)


# ── Individual metrics ────────────────────────────────────────────────────────

def auc_roc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    try:
        return float(roc_auc_score(y_true, y_score))
    except ValueError:
        return 0.0


def auc_pr(y_true: np.ndarray, y_score: np.ndarray) -> float:
    try:
        return float(average_precision_score(y_true, y_score))
    except ValueError:
        return 0.0


def ks_statistic(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Kolmogorov-Smirnov statistic: max(TPR - FPR) over all thresholds."""
    fpr, tpr, _ = roc_curve(y_true, y_score)
    return float(np.max(tpr - fpr))


def optimal_f1(y_true: np.ndarray, y_score: np.ndarray) -> tuple[float, float]:
    """Return (best_f1, threshold_at_best_f1)."""
    prec, rec, thresholds = precision_recall_curve(y_true, y_score)
    f1_scores = 2 * prec * rec / (prec + rec + 1e-9)
    best_idx = np.argmax(f1_scores)
    thresh = thresholds[best_idx] if best_idx < len(thresholds) else 0.5
    return float(f1_scores[best_idx]), float(thresh)


def business_cost(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    fn_cost: float = 500.0,
    fp_cost: float = 5.0,
) -> float:
    """Total cost from false negatives (missed fraud) and false positives (declined legit)."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return float(fn * fn_cost + fp * fp_cost)


# ── Full evaluator ────────────────────────────────────────────────────────────

class FraudEvaluator:
    """
    Evaluates a trained FraudDetector on a labelled test set.

    Usage
    -----
    evaluator = FraudEvaluator(detector)
    report = evaluator.run(test_df)
    print(evaluator.report_str(report))
    """

    def __init__(self, detector, config: dict = None):
        self.detector = detector
        self.cfg = config or EVAL_CONFIG

    def run(self, test_df: pd.DataFrame, max_latency_samples: int = 200) -> dict:
        logger.info("Running evaluation on %d samples…", len(test_df))
        y_true = test_df["is_fraud"].values.astype(int)

        # Batch scoring
        results_df = self.detector.predict_batch(test_df)
        y_score = results_df["fraud_score"].values
        block_threshold = self.detector.cfg["block_threshold"]
        y_pred = (y_score >= block_threshold).astype(int)

        # Core metrics
        best_f1, best_thresh = optimal_f1(y_true, y_score)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

        report = {
            "n_samples":      len(y_true),
            "fraud_rate":     float(y_true.mean()),
            "auc_roc":        auc_roc(y_true, y_score),
            "auc_pr":         auc_pr(y_true, y_score),
            "ks_statistic":   ks_statistic(y_true, y_score),
            "f1_at_threshold": float(f1_score(y_true, y_pred, zero_division=0)),
            "best_f1":        best_f1,
            "best_f1_threshold": best_thresh,
            "precision":      float(tp / (tp + fp + 1e-9)),
            "recall":         float(tp / (tp + fn + 1e-9)),
            "specificity":    float(tn / (tn + fp + 1e-9)),
            "true_positives":  int(tp),
            "false_positives": int(fp),
            "true_negatives":  int(tn),
            "false_negatives": int(fn),
            "business_cost":  business_cost(
                y_true, y_pred,
                fn_cost=self.cfg["cost_matrix"]["false_negative_cost"],
                fp_cost=self.cfg["cost_matrix"]["false_positive_cost"],
            ),
        }

        # Per-model scores
        for col in ["score_xgboost", "score_isolation_forest", "score_autoencoder"]:
            if col in results_df.columns:
                model_scores = results_df[col].values
                report[f"{col}_auc"] = auc_roc(y_true, model_scores)

        # Decision distribution
        decisions = results_df["decision"].value_counts(normalize=True)
        for d in ["allow", "review", "block"]:
            report[f"decision_{d}_rate"] = float(decisions.get(d, 0))

        # Latency on a sample
        sample = test_df.head(max_latency_samples)
        latencies = []
        for _, row in sample.iterrows():
            t0 = time.perf_counter()
            self.detector.predict_one(row.to_dict())
            latencies.append((time.perf_counter() - t0) * 1000)

        report["latency_p50_ms"]  = float(np.percentile(latencies, 50))
        report["latency_p95_ms"]  = float(np.percentile(latencies, 95))
        report["latency_p99_ms"]  = float(np.percentile(latencies, 99))
        report["latency_mean_ms"] = float(np.mean(latencies))

        logger.info("Evaluation complete. AUC-ROC=%.4f  AUC-PR=%.4f", report["auc_roc"], report["auc_pr"])
        return report

    def report_str(self, report: dict = None, test_df: pd.DataFrame = None) -> str:
        if report is None and test_df is not None:
            report = self.run(test_df)
        lines = ["=" * 55, "  Fraud Detection System — Evaluation Report", "=" * 55]
        sections = {
            "Discrimination": ["auc_roc", "auc_pr", "ks_statistic"],
            "Classification": ["f1_at_threshold", "best_f1", "precision", "recall", "specificity"],
            "Confusion matrix": ["true_positives", "false_positives", "true_negatives", "false_negatives"],
            "Business cost ($)": ["business_cost"],
            "Decision distribution": ["decision_allow_rate", "decision_review_rate", "decision_block_rate"],
            "Latency (ms)": ["latency_mean_ms", "latency_p50_ms", "latency_p95_ms", "latency_p99_ms"],
            "Per-model AUC": [k for k in report if k.endswith("_auc")],
        }
        for section, keys in sections.items():
            lines.append(f"\n  {section}")
            lines.append("  " + "-" * 40)
            for k in keys:
                v = report.get(k)
                if v is None:
                    continue
                fmt = f"{v:,.0f}" if isinstance(v, (int,)) or k in ("business_cost",) else f"{v:.4f}"
                lines.append(f"  {k:<35} {fmt}")
        lines.append("\n" + "=" * 55)
        return "\n".join(lines)
