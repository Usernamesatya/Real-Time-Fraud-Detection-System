"""
utils/helpers.py — Logging, timing, serialization, and display utilities.
"""

import json
import logging
import os
import time
from pathlib import Path
from typing import Any


def setup_logging(level: int = logging.INFO, log_file: str = None) -> None:
    fmt = "%(asctime)s | %(levelname)-8s | %(name)s — %(message)s"
    handlers = [logging.StreamHandler()]
    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file))
    logging.basicConfig(level=level, format=fmt, handlers=handlers, force=True)


class Timer:
    def __init__(self, label: str = ""):
        self.label = label
        self._logger = logging.getLogger(__name__)

    def __enter__(self):
        self._start = time.perf_counter()
        return self

    def __exit__(self, *_):
        self.elapsed = time.perf_counter() - self._start
        self._logger.info("%s  %.2fs", self.label or "elapsed", self.elapsed)


def save_json(data: dict, path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2, default=str)
    logging.getLogger(__name__).info("Saved → %s", path)


def load_json(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def format_decision(decision) -> str:
    """Pretty-print a FraudDecision object."""
    d = decision
    lines = [
        f"  Transaction  : {d.transaction_id}",
        f"  Fraud score  : {d.fraud_score:.4f}",
        f"  Decision     : {d.decision.upper()}",
        f"  Latency      : {d.latency_ms:.1f} ms",
        f"  Model scores :",
        *[f"    {k:<22} {v:.4f}" for k, v in d.model_scores.items()],
    ]
    if d.rule_triggered:
        lines.append(f"  Rules fired  :")
        for r in d.rule_reasons:
            lines.append(f"    ! {r}")
    if d.explanation:
        lines.append(f"  Top factors  :")
        for e in d.explanation:
            arrow = "↑ risk" if e.get("direction") == "risk" else "↓ safe"
            lines.append(f"    {e.get('feature','?'):<22} {arrow}  shap={e.get('shap_value',0):.4f}")
    return "\n".join(lines)
