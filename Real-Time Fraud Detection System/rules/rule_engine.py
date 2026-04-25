"""
rules/rule_engine.py — Deterministic hard-block rule engine.

Rules fire independently. Each rule returns a RuleResult with:
  - triggered  : bool
  - rule_name  : str
  - reason     : human-readable explanation
  - severity   : "block" | "review" | "flag"

The engine aggregates all triggered rules and returns the highest severity outcome.
"""

import logging
from dataclasses import dataclass, field
from typing import Optional

import pandas as pd

from config import RULE_CONFIG

logger = logging.getLogger(__name__)

SEVERITY_ORDER = {"block": 3, "review": 2, "flag": 1, "pass": 0}


@dataclass
class RuleResult:
    triggered: bool
    rule_name: str
    reason: str
    severity: str = "pass"      # "block" | "review" | "flag" | "pass"


@dataclass
class EngineDecision:
    action: str                  # "block" | "review" | "flag" | "pass"
    triggered_rules: list[RuleResult] = field(default_factory=list)
    block_reason: Optional[str] = None


class RuleEngine:
    """
    Deterministic rule engine for hard fraud blocks.

    Designed to run BEFORE the ML models — a rule block overrides any ML score.
    """

    def __init__(self, config: dict = None):
        self.cfg = config or RULE_CONFIG
        self._rules = [
            self._rule_max_amount,
            self._rule_velocity_count,
            self._rule_velocity_amount,
            self._rule_blocked_country,
            self._rule_night_large_tx,
            self._rule_new_account_large_tx,
        ]

    def evaluate(self, tx: dict) -> EngineDecision:
        """
        Evaluate all rules against a single transaction dict.
        Returns an EngineDecision with the overall action.
        """
        triggered = []
        for rule_fn in self._rules:
            result = rule_fn(tx)
            if result.triggered:
                triggered.append(result)

        if not triggered:
            return EngineDecision(action="pass")

        # Highest severity wins
        worst = max(triggered, key=lambda r: SEVERITY_ORDER[r.severity])
        return EngineDecision(
            action=worst.severity,
            triggered_rules=triggered,
            block_reason=worst.reason,
        )

    def evaluate_batch(self, df: pd.DataFrame) -> list[EngineDecision]:
        """Evaluate rules on every row of a DataFrame."""
        return [self.evaluate(row.to_dict()) for _, row in df.iterrows()]

    # ── Individual rules ───────────────────────────────────────────────────────

    def _rule_max_amount(self, tx: dict) -> RuleResult:
        limit = self.cfg["max_amount_single_tx"]
        amount = float(tx.get("amount", 0))
        if amount > limit:
            return RuleResult(
                triggered=True,
                rule_name="max_amount_single_tx",
                reason=f"Amount ${amount:.2f} exceeds single-tx limit ${limit}",
                severity="block",
            )
        return RuleResult(triggered=False, rule_name="max_amount_single_tx", reason="")

    def _rule_velocity_count(self, tx: dict) -> RuleResult:
        limit = self.cfg["max_tx_count_1h"]
        count = int(tx.get("tx_count_1h", 0))
        if count >= limit:
            return RuleResult(
                triggered=True,
                rule_name="velocity_count_1h",
                reason=f"{count} transactions in 1h (limit {limit})",
                severity="block",
            )
        if count >= limit // 2:
            return RuleResult(
                triggered=True,
                rule_name="velocity_count_1h_warn",
                reason=f"{count} transactions in 1h (warning)",
                severity="review",
            )
        return RuleResult(triggered=False, rule_name="velocity_count_1h", reason="")

    def _rule_velocity_amount(self, tx: dict) -> RuleResult:
        limit = self.cfg["max_amount_sum_1h"]
        total = float(tx.get("amount_sum_1h", 0)) + float(tx.get("amount", 0))
        if total > limit:
            return RuleResult(
                triggered=True,
                rule_name="velocity_amount_1h",
                reason=f"${total:.2f} spent in 1h (limit ${limit})",
                severity="block",
            )
        return RuleResult(triggered=False, rule_name="velocity_amount_1h", reason="")

    def _rule_blocked_country(self, tx: dict) -> RuleResult:
        country = tx.get("country", "")
        if country in self.cfg["blocked_countries"]:
            return RuleResult(
                triggered=True,
                rule_name="blocked_country",
                reason=f"Transaction from sanctioned country: {country}",
                severity="block",
            )
        return RuleResult(triggered=False, rule_name="blocked_country", reason="")

    def _rule_night_large_tx(self, tx: dict) -> RuleResult:
        hour = int(tx.get("hour_of_day", tx.get("timestamp", {}).get("hour", 12)
                          if hasattr(tx.get("timestamp"), "hour") else 12))
        amount = float(tx.get("amount", 0))
        threshold = self.cfg["night_amount_threshold"]
        if hour in self.cfg["night_hours"] and amount > threshold:
            return RuleResult(
                triggered=True,
                rule_name="night_large_tx",
                reason=f"Large tx (${amount:.2f}) at {hour:02d}:00 (night hours)",
                severity="review",
            )
        return RuleResult(triggered=False, rule_name="night_large_tx", reason="")

    def _rule_new_account_large_tx(self, tx: dict) -> RuleResult:
        age_days = int(tx.get("days_since_first_tx", 999))
        amount = float(tx.get("amount", 0))
        min_age = self.cfg["min_account_age_days_for_large_tx"]
        large_thresh = self.cfg["large_tx_threshold"]
        if age_days < min_age and amount > large_thresh:
            return RuleResult(
                triggered=True,
                rule_name="new_account_large_tx",
                reason=f"New account ({age_days}d old) attempting ${amount:.2f}",
                severity="review",
            )
        return RuleResult(triggered=False, rule_name="new_account_large_tx", reason="")
