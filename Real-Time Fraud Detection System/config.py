"""
config.py — Central configuration for the Real-Time Fraud Detection System.
"""

# ── Data ──────────────────────────────────────────────────────────────────────
DATA_CONFIG = {
    "test_size": 0.2,
    "val_size": 0.1,
    "random_state": 42,
    "fraud_rate": 0.015,        # ~1.5% fraud in synthetic data
    "n_samples": 100_000,
}

# ── Feature Engineering ───────────────────────────────────────────────────────
FEATURE_CONFIG = {
    "velocity_windows": [1, 6, 24],    # hours
    "amount_log_transform": True,
    "geo_risk_countries": ["NG", "RO", "UA", "PK", "VN"],
    "high_risk_merchants": ["gambling", "crypto", "wire_transfer"],
    "numerical_features": [
        "amount", "amount_log", "hour_of_day", "day_of_week",
        "tx_count_1h", "tx_count_6h", "tx_count_24h",
        "amount_sum_1h", "amount_sum_24h",
        "days_since_first_tx", "unique_merchants_7d",
        "avg_amount_30d", "std_amount_30d",
        "amount_vs_avg_ratio", "time_since_last_tx",
    ],
    "categorical_features": [
        "card_type", "merchant_category", "entry_mode", "country_risk",
    ],
}

# ── Isolation Forest ──────────────────────────────────────────────────────────
ISO_FOREST_CONFIG = {
    "n_estimators": 200,
    "max_samples": "auto",
    "contamination": 0.015,
    "max_features": 1.0,
    "random_state": 42,
    "n_jobs": -1,
}

# ── XGBoost ───────────────────────────────────────────────────────────────────
XGBOOST_CONFIG = {
    "n_estimators": 500,
    "max_depth": 6,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "scale_pos_weight": 50,     # handles class imbalance
    "eval_metric": "aucpr",
    "early_stopping_rounds": 30,
    "random_state": 42,
    "n_jobs": -1,
    "tree_method": "hist",
}

# ── Autoencoder ───────────────────────────────────────────────────────────────
AUTOENCODER_CONFIG = {
    "hidden_dims": [64, 32, 16, 32, 64],  # encoder → bottleneck → decoder
    "bottleneck_dim": 8,
    "dropout": 0.2,
    "epochs": 50,
    "batch_size": 512,
    "learning_rate": 1e-3,
    "weight_decay": 1e-5,
    "anomaly_percentile": 95,   # threshold at Xth percentile of train errors
    "patience": 10,             # early stopping patience
}

# ── Rule Engine ───────────────────────────────────────────────────────────────
RULE_CONFIG = {
    "max_amount_single_tx": 10_000,
    "max_tx_count_1h": 10,
    "max_amount_sum_1h": 5_000,
    "blocked_countries": ["KP", "IR", "SY", "CU"],
    "min_account_age_days_for_large_tx": 30,
    "large_tx_threshold": 2_000,
    "night_hours": list(range(1, 5)),       # 1–4 AM
    "night_amount_threshold": 3_000,
}

# ── Ensemble / Decision Layer ─────────────────────────────────────────────────
ENSEMBLE_CONFIG = {
    # Weights for each model's fraud probability (must sum to 1)
    "weights": {
        "xgboost": 0.50,
        "isolation_forest": 0.25,
        "autoencoder": 0.25,
    },
    "block_threshold": 0.80,    # score ≥ this → block
    "review_threshold": 0.40,   # score ≥ this → manual review
    # Rule engine can override ensemble (hard-block regardless of score)
    "rule_engine_override": True,
}

# ── Evaluation ────────────────────────────────────────────────────────────────
EVAL_CONFIG = {
    "metrics": ["auc_roc", "auc_pr", "f1", "precision", "recall", "ks_statistic"],
    "cost_matrix": {
        "false_negative_cost": 500,   # missed fraud (average loss $)
        "false_positive_cost": 5,     # legitimate transaction declined
    },
}

# ── Paths ─────────────────────────────────────────────────────────────────────
PATHS = {
    "models_dir": "saved_models",
    "reports_dir": "reports",
    "logs_dir": "logs",
}
