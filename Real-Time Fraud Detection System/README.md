# Real-Time Fraud Detection System

A production-ready fraud detection system with three ML models, a rule engine, and a weighted ensemble decision layer.

## Components

- **Isolation Forest** — unsupervised anomaly detection on feature space
- **XGBoost Classifier** — supervised fraud scoring with SHAP explainability  
- **Autoencoder** — deep learning reconstruction-error anomaly detection
- **Rule Engine** — deterministic hard-block rules (velocity, amount, geo)
- **Decision Layer** — weighted ensemble vote with configurable thresholds
- **Evaluator** — AUC-ROC, Precision-Recall, F1, confusion matrix, latency

## Project Structure

```
fraud_detection/
├── README.md
├── requirements.txt
├── config.py                    # All hyperparameters and thresholds
├── data/
│   ├── data_generator.py        # Synthetic fraud dataset generator
│   └── feature_engineering.py  # Velocity, behavioral, geo features
├── models/
│   ├── isolation_forest.py      # Anomaly detector
│   ├── xgboost_model.py         # Supervised classifier + SHAP
│   ├── autoencoder.py           # Reconstruction-error model
│   └── ensemble.py              # Weighted decision layer
├── rules/
│   └── rule_engine.py           # Hard-block rule engine
├── evaluation/
│   └── metrics.py               # Full evaluation suite
├── utils/
│   └── helpers.py               # Logging, timing, serialization
├── train.py                     # Training pipeline CLI
├── predict.py                   # Real-time inference CLI
└── demo.py                      # End-to-end demo
```

## Quick Start

```bash
pip install -r requirements.txt
python demo.py
```

## Training on Custom Data

```bash
python train.py --data path/to/transactions.csv --label is_fraud
```

## Real-Time Inference

```python
from models.ensemble import FraudDetector

detector = FraudDetector.load("saved_models/detector.pkl")
result = detector.predict(transaction_dict)
print(result)  # {"decision": "block", "fraud_score": 0.94, "reasons": [...]}
```
