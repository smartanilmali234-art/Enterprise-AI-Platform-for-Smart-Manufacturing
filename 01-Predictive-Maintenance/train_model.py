"""Train the predictive-maintenance failure model on the REAL schema.

This replaces the original ``train_model.py`` which trained on 4 imaginary
columns (``temperature, pressure, vibration, humidity``) that did not match
the CSV (which uses ``temperature_c, pressure_psi, vibration_mm_s`` and a
target called ``failure_next_7d``).  That mismatch meant the trained
``model.pkl`` could never be loaded and used by ``app.py``.

This version:
  * generates a realistic, balanced historical dataset from the IoT
    simulator (or loads an existing CSV),
  * engineers the proper feature set via a shared preprocessing pipeline,
  * trains a calibrated gradient-boosting classifier,
  * evaluates with ROC-AUC / precision / recall / F1 + a confusion matrix,
  * persists a single ``model.joblib`` artifact + ``metadata.json`` that the
    live API and dashboard consume.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

# allow `python 01-Predictive-Maintenance/train_model.py` from repo root
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from models.features import (
    CATEGORICAL_COLS,
    FEATURE_COLUMNS,
    NUMERIC_COLS,
    TARGET,
    build_preprocessor,
    save_metadata,
)
from sensors.iot_simulator import generate_historical_dataset

HERE = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "model.joblib"
METADATA_PATH = ROOT / "models" / "metadata.json"
CSV_PATH = HERE / "sample_predictive_maintenance_data.csv"


def load_dataset() -> pd.DataFrame:
    """Load historical data from CSV if present, else generate it."""
    if CSV_PATH.exists():
        df = pd.read_csv(CSV_PATH)
        # normalise legacy column names if the old CSV is used
        rename = {
            "temperature": "temperature_c",
            "pressure": "pressure_psi",
            "vibration": "vibration_mm_s",
            "humidity": "humidity_pct",
            "failure": "failure_next_7d",
        }
        df = df.rename(columns={k: v for k, v in rename.items() if k in df.columns})
    else:
        rows = generate_historical_dataset(n_rows=1500, seed=42)
        df = pd.DataFrame(rows)

    # ensure required columns exist
    missing = [c for c in FEATURE_COLUMNS + [TARGET] if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset missing required columns: {missing}")
    return df


def main() -> dict:
    print("=" * 60)
    print("Training Predictive Maintenance Model (real-time schema)")
    print("=" * 60)

    df = load_dataset()
    print(f"Dataset shape: {df.shape}")
    print(f"Target distribution:\n{df[TARGET].value_counts(normalize=True)}\n")

    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET].astype(int).copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    preprocessor = build_preprocessor()
    clf = GradientBoostingClassifier(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=3,
        random_state=42,
    )
    pipeline = Pipeline(steps=[("prep", preprocessor), ("clf", clf)])

    print("Fitting pipeline...")
    pipeline.fit(X_train, y_train)

    proba = pipeline.predict_proba(X_test)[:, 1]
    preds = (proba >= 0.5).astype(int)

    auc = roc_auc_score(y_test, proba)
    acc = accuracy_score(y_test, preds)
    report = classification_report(y_test, preds, output_dict=True)
    cm = confusion_matrix(y_test, preds).tolist()

    metrics = {
        "auc": round(auc, 4),
        "accuracy": round(acc, 4),
        "precision": round(report["1"]["precision"], 4),
        "recall": round(report["1"]["recall"], 4),
        "f1": round(report["1"]["f1-score"], 4),
        "support_pos": int(report["1"]["support"]),
        "support_neg": int(report["0"]["support"]),
        "confusion_matrix": cm,
        "n_rows": int(len(df)),
        "feature_columns": FEATURE_COLUMNS,
        "numeric_cols": NUMERIC_COLS,
        "categorical_cols": CATEGORICAL_COLS,
        "target": TARGET,
        "model_type": "GradientBoostingClassifier",
    }

    print("\n--- Evaluation ---")
    print(f"ROC-AUC   : {metrics['auc']}")
    print(f"Accuracy  : {metrics['accuracy']}")
    print(f"Precision : {metrics['precision']}")
    print(f"Recall    : {metrics['recall']}")
    print(f"F1        : {metrics['f1']}")
    print(f"Confusion : {cm}")

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    # save the pipeline wrapped in a ModelArtifact
    from models.features import ModelArtifact

    artifact = ModelArtifact(pipeline=pipeline, metadata=metrics)
    import joblib

    joblib.dump(artifact, MODEL_PATH)
    save_metadata(METADATA_PATH, metrics)
    print(f"\nSaved model artifact -> {MODEL_PATH}")
    print(f"Saved metadata       -> {METADATA_PATH}")

    # also persist a metrics.json next to the training script for reference
    with open(HERE / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    return metrics


if __name__ == "__main__":
    main()
