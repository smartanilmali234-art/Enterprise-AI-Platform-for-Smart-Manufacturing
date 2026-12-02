"""Train and evaluate the sample predictive-maintenance classifier.

The bundled dataset is synthetic. Metrics from this script are illustrative and
must not be used to make maintenance or safety decisions.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split


HERE = Path(__file__).resolve().parent
DEFAULT_DATA = HERE / "sample_predictive_maintenance_data.csv"
DEFAULT_MODEL = HERE / "model.joblib"
DEFAULT_METRICS = HERE / "metrics.json"
FEATURES = ["temperature", "pressure", "vibration", "humidity"]
TARGET = "failure"


def train(data_path: Path, model_path: Path, metrics_path: Path) -> dict:
    df = pd.read_csv(data_path)
    missing = sorted(set(FEATURES + [TARGET]) - set(df.columns))
    if missing:
        raise ValueError(f"Dataset is missing required columns: {', '.join(missing)}")
    if df.empty:
        raise ValueError("Dataset is empty")

    X = df[FEATURES].apply(pd.to_numeric, errors="coerce")
    y = pd.to_numeric(df[TARGET], errors="coerce")
    valid = X.notna().all(axis=1) & y.isin([0, 1])
    X, y = X.loc[valid], y.loc[valid].astype(int)
    if y.nunique() != 2 or y.value_counts().min() < 2:
        raise ValueError("Need at least two examples of each failure class")

    # Stratify to preserve the class balance in this small demo dataset.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    model = RandomForestClassifier(
        n_estimators=300,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    probabilities = model.predict_proba(X_test)[:, list(model.classes_).index(1)]
    predictions = (probabilities >= 0.5).astype(int)
    matrix = confusion_matrix(y_test, predictions, labels=[0, 1])

    metrics = {
        "dataset": data_path.name,
        "dataset_type": "synthetic demonstration data",
        "target_definition": "failure label in the supplied sample dataset; no prediction horizon is established",
        "feature_columns": FEATURES,
        "rows_used": int(len(X)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "positive_rate": float(y.mean()),
        "threshold": 0.5,
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1": float(f1_score(y_test, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "average_precision": float(average_precision_score(y_test, probabilities)),
        "confusion_matrix_labels_0_1": matrix.tolist(),
        "warning": "Illustrative holdout metrics only. Not validated for plant use or safety decisions.",
    }

    model_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "features": FEATURES, "threshold": 0.5}, model_path)
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="Input CSV")
    parser.add_argument("--model-out", type=Path, default=DEFAULT_MODEL, help="Output model file")
    parser.add_argument("--metrics-out", type=Path, default=DEFAULT_METRICS, help="Output metrics JSON")
    args = parser.parse_args()

    metrics = train(args.data, args.model_out, args.metrics_out)
    print(json.dumps(metrics, indent=2))
    print(f"Model saved to {args.model_out}")


if __name__ == "__main__":
    main()
