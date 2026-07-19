"""Feature engineering + preprocessing shared by training and the live API.

Keeping the feature pipeline in ONE place guarantees that the model is
trained and served on an identical schema — the original repository's
biggest bug was that ``train_model.py`` and ``app.py`` disagreed on column
names, so ``model.pkl`` could never be used in production.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# The exact feature set used by the model. Order matters.
NUMERIC_COLS: List[str] = [
    "operating_hours_per_day",
    "days_since_maintenance",
    "temperature_c",
    "vibration_mm_s",
    "pressure_psi",
    "current_a",
    "humidity_pct",
    "line_speed_units_min",
    "defect_rate_pct",
    "energy_spike_flag",
]

CATEGORICAL_COLS: List[str] = [
    "machine_type",
    "production_line",
    "shift",
]

FEATURE_COLUMNS: List[str] = NUMERIC_COLS + CATEGORICAL_COLS
TARGET: str = "failure_next_7d"


def build_preprocessor() -> ColumnTransformer:
    """Return a fresh preprocessing ColumnTransformer (fit on training data)."""
    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, NUMERIC_COLS),
            ("cat", categorical_pipe, CATEGORICAL_COLS),
        ],
        remainder="drop",
    )


def feature_row_from_telemetry(reading: Dict[str, Any]) -> Dict[str, Any]:
    """Convert a live telemetry dict into a model-feature row dict."""
    return {col: reading.get(col) for col in FEATURE_COLUMNS}


class ModelArtifact:
    """Wrapper bundling the fitted pipeline + metadata for serving."""

    def __init__(self, pipeline, metadata: Dict[str, Any]):
        self.pipeline = pipeline
        self.metadata = metadata

    def predict_proba(self, rows: List[Dict[str, Any]]) -> np.ndarray:
        df = pd.DataFrame(rows, columns=FEATURE_COLUMNS)
        return self.pipeline.predict_proba(df)

    def predict(self, rows: List[Dict[str, Any]]) -> np.ndarray:
        df = pd.DataFrame(rows, columns=FEATURE_COLUMNS)
        return self.pipeline.predict(df)


def load_model_artifact(path: str | Path = "models/model.joblib") -> ModelArtifact:
    """Load a trained ModelArtifact from disk."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Model artifact not found at {path}. Run `make train` first."
        )
    return joblib.load(path)


def predict_reading(
    artifact: ModelArtifact, reading: Dict[str, Any]
) -> Tuple[float, int]:
    """Return (failure_probability, predicted_label) for a single reading."""
    proba = artifact.predict_proba([feature_row_from_telemetry(reading)])[0]
    # positive class is index 1
    p_fail = float(proba[1]) if len(proba) > 1 else float(proba[0])
    label = int(p_fail >= 0.5)
    return p_fail, label


def risk_level(p_fail: float) -> str:
    if p_fail >= 0.7:
        return "Critical"
    if p_fail >= 0.4:
        return "High"
    if p_fail >= 0.2:
        return "Medium"
    return "Low"


def save_metadata(path: str | Path, metadata: Dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(metadata, f, indent=2)


def load_metadata(path: str | Path = "models/metadata.json") -> Dict[str, Any]:
    path = Path(path)
    if not path.exists():
        return {}
    with open(path) as f:
        return json.load(f)
