"""Tests for the shared feature pipeline + model artifact."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd

from models.features import (
    FEATURE_COLUMNS,
    TARGET,
    build_preprocessor,
    feature_row_from_telemetry,
    load_model_artifact,
    predict_reading,
    risk_level,
)
from sensors.iot_simulator import FactorySimulator


def test_feature_columns_complete():
    assert "temperature_c" in FEATURE_COLUMNS
    assert "vibration_mm_s" in FEATURE_COLUMNS
    assert "machine_type" in FEATURE_COLUMNS
    assert TARGET == "failure_next_7d"


def test_preprocessor_fits():
    from sensors.iot_simulator import generate_historical_dataset

    df = pd.DataFrame(generate_historical_dataset(200))
    pre = build_preprocessor()
    pre.fit(df[FEATURE_COLUMNS])
    out = pre.transform(df[FEATURE_COLUMNS])
    assert out.shape[0] == 200


def test_feature_row_from_telemetry():
    sim = FactorySimulator(n_machines=2)
    reading = sim.sample()[0].to_dict()
    row = feature_row_from_telemetry(reading)
    for col in FEATURE_COLUMNS:
        assert col in row


def test_risk_level_thresholds():
    assert risk_level(0.9) == "Critical"
    assert risk_level(0.5) == "High"
    assert risk_level(0.3) == "Medium"
    assert risk_level(0.1) == "Low"


def test_model_artifact_loads_and_predicts():
    artifact = load_model_artifact(ROOT / "models" / "model.joblib")
    sim = FactorySimulator(n_machines=3, fault_machine_ids=["M-001"])
    # warm up degradation so faulted machine ramps
    for _ in range(5):
        readings = [r.to_dict() for r in sim.sample()]
    p_fail, label = predict_reading(artifact, readings[0])
    assert 0.0 <= p_fail <= 1.0
    assert label in (0, 1)
