"""Tests for the Defect Detection + Demand Forecasting modules."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# import modules whose names start with digits via importlib
from importlib.util import spec_from_file_location, module_from_spec


def _load(name, relpath):
    spec = spec_from_file_location(name, ROOT / relpath)
    mod = module_from_spec(spec)
    # register BEFORE exec so dataclass annotation resolution works
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_defect_dataset_generation():
    dd = _load("dd", "02-Defect-Detection/defect_detection.py")
    rows = dd.generate_inspection_dataset(200, seed=3)
    assert len(rows) == 200
    assert "is_defective" in rows[0]
    labels = {r["is_defective"] for r in rows}
    assert labels.issubset({0, 1})


def test_defect_model_trains():
    dd = _load("dd", "02-Defect-Detection/defect_detection.py")
    _, metrics = dd.train_defect_model()
    assert metrics["auc"] > 0.6
    assert "feature_columns" in metrics


def test_demand_series_generation():
    dfm = _load("dfm", "03-Demand-Forecasting/demand_forecasting.py")
    rows = dfm.generate_demand_series(60, seed=5)
    assert len(rows) == 60 * len(dfm.PRODUCTS)
    assert "demand" in rows[0]
    assert all(r["demand"] > 0 for r in rows)


def test_demand_model_trains():
    dfm = _load("dfm", "03-Demand-Forecasting/demand_forecasting.py")
    _, metrics = dfm.train_forecast_model()
    assert metrics["mape_pct"] > 0
    assert "feature_columns" in metrics
