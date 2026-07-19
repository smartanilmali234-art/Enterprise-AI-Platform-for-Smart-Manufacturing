# 01 — Predictive Maintenance (Real-Time Failure Prediction)

Predicts the probability that a machine will fail within the next 7 days,
using live shop-floor telemetry. This is the core reliability module of the
real-time Control Tower.

## What it does

- Generates a realistic, labelled historical dataset from the IoT simulator
  (`sensors/iot_simulator.py`) with a learnable failure target.
- Trains a **GradientBoostingClassifier** through a shared preprocessing
  pipeline (`models/features.py`) so train/serve schemas always match.
- Evaluates with ROC-AUC, precision, recall, F1, and a confusion matrix.
- Persists `models/model.joblib` + `models/metadata.json`, consumed live by
  the FastAPI service and the Streamlit dashboard.

## Run

```bash
make train
# or
python 01-Predictive-Maintenance/train_model.py
```

## Latest metrics

| Metric    | Value |
|-----------|-------|
| ROC-AUC   | 0.94  |
| Precision | 0.87  |
| Recall    | 0.92  |
| F1        | 0.90  |
| Rows      | 2,500 |

## Features (13)

Numeric: `operating_hours_per_day, days_since_maintenance, temperature_c,
vibration_mm_s, pressure_psi, current_a, humidity_pct, line_speed_units_min,
defect_rate_pct, energy_spike_flag`

Categorical: `machine_type, production_line, shift`

Target: `failure_next_7d`

> **Note:** The original `train_model.py` was broken — it trained on 4
> imaginary columns that did not match the CSV, so the model could never be
> loaded. This version is fixed and uses the real schema end-to-end.
