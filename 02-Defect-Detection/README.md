# 02 — Defect Detection (Quality Inspection)

Real-time AI quality-control module that scores production-line inspection
records for the probability that a manufactured unit is defective.

## What it does

- Generates a realistic labelled inspection dataset (cycle time, camera
  confidence, sensor deviation, temperature, vibration, line defect rate).
- Trains a **GradientBoostingClassifier** to predict `is_defective`.
- Exposes `train_defect_model()` which returns a scikit-learn pipeline +
  metrics (AUC, precision, recall, F1).
- The control-tower dashboard consumes live inspection streams and shows
  per-line defect rate, defect probability, and quality KPIs.

## Run

```bash
python 02-Defect-Detection/defect_detection.py
```

## Latest metrics

| Metric    | Value |
|-----------|-------|
| ROC-AUC   | ~0.81 |
| Precision | ~0.80 |
| Recall    | ~0.57 |
| F1        | ~0.66 |

## Features

`cycle_time_s, camera_confidence, sensor_deviation, temperature_c,
vibration_mm_s, defect_rate_pct`
