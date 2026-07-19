# 03 — Demand Forecasting (Production Planning)

Time-series demand forecasting module that predicts future product demand
to optimise inventory, supply-chain and production scheduling.

## What it does

- Generates a realistic multi-product daily demand series with **trend +
  weekly seasonality + yearly seasonality + promo lifts + noise**.
- Engineers lag/rolling features (`lag_1`, `lag_7`, `roll_mean_7`,
  `roll_std_7`) and encodes product/line categoricals.
- Trains a **GradientBoostingRegressor** with a time-aware 80/20 split.
- Reports **MAE, MAPE, R² and bias** (forecast-accuracy + bias detection).
- Provides `forecast_next_days()` for rolling multi-step horizons used by
  the control tower.

## Run

```bash
python 03-Demand-Forecasting/demand_forecasting.py
```

## Latest metrics

| Metric   | Value   |
|----------|---------|
| MAE      | ~142    |
| MAPE     | ~9.25%  |
| R²       | ~0.61   |
| Bias     | ~-130   |

## Features

`day_index, day_of_week, month, promo_flag, lag_1, lag_7,
roll_mean_7, roll_std_7, product, production_line`
