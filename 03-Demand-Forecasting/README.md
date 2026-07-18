# Demand Forecasting

## Overview

The **Demand Forecasting** module predicts future product demand to align production planning, inventory, and supply-chain scheduling. It compares forecasts against actuals, tracks accuracy, and estimates the downstream planning uplift.

## Capabilities

- Historical demand trend analysis
- Forecast vs actual comparison with bias detection
- Forecast accuracy scoring per product
- Estimated inventory / planning benefit proxy
- Integration with the Executive Control Tower

## Data Model

| Field | Description |
|-------|-------------|
| `date` | Forecast period |
| `product_id` | Product / SKU identifier |
| `actual_demand` | Realized demand |
| `forecast_demand` | Model forecast |
| `accuracy_pct` | Derived forecast accuracy |

## Integration

Forecast accuracy and planning uplift are surfaced on the unified Executive Dashboard (`app.py` at the repository root), enabling leadership to assess planning performance alongside reliability and quality.

## Roadmap

- Time-series models (ARIMA / Prophet / LSTM) for multi-horizon forecasting
- External signal integration (promotions, seasonality, macro indicators)
- Automated safety-stock and reorder-point recommendations
