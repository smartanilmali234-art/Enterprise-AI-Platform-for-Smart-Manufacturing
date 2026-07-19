"""Demand Forecasting module — time-series forecasting + accuracy tracking.

Generates a realistic multi-product demand time series (trend + weekly
seasonality + noise + promo lifts), trains a gradient-boosting regressor
with lag/rolling features, and reports forecast accuracy (MAPE / MAE / R2)
plus bias detection used by the control tower.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, asdict
from typing import List, Tuple, Dict


PRODUCTS = ["Widget-A", "Widget-B", "Widget-C", "Gadget-X", "Gadget-Y"]
LINES = ["Line A", "Line B", "Line C"]


def generate_demand_series(n_days: int = 365, seed: int = 11) -> List[dict]:
    """Generate a daily demand time series across products."""
    rng = random.Random(seed)
    start = 1  # day index
    rows: List[dict] = []
    base_demand = {p: rng.randint(400, 1200) for p in PRODUCTS}
    trend = {p: rng.uniform(0.2, 1.1) for p in PRODUCTS}
    for d in range(start, start + n_days):
        for p in PRODUCTS:
            dow = d % 7
            weekly = 1.0 + 0.25 * math.sin(2 * math.pi * dow / 7)
            yearly = 1.0 + 0.15 * math.sin(2 * math.pi * d / 365)
            promo = 1.3 if (rng.random() < 0.05) else 1.0
            noise = rng.gauss(0, 0.05)
            demand = base_demand[p] * (1 + trend[p] * d / n_days) * weekly * yearly * promo * (1 + noise)
            demand = max(50, int(demand))
            rows.append({
                "date": f"2025-{((d-1)//30)%12+1:02d}-{(d-1)%28+1:02d}",
                "day_index": d,
                "product": p,
                "production_line": rng.choice(LINES),
                "demand": demand,
                "day_of_week": dow,
                "month": ((d - 1) // 30) % 12 + 1,
                "promo_flag": 1 if promo > 1 else 0,
            })
    return rows


def _add_features(df):
    import pandas as pd
    df = df.sort_values(["product", "day_index"]).copy()
    g = df.groupby("product")["demand"]
    df["lag_1"] = g.shift(1)
    df["lag_7"] = g.shift(7)
    df["roll_mean_7"] = g.shift(1).rolling(7).mean().reset_index(level=0, drop=True)
    df["roll_std_7"] = g.shift(1).rolling(7).std().reset_index(level=0, drop=True)
    df = df.dropna()
    return df


def train_forecast_model(csv_path: str | None = None):
    """Train a demand-forecast regressor and return (pipeline, metrics)."""
    import sys
    from pathlib import Path

    ROOT = Path(__file__).resolve().parent.parent
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

    import numpy as np
    import pandas as pd
    from sklearn.ensemble import GradientBoostingRegressor
    from sklearn.metrics import mean_absolute_error, r2_score
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder
    from sklearn.compose import ColumnTransformer

    if csv_path and Path(csv_path).exists():
        df = pd.read_csv(csv_path)
    else:
        df = pd.DataFrame(generate_demand_series(365))

    df = _add_features(df)

    cat_cols = ["product", "production_line"]
    num_cols = ["day_index", "day_of_week", "month", "promo_flag",
                "lag_1", "lag_7", "roll_mean_7", "roll_std_7"]
    feats = num_cols + cat_cols

    X = df[feats]
    y = df["demand"]

    # time-aware split: last 20% as test
    split_idx = int(len(df) * 0.8)
    X_tr, X_te = X.iloc[:split_idx], X.iloc[split_idx:]
    y_tr, y_te = y.iloc[:split_idx], y.iloc[split_idx:]

    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ("num", "passthrough", num_cols),
    ])
    pipe = Pipeline([
        ("pre", pre),
        ("reg", GradientBoostingRegressor(n_estimators=200, learning_rate=0.05, max_depth=3, random_state=11)),
    ])
    pipe.fit(X_tr, y_tr)
    preds = pipe.predict(X_te)
    mae = mean_absolute_error(y_te, preds)
    r2 = r2_score(y_te, preds)
    mape = float(np.mean(np.abs((y_te - preds) / y_te)) * 100)
    bias = float(np.mean(preds - y_te))
    metrics = {
        "mae": round(mae, 2),
        "mape_pct": round(mape, 2),
        "r2": round(r2, 4),
        "bias": round(bias, 2),
        "feature_columns": feats,
        "model_type": "GradientBoostingRegressor",
    }
    return pipe, metrics


def forecast_next_days(pipe, product: str, last_row: dict, horizon: int = 14) -> List[dict]:
    """Rolling multi-step forecast for a product given its last known row."""
    import pandas as pd
    history = [last_row]
    out: List[dict] = []
    last_day = last_row["day_index"]
    # need a 7-window of past demands for rolling features
    recent = [last_row["demand"]] * 7
    for h in range(1, horizon + 1):
        day = last_day + h
        row = {
            "product": product,
            "production_line": last_row.get("production_line", "Line A"),
            "day_index": day,
            "day_of_week": day % 7,
            "month": ((day - 1) // 30) % 12 + 1,
            "promo_flag": 0,
            "lag_1": recent[-1],
            "lag_7": recent[-7] if len(recent) >= 7 else recent[-1],
            "roll_mean_7": sum(recent[-7:]) / min(7, len(recent)),
            "roll_std_7": float(pd.Series(recent[-7:]).std() if len(recent) >= 2 else 0.0),
        }
        X = pd.DataFrame([row])[[
            "day_index", "day_of_week", "month", "promo_flag",
            "lag_1", "lag_7", "roll_mean_7", "roll_std_7",
            "product", "production_line",
        ]]
        pred = float(pipe.predict(X)[0])
        out.append({"day_index": day, "product": product, "forecast": round(pred, 0)})
        recent.append(pred)
    return out


if __name__ == "__main__":  # pragma: no cover
    import json
    rows = generate_demand_series(365)
    import pandas as pd
    df = pd.DataFrame(rows)
    df.to_csv("demand_history.csv", index=False)
    _, m = train_forecast_model()
    print(json.dumps(m, indent=2))
