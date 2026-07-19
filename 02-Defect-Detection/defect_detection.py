"""Defect Detection module — quality inspection analytics.

A lightweight computer-vision-style classifier that scores production-line
inspection records (cycle time, camera confidence, sensor deviations) for
the probability that a unit is defective.  Includes a live defect-rate
tracker used by the control-tower dashboard.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, asdict
from typing import List, Dict


@dataclass
class InspectionRecord:
    unit_id: str
    machine_id: str
    production_line: str
    cycle_time_s: float
    camera_confidence: float
    sensor_deviation: float
    temperature_c: float
    vibration_mm_s: float
    defect_rate_pct: float
    is_defective: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


def generate_inspection_dataset(n: int = 1200, seed: int = 7) -> List[dict]:
    """Generate a labeled inspection dataset for training."""
    rng = random.Random(seed)
    lines = ["Line A", "Line B", "Line C"]
    rows: List[dict] = []
    for i in range(n):
        line = rng.choice(lines)
        # stress factors that drive defects
        stressed = rng.random() < 0.25
        temp = rng.gauss(65, 8) + (12 if stressed else 0)
        vib = max(0.5, rng.gauss(3.5, 1.0) + (2.5 if stressed else 0))
        cyc = max(5.0, rng.gauss(30, 6) + (10 if stressed else 0))
        conf = max(0.3, min(1.0, rng.gauss(0.85, 0.08) - (0.2 if stressed else 0)))
        dev = abs(rng.gauss(0, 1)) + (1.5 if stressed else 0)
        defect_rate = min(30.0, max(0.5, rng.gauss(5, 2) + (10 if stressed else 0)))
        # defect probability rises strongly with stress signals
        p = 0.02 + 0.9 * (1 - conf) + 0.12 * dev + 0.04 * (vib - 3) + 0.006 * (temp - 65)
        p = min(0.97, max(0.01, p))
        defective = 1 if rng.random() < p else 0
        rows.append(
            InspectionRecord(
                unit_id=f"U-{i+1:05d}",
                machine_id=f"M-{rng.randint(1,12):03d}",
                production_line=line,
                cycle_time_s=round(cyc, 2),
                camera_confidence=round(conf, 3),
                sensor_deviation=round(dev, 3),
                temperature_c=round(temp, 2),
                vibration_mm_s=round(vib, 2),
                defect_rate_pct=round(defect_rate, 2),
                is_defective=defective,
            ).to_dict()
        )
    return rows


def train_defect_model(csv_path: str | None = None):
    """Train and return a defect classifier pipeline + metrics dict."""
    import sys
    from pathlib import Path

    ROOT = Path(__file__).resolve().parent.parent
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

    import pandas as pd
    from sklearn.ensemble import GradientBoostingClassifier
    from sklearn.metrics import classification_report, roc_auc_score
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    if csv_path and Path(csv_path).exists():
        df = pd.read_csv(csv_path)
    else:
        df = pd.DataFrame(generate_inspection_dataset(1500))

    feats = [
        "cycle_time_s", "camera_confidence", "sensor_deviation",
        "temperature_c", "vibration_mm_s", "defect_rate_pct",
    ]
    X = df[feats]
    y = df["is_defective"].astype(int)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=7, stratify=y)
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", GradientBoostingClassifier(n_estimators=150, learning_rate=0.05, max_depth=3, random_state=7)),
    ])
    pipe.fit(X_tr, y_tr)
    proba = pipe.predict_proba(X_te)[:, 1]
    preds = (proba >= 0.5).astype(int)
    rep = classification_report(y_te, preds, output_dict=True)
    metrics = {
        "auc": round(roc_auc_score(y_te, proba), 4),
        "precision": round(rep["1"]["precision"], 4),
        "recall": round(rep["1"]["recall"], 4),
        "f1": round(rep["1"]["f1-score"], 4),
        "feature_columns": feats,
        "model_type": "GradientBoostingClassifier",
    }
    return pipe, metrics


if __name__ == "__main__":  # pragma: no cover
    import json
    rows = generate_inspection_dataset(1500)
    import pandas as pd
    df = pd.DataFrame(rows)
    df.to_csv("defect_inspection_data.csv", index=False)
    print("Defect rate:", round(df["is_defective"].mean(), 3))
    _, m = train_defect_model()
    print(json.dumps(m, indent=2))
