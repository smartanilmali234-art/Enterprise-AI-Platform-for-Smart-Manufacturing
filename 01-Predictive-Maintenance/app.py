"""Predictive Maintenance — standalone Streamlit view.

A focused, single-module view of the predictive-maintenance model. The full
live Control Tower lives in the repository root ``app.py``; this file is kept
so the module can be explored on its own.

Run:
    streamlit run 01-Predictive-Maintenance/app.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.features import load_model_artifact, predict_reading, risk_level
from sensors.iot_simulator import FactorySimulator

st.set_page_config(page_title="Predictive Maintenance", page_icon="🔧", layout="wide")
st.title("🔧 Predictive Maintenance — Failure Prediction")

# Load model
try:
    model = load_model_artifact(ROOT / "models" / "model.joblib")
    st.success("Model loaded — live inference active")
except FileNotFoundError:
    st.error("Model not found. Run `python 01-Predictive-Maintenance/train_model.py` first.")
    st.stop()

# Generate a live fleet sample
n = st.sidebar.slider("Machines", 4, 20, 12)
inject = st.sidebar.multiselect("Inject faults into", [f"M-{i:03d}" for i in range(1, n + 1)])
sim = FactorySimulator(n_machines=n, seed=42, fault_machine_ids=list(inject))

if st.button("▶️ Run live prediction", type="primary"):
    readings = [r.to_dict() for r in sim.sample()]
    rows = []
    for r in readings:
        p, _ = predict_reading(model, r)
        rows.append({
            "machine_id": r["machine_id"],
            "machine_type": r["machine_type"],
            "production_line": r["production_line"],
            "health_state": r["health_state"],
            "temperature_c": r["temperature_c"],
            "vibration_mm_s": r["vibration_mm_s"],
            "pressure_psi": r["pressure_psi"],
            "failure_probability": round(p, 4),
            "risk_level": risk_level(p),
        })
    df = pd.DataFrame(rows)
    st.dataframe(df, use_container_width=True, hide_index=True)

    st.subheader("Failure Probability Distribution")
    st.bar_chart(df.set_index("machine_id")["failure_probability"])

    st.subheader("Risk Level Counts")
    st.bar_chart(df["risk_level"].value_counts())

# Show stored model metrics
meta_path = ROOT / "models" / "metadata.json"
if meta_path.exists():
    st.divider()
    st.subheader("Model Metrics")
    meta = json.load(open(meta_path))
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("ROC-AUC", meta.get("auc"))
    c2.metric("Precision", meta.get("precision"))
    c3.metric("Recall", meta.get("recall"))
    c4.metric("F1", meta.get("f1"))
