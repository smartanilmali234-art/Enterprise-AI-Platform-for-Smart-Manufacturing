"""Small Streamlit inference demo for the synthetic maintenance dataset."""

from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


HERE = Path(__file__).resolve().parent
DATA_PATH = HERE / "sample_predictive_maintenance_data.csv"
MODEL_PATH = HERE / "model.joblib"

st.set_page_config(page_title="Predictive Maintenance Demo", page_icon="🏭", layout="wide")
st.title("Predictive Maintenance Demo")
st.warning(
    "Demonstration only: this bundled dataset is synthetic and the model is not "
    "validated for real equipment, maintenance decisions, or safety use."
)

if not MODEL_PATH.exists():
    st.info("Train the demo model first: `python train_model.py` from this folder.")
    st.stop()

bundle = joblib.load(MODEL_PATH)
model = bundle["model"]
features = bundle["features"]
threshold = float(bundle.get("threshold", 0.5))
df = pd.read_csv(DATA_PATH)
missing = sorted(set(features) - set(df.columns))
if missing:
    st.error(f"Sample data is missing model inputs: {', '.join(missing)}")
    st.stop()

st.caption(f"Model inputs: {', '.join(features)} · demo decision threshold: {threshold:.2f}")
st.dataframe(df.head(20), use_container_width=True, hide_index=True)

if st.button("Score sample rows", type="primary"):
    probabilities = model.predict_proba(df[features])[:, list(model.classes_).index(1)]
    results = df.copy()
    results["failure_probability"] = probabilities.round(4)
    results["risk_band_demo"] = pd.cut(
        results["failure_probability"],
        bins=[-0.001, 0.3, 0.6, 1.0],
        labels=["Lower", "Moderate", "Higher"],
    ).astype(str)
    st.subheader("Illustrative model output")
    st.dataframe(results.sort_values("failure_probability", ascending=False), use_container_width=True, hide_index=True)
    st.bar_chart(results["failure_probability"])
