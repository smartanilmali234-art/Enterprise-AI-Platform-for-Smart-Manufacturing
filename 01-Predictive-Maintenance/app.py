"""
Predictive Maintenance Dashboard
================================
Premium industrial-styled predictive maintenance analytics for the
Enterprise AI Platform for Smart Manufacturing.
"""

import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import matplotlib

matplotlib.use("Agg")

try:
    import plotly.express as px
    import plotly.graph_objects as go
    PLOTLY = True
except Exception:
    PLOTLY = False

st.set_page_config(page_title="Predictive Maintenance | Smart Manufacturing", page_icon="⚙️", layout="wide")

# ----------------------------------------------------------------------
# Premium industrial design system
# ----------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;600;700&display=swap');
    :root {
        --bg-base: #060b14; --panel: rgba(18,28,44,0.85); --border: rgba(96,130,182,0.18);
        --border-strong: rgba(96,130,182,0.32); --text: #e8f0ff; --text-soft: #9fb3cf;
        --text-muted: #6b7f9a; --accent: #3b82f6; --accent-2: #22d3ee;
        --good: #34d399; --warn: #fbbf24; --bad: #f87171; --violet: #a78bfa;
    }
    html, body, [class*="css"] { font-family: 'Inter', system-ui, sans-serif !important; }
    html, body {
        background: radial-gradient(1000px 600px at 12% -8%, rgba(59,130,246,0.10), transparent 55%),
            radial-gradient(800px 600px at 92% 0%, rgba(34,211,238,0.08), transparent 50%),
            linear-gradient(180deg, #0a1322, #060b14); color: var(--text); background-attachment: fixed;
    }
    .stApp { background: transparent; }
    header[data-testid="stHeader"] { background: rgba(6,11,20,0.6); backdrop-filter: blur(10px); }
    .block-container { padding: 1.2rem 1.5rem 2.5rem; }

    .topbar {
        display:flex; justify-content:space-between; align-items:center; gap:1rem;
        background: linear-gradient(120deg, rgba(18,28,44,0.92), rgba(14,22,38,0.92));
        border:1px solid var(--border-strong); border-radius:16px; padding:0.7rem 1.1rem;
        margin-bottom:1.1rem; box-shadow:0 18px 50px rgba(0,0,0,0.4), inset 0 1px 0 rgba(255,255,255,0.04);
        position:relative; overflow:hidden;
    }
    .topbar::after { content:""; position:absolute; left:0; top:0; height:100%; width:4px; background:linear-gradient(180deg,var(--accent),var(--accent-2)); }
    .brand-badge { width:2.6rem; height:2.6rem; border-radius:12px; display:grid; place-items:center;
        background:linear-gradient(145deg, rgba(59,130,246,0.28), rgba(34,211,238,0.20));
        border:1px solid rgba(59,130,246,0.4); color:#bcdcff; font-weight:800; box-shadow:0 0 18px rgba(59,130,246,0.25);
        font-family:'JetBrains Mono', monospace; }
    .tt { font-size:1.05rem; font-weight:700; }
    .ts { color:var(--text-soft); font-size:0.78rem; }
    .pill { display:inline-flex; align-items:center; gap:0.4rem; padding:0.35rem 0.7rem; border-radius:999px;
        background:rgba(255,255,255,0.04); border:1px solid var(--border); font-size:0.78rem; color:var(--text-soft); }
    .pill.live::before { content:""; width:0.5rem; height:0.5rem; border-radius:50%; background:var(--good);
        box-shadow:0 0 10px rgba(52,211,153,0.9); animation:pulse 1.6s infinite; }
    @keyframes pulse { 0%,100%{opacity:1;transform:scale(1);} 50%{opacity:0.45;transform:scale(1.25);} }

    .hero { background:linear-gradient(90deg, rgba(18,28,44,0.96), rgba(16,26,42,0.92));
        border:1px solid var(--border-strong); border-radius:16px; padding:0.95rem 1.15rem; margin-bottom:1.1rem;
        box-shadow:0 16px 40px rgba(0,0,0,0.35); position:relative; overflow:hidden; }
    .hero::before { content:""; position:absolute; left:0; top:0; height:100%; width:4px; background:linear-gradient(180deg,var(--accent-2),var(--violet)); }
    .hero strong { color:#fff; }
    .section-title { font-size:0.82rem; font-weight:700; letter-spacing:0.14em; text-transform:uppercase;
        color:var(--accent-2); margin:1.2rem 0 0.9rem; display:flex; align-items:center; gap:0.6rem; }
    .section-title::before { content:""; width:22px; height:2px; background:linear-gradient(90deg,var(--accent),var(--accent-2)); border-radius:2px; }

    .panel { background:linear-gradient(180deg, rgba(20,30,46,0.9), rgba(14,22,36,0.92));
        border:1px solid var(--border); border-radius:16px; padding:1rem 1.05rem;
        box-shadow:0 16px 36px rgba(0,0,0,0.3), inset 0 1px 0 rgba(255,255,255,0.03); }
    .pt-row { display:flex; align-items:center; justify-content:space-between; margin-bottom:0.85rem; }
    .pt { font-size:0.95rem; font-weight:700; color:#fff; }
    .pl { color:var(--good); font-size:0.76rem; display:inline-flex; align-items:center; gap:0.35rem; font-weight:600; text-transform:uppercase; letter-spacing:0.06em; }
    .pl::before { content:""; width:0.45rem; height:0.45rem; border-radius:50%; background:var(--good); box-shadow:0 0 8px rgba(52,211,153,0.9); animation:pulse 1.6s infinite; }

    .kpi { --accent:var(--accent); background:linear-gradient(160deg, rgba(22,32,50,0.95), rgba(13,20,33,0.95));
        border:1px solid var(--border); border-radius:16px; padding:0.95rem 1rem; min-height:140px;
        box-shadow:0 14px 30px rgba(0,0,0,0.28); position:relative; overflow:hidden; }
    .kpi::before { content:""; position:absolute; top:0; left:0; width:100%; height:2px; background:linear-gradient(90deg,transparent,var(--accent),transparent); opacity:0.9; }
    .kpi::after { content:""; position:absolute; right:-30px; top:-30px; width:90px; height:90px; border-radius:50%; background:var(--accent); opacity:0.06; filter:blur(8px); }
    .kl { font-size:0.72rem; color:var(--text-muted); text-transform:uppercase; letter-spacing:0.1em; font-weight:600; margin-bottom:0.4rem; }
    .kv { font-size:1.85rem; font-weight:800; color:#fff; line-height:1.15; }
    .ks { font-size:0.78rem; color:var(--text-soft); margin-top:0.35rem; }
    .sg { color:var(--good); font-weight:700; } .sw { color:var(--warn); font-weight:700; } .sr { color:var(--bad); font-weight:700; }

    .gauge-wrap { display:flex; flex-direction:column; align-items:center; }
    .gauge-ring { position:relative; width:130px; height:130px; }
    .gauge-center { position:absolute; inset:0; display:grid; place-items:center; }
    .gauge-center .gv { font-size:1.7rem; font-weight:800; color:#fff; }
    .gauge-center .gl { font-size:0.68rem; color:var(--text-muted); text-transform:uppercase; letter-spacing:0.1em; }

    h1,h2,h3,h4 { color:#fff !important; letter-spacing:-0.01em; }
    h4 { font-size:0.98rem !important; }
    .stPlotlyChart { background:rgba(10,16,27,0.5) !important; border-radius:14px; border:1px solid var(--border); padding:0.3rem; }
    .stDataFrame { border-radius:14px; overflow:hidden; }
    .footer { text-align:center; color:var(--text-muted); font-size:0.78rem; padding:1.5rem 0 0.5rem; }
    .footer .fb { color:var(--accent-2); font-weight:700; }
    ::-webkit-scrollbar { width:10px; height:10px; }
    ::-webkit-scrollbar-thumb { background:rgba(96,130,182,0.25); border-radius:10px; }
    </style>
    """,
    unsafe_allow_html=True,
)


def gauge_ring_svg(value, color="#34d399", label=""):
    pct = max(0, min(100, value))
    radius, circ = 54, 2 * np.pi * 54
    dash = (pct / 100) * circ
    return f"""<div class="gauge-wrap"><div class="gauge-ring"><svg width="130" height="130" viewBox="0 0 130 130">
        <circle cx="65" cy="65" r="{radius}" fill="none" stroke="rgba(96,130,182,0.18)" stroke-width="9"/>
        <circle cx="65" cy="65" r="{radius}" fill="none" stroke="{color}" stroke-width="9"
        stroke-dasharray="{dash:.2f} {circ:.2f}" stroke-linecap="round" transform="rotate(-90 65 65)"
        style="filter:drop-shadow(0 0 6px {color}88);"/></svg>
        <div class="gauge-center"><div><div class="gv">{pct:.1f}%</div><div class="gl">{label}</div></div></div></div></div>"""


def plotly_layout(fig, h=340):
    fig.update_layout(height=h, margin=dict(l=12, r=12, t=20, b=20), template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#e8f0ff", family="Inter, sans-serif", size=12),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        colorway=["#3b82f6", "#22d3ee", "#34d399", "#fbbf24", "#a78bfa", "#f87171"])
    fig.update_xaxes(gridcolor="rgba(96,130,182,0.12)")
    fig.update_yaxes(gridcolor="rgba(96,130,182,0.12)")
    return fig


# ----------------------------------------------------------------------
# Topbar
# ----------------------------------------------------------------------
st.markdown(
    """
    <div class="topbar">
        <div style="display:flex; align-items:center; gap:0.9rem;">
            <div class="brand-badge">PM</div>
            <div><div class="tt">Predictive Maintenance</div><div class="ts">Enterprise AI Platform · Reliability Module</div></div>
        </div>
        <div style="display:flex; align-items:center; gap:0.6rem;">
            <span class="pill live">Live</span><span class="pill">Plant 1 · Online</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ----------------------------------------------------------------------
# Load model & data
# ----------------------------------------------------------------------
ROOT = Path(__file__).parent if "__file__" in dir() else Path.cwd()
model_path = ROOT / "model.pkl"
data_path = ROOT / "sample_predictive_maintenance_data.csv"

df = pd.DataFrame()
model = None

if data_path.exists():
    try:
        df = pd.read_csv(data_path)
    except Exception:
        df = pd.DataFrame()
else:
    st.warning("Sample data file not found. Place `sample_predictive_maintenance_data.csv` in this folder.")

if model_path.exists():
    try:
        model = joblib.load(model_path)
    except Exception as exc:
        st.warning(f"Could not load model.pkl: {exc}")
else:
    st.info("No trained model found. Using the heuristic risk engine. Run `train_model.py` to train a real model.")


def classify_risk(x):
    if x > 0.7:
        return "High"
    if x > 0.4:
        return "Medium"
    return "Low"


def heuristic_probability(row):
    try:
        temp = min(max((float(row.get("temperature_c", row.get("temperature", 70))) - 55) / 40, 0), 1)
        vib = min(max((float(row.get("vibration_mm_s", row.get("vibration", 5))) - 1) / 11, 0), 1)
        press = min(max((float(row.get("pressure_psi", row.get("pressure", 100))) - 70) / 60, 0), 1)
        cur = min(max((float(row.get("current_a", row.get("current", 30))) - 15) / 45, 0), 1)
        return round(0.45 * vib + 0.30 * temp + 0.15 * press + 0.10 * cur, 4)
    except Exception:
        return 0.2


if not df.empty:
    st.markdown(
        """
        <div class="hero"><strong>Predictive Maintenance</strong> — AI-driven failure prediction across the
        connected machine portfolio. Predict risk before it becomes downtime, prioritize interventions,
        and quantify exposure in financial terms.</div>
        """,
        unsafe_allow_html=True,
    )

    # Run prediction
    feature_cols = [c for c in df.columns if c not in ("failure", "failure_flag", "target", "machine_id", "production_line", "shift", "plant") and df[c].dtype != object]

    if model is not None and feature_cols:
        try:
            X = df[feature_cols].fillna(0)
            df["failure_probability"] = model.predict_proba(X)[:, 1]
        except Exception:
            df["failure_probability"] = df.apply(heuristic_probability, axis=1)
    else:
        df["failure_probability"] = df.apply(heuristic_probability, axis=1)

    df["risk_level"] = df["failure_probability"].apply(classify_risk)

    avg_risk = df["failure_probability"].mean() * 100
    high_count = int((df["risk_level"] == "High").sum())
    med_count = int((df["risk_level"] == "Medium").sum())
    low_count = int((df["risk_level"] == "Low").sum())
    avg_cost = df["failure_probability"].mul(10000).mean()
    overall_status = "Good" if avg_risk < 30 else "Watch" if avg_risk < 50 else "Risk"
    status_class = {"Good": "sg", "Watch": "sw", "Risk": "sr"}[overall_status]
    risk_accent = "#34d399" if overall_status == "Good" else "#fbbf24" if overall_status == "Watch" else "#f87171"

    # KPI row
    g_col, k1, k2, k3 = st.columns([0.85, 1, 1, 1])
    with g_col:
        st.markdown(
            f"""<div class="panel" style="text-align:center;">
            <div class="pt-row" style="justify-content:center;"><div class="pt">Portfolio Risk</div></div>
            {gauge_ring_svg(avg_risk, color=risk_accent, label="Avg Risk")}
            <div class="ks {status_class}" style="margin-top:0.5rem;">{overall_status}</div></div>""",
            unsafe_allow_html=True,
        )
    with k1:
        st.markdown(f'<div class="kpi" style="--accent:#f87171"><div class="kl">High Risk Assets</div><div class="kv">{high_count}</div><div class="ks">Require immediate action</div></div>', unsafe_allow_html=True)
    with k2:
        st.markdown(f'<div class="kpi" style="--accent:#fbbf24"><div class="kl">Medium Risk</div><div class="kv">{med_count}</div><div class="ks">Monitor closely</div></div>', unsafe_allow_html=True)
    with k3:
        st.markdown(f'<div class="kpi" style="--accent:#3b82f6"><div class="kl">Avg Downtime Cost</div><div class="kv">SGD {avg_cost:,.0f}</div><div class="ks">Exposure per asset</div></div>', unsafe_allow_html=True)

    st.markdown('<div class="section-title">Risk Distribution</div>', unsafe_allow_html=True)
    c1, c2 = st.columns([1.1, 0.9], gap="large")

    with c1:
        st.markdown('<div class="panel"><div class="pt-row"><div class="pt">Failure Probability Distribution</div><div class="pl">Live</div></div>', unsafe_allow_html=True)
        if PLOTLY:
            fig = go.Figure(go.Histogram(x=df["failure_probability"], nbinsx=20, marker_color="#3b82f6", marker_line_color="rgba(34,211,238,0.6)", marker_line_width=1))
            fig.update_layout(bargap=0.05)
            st.plotly_chart(plotly_layout(fig, 340), use_container_width=True)
        else:
            fig1, ax1 = plt.subplots(figsize=(8, 3.5))
            ax1.set_facecolor("#0c1424")
            ax1.hist(df["failure_probability"], bins=20, color="#3b82f6", edgecolor="#22d3ee")
            ax1.tick_params(colors="#9fb3cf")
            for s in ax1.spines.values():
                s.set_color("#26344a")
            ax1.set_title("Failure Probability Distribution", color="#fff")
            st.pyplot(fig1)
        st.markdown("</div>", unsafe_allow_html=True)

    with c2:
        st.markdown('<div class="panel"><div class="pt-row"><div class="pt">Risk Classification</div><div class="pl">Live</div></div>', unsafe_allow_html=True)
        risk_counts = df["risk_level"].value_counts().reindex(["High", "Medium", "Low"], fill_value=0)
        if PLOTLY:
            fig2 = go.Figure(go.Bar(x=risk_counts.index, y=risk_counts.values,
                marker_color=["#f87171", "#fbbf24", "#34d399"], text=risk_counts.values, textposition="outside"))
            st.plotly_chart(plotly_layout(fig2, 340), use_container_width=True)
        else:
            fig2, ax2 = plt.subplots(figsize=(8, 3.5))
            ax2.set_facecolor("#0c1424")
            ax2.bar(risk_counts.index, risk_counts.values, color=["#f87171", "#fbbf24", "#34d399"])
            ax2.tick_params(colors="#9fb3cf")
            for s in ax2.spines.values():
                s.set_color("#26344a")
            ax2.set_title("Risk Levels", color="#fff")
            st.pyplot(fig2)
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="section-title">Prediction Results</div>', unsafe_allow_html=True)
    st.markdown('<div class="panel"><div class="pt-row"><div class="pt">Full Prediction Table</div><div class="ks">Per-asset risk & estimated downtime cost</div></div>', unsafe_allow_html=True)
    out_df = df.copy()
    out_df["failure_probability"] = (out_df["failure_probability"] * 100).round(2).astype(str) + "%"
    if "estimated_downtime_cost" not in out_df.columns:
        out_df["estimated_downtime_cost"] = (df["failure_probability"] * 10000).round(0).astype(int)
    st.dataframe(out_df, use_container_width=True, hide_index=True)
    st.markdown("</div>", unsafe_allow_html=True)

else:
    st.info("Add `sample_predictive_maintenance_data.csv` to this folder to populate the dashboard.")

st.markdown("---")
st.markdown("<div class='footer'><span class='fb'>Enterprise AI Platform</span> · Predictive Maintenance Module · Smart Manufacturing</div>", unsafe_allow_html=True)
