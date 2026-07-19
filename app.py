"""Real-Time Smart Manufacturing Control Tower (Streamlit).

This is the live executive dashboard for the smart factory.  It connects to
the FastAPI inference service (`api/app.py`), consumes live telemetry over
Server-Sent Events, and renders:

  * Live fleet KPIs (OEE, avg failure probability, critical/high counts, alerts)
  * Real-time machine health grid with failure probability + risk levels
  * Per-machine telemetry trends (temperature, vibration, pressure)
  * Live alerts feed (critical / high / warnings)
  * Predictive-maintenance model metrics
  * Defect-detection + demand-forecasting module summaries
  * Operator actions: inject fault / perform maintenance on any machine

Run:
    streamlit run app.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

API_BASE = "http://localhost:8000"
try:
    API_BASE = st.secrets["api_base"]
except Exception:
    API_BASE = "http://localhost:8000"

# --------------------------------------------------------------------------- #
# Page config + styling
# --------------------------------------------------------------------------- #
st.set_page_config(
    page_title="Smart Manufacturing Control Tower",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
html, body, [class*="css"] {
    background: radial-gradient(circle at top left, #132238 0%, #0a1220 40%, #060b14 100%);
    color: #e5eefc;
}
header[data-testid="stHeader"] { background: rgba(9,16,28,0.8); }
div[data-testid="stSidebar"] {
    background: linear-gradient(180deg,#0c1728 0%,#0a1322 100%);
    border-right: 1px solid rgba(148,163,184,0.12);
}
div[data-testid="stSidebar"] * { color: #e7efff; }
.block-container { padding-top:1rem; padding-bottom:2rem; padding-left:1.4rem; padding-right:1.4rem; }
.metric-card {
    background: rgba(12,20,33,0.88); border:1px solid rgba(148,163,184,0.16);
    border-radius:14px; padding:1rem 1.1rem; box-shadow:0 10px 36px rgba(0,0,0,0.28);
}
.kpi-value { font-size:1.9rem; font-weight:700; color:#7dd3fc; }
.kpi-label { font-size:0.8rem; color:#94a3b8; text-transform:uppercase; letter-spacing:0.05em; }
.status-pill { padding:0.15rem 0.6rem; border-radius:999px; font-size:0.75rem; font-weight:600; }
</style>
""",
    unsafe_allow_html=True,
)


# --------------------------------------------------------------------------- #
# API helpers
# --------------------------------------------------------------------------- #
def api_get(path: str, timeout: float = 3.0):
    try:
        r = requests.get(f"{API_BASE}{path}", timeout=timeout)
        if r.status_code == 200:
            return r.json()
    except Exception:
        pass
    return None


def api_post(path: str, timeout: float = 3.0):
    try:
        r = requests.post(f"{API_BASE}{path}", timeout=timeout)
        if r.status_code == 200:
            return r.json()
    except Exception:
        pass
    return None


def fetch_live_state() -> Dict:
    """Pull the latest fleet state + metrics from the API."""
    return {
        "metrics": api_get("/metrics"),
        "machines": (api_get("/machines") or {}).get("machines", []),
        "alerts": (api_get("/alerts") or {}).get("alerts", []),
        "health": api_get("/health"),
    }


def fetch_machine_history(machine_id: str, limit: int = 60) -> List[dict]:
    data = api_get(f"/machines/{machine_id}/history?limit={limit}")
    return (data or {}).get("history", [])


# --------------------------------------------------------------------------- #
# Sidebar — controls
# --------------------------------------------------------------------------- #
st.sidebar.markdown("## 🏭 Control Tower")
st.sidebar.caption(f"API: `{API_BASE}`")
auto_refresh = st.sidebar.toggle("Auto-refresh (live)", value=True)
refresh_sec = st.sidebar.slider("Refresh interval (s)", 2, 10, 3)
st.sidebar.divider()
st.sidebar.markdown("### 🔧 Operator Actions")
action_machine = st.sidebar.selectbox(
    "Machine", [m["machine_id"] for m in (api_get("/machines") or {}).get("machines", [])] or ["M-001"]
)
col_a, col_b = st.sidebar.columns(2)
do_maint = col_a.button("🛠️ Maintenance", use_container_width=True)
do_fault = col_b.button("⚠️ Inject Fault", use_container_width=True)
fault_type = st.sidebar.selectbox("Fault type", ["bearing_wear", "overheating", "overpressure"])
st.sidebar.divider()
st.sidebar.markdown("### 📊 Modules")
show_defect = st.sidebar.checkbox("Defect Detection", value=True)
show_demand = st.sidebar.checkbox("Demand Forecasting", value=True)
st.sidebar.divider()
st.sidebar.markdown("### 🤖 Model")
show_model_metrics = st.sidebar.checkbox("Show model metrics", value=True)


def run_actions():
    if do_maint:
        api_post(f"/machines/{action_machine}/maintenance")
        st.toast(f"Maintenance performed on {action_machine}", icon="🛠️")
    if do_fault:
        api_post(f"/machines/{action_machine}/fault?fault={fault_type}")
        st.toast(f"Fault injected on {action_machine} ({fault_type})", icon="⚠️")


# --------------------------------------------------------------------------- #
# Header
# --------------------------------------------------------------------------- #
st.markdown(
    "<div style='display:flex;justify-content:space-between;align-items:center'>"
    "<div><h1 style='margin:0'>🏭 Smart Manufacturing Control Tower</h1>"
    "<p style='color:#94a3b8;margin:0'>Real-time IoT telemetry · predictive maintenance · live alerts</p></div>"
    "<div style='text-align:right;color:#7dd3fc'>🔴 LIVE</div></div>",
    unsafe_allow_html=True,
)


# --------------------------------------------------------------------------- #
# Auto-refresh container
# --------------------------------------------------------------------------- #
state_holder = st.empty()


def render_control_tower():
    state = fetch_live_state()
    metrics = state["metrics"]
    machines = state["machines"]
    alerts = state["alerts"]
    health = state["health"]

    api_ok = health is not None
    model_ok = bool(health and health.get("model_loaded"))

    # --- status banner ---
    if not api_ok:
        st.error(f"⚠️ Cannot reach the real-time API at `{API_BASE}`. Start it with `make api` or `uvicorn api.app:app --port 8000`.")
    else:
        cols = st.columns(2)
        cols[0].success(f"✅ API online · {health['buffer']['machines']} machines · {health['buffer']['total_samples']} samples buffered")
        if model_ok:
            cols[1].info("🤖 Predictive model loaded — live inference active")
        else:
            cols[1].warning("⚠️ No model loaded — run `make train` to enable live failure prediction")

    # --- KPI cards ---
    if metrics:
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.markdown(f"<div class='metric-card'><div class='kpi-label'>OEE</div><div class='kpi-value'>{metrics['oee']:.1%}</div></div>", unsafe_allow_html=True)
        c2.markdown(f"<div class='metric-card'><div class='kpi-label'>Avg Failure Prob</div><div class='kpi-value'>{metrics['avg_failure_probability']:.1%}</div></div>", unsafe_allow_html=True)
        c3.markdown(f"<div class='metric-card'><div class='kpi-label'>Critical</div><div class='kpi-value' style='color:#f87171'>{metrics['critical_count']}</div></div>", unsafe_allow_html=True)
        c4.markdown(f"<div class='metric-card'><div class='kpi-label'>High Risk</div><div class='kpi-value' style='color:#fbbf24'>{metrics['high_count']}</div></div>", unsafe_allow_html=True)
        c5.markdown(f"<div class='metric-card'><div class='kpi-label'>Active Alerts</div><div class='kpi-value' style='color:#fb923c'>{metrics['active_alerts']}</div></div>", unsafe_allow_html=True)

    st.markdown("---")

    # --- machine health grid ---
    st.subheader("⚙️ Live Machine Health")
    if machines:
        df_m = pd.DataFrame(machines)
        keep = ["machine_id", "machine_type", "production_line", "health_state",
                "temperature_c", "vibration_mm_s", "pressure_psi",
                "failure_probability", "risk_level", "alert"]
        df_show = df_m[[c for c in keep if c in df_m.columns]].copy()
        if "failure_probability" in df_show:
            df_show["failure_probability"] = df_show["failure_probability"].apply(lambda x: f"{x:.1%}")

        def risk_color(r):
            return {"Critical": "#f87171", "High": "#fbbf24",
                    "Medium": "#38bdf8", "Low": "#34d399"}.get(r, "#94a3b8")

        # grid of cards
        grid = st.columns(4)
        for i, m in enumerate(machines[:12]):
            with grid[i % 4]:
                rc = risk_color(m.get("risk_level", "Low"))
                pfail = m.get("failure_probability", 0.0)
                st.markdown(
                    f"<div class='metric-card' style='border-left:4px solid {rc}'>"
                    f"<div style='display:flex;justify-content:space-between'>"
                    f"<b>{m['machine_id']}</b>"
                    f"<span class='status-pill' style='background:{rc}33;color:{rc}'>{m.get('risk_level','—')}</span></div>"
                    f"<div style='color:#94a3b8;font-size:0.8rem'>{m.get('machine_type','')} · {m.get('production_line','')}</div>"
                    f"<div style='margin-top:0.5rem'>Failure prob: <b style='color:{rc}'>{pfail:.1%}</b></div>"
                    f"<div style='color:#94a3b8;font-size:0.78rem'>T:{m.get('temperature_c','—')}°C · V:{m.get('vibration_mm_s','—')} · P:{m.get('pressure_psi','—')}psi</div>"
                    f"</div>",
                    unsafe_allow_html=True,
                )
        with st.expander("📋 Full machine table"):
            st.dataframe(df_show, use_container_width=True, hide_index=True)
    else:
        st.info("No machine data yet — waiting for the first telemetry tick…")

    st.markdown("---")

    # --- failure probability bar chart ---
    if machines:
        df_bar = pd.DataFrame(machines)
        if "failure_probability" in df_bar:
            fig = go.Figure()
            fig.add_trace(go.Bar(
                x=df_bar["machine_id"], y=df_bar["failure_probability"],
                marker_color=[risk_color(r) for r in df_bar.get("risk_level", ["Low"]*len(df_bar))],
                text=[f"{p:.0%}" for p in df_bar["failure_probability"]],
                textposition="outside",
            ))
            fig.update_layout(
                title="Failure Probability by Machine (live)",
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font_color="#e5eefc", height=320, yaxis_tickformat=".0%",
                margin=dict(t=40, b=10),
            )
            fig.add_hline(y=0.7, line_dash="dash", line_color="#f87171", annotation_text="critical")
            fig.add_hline(y=0.4, line_dash="dot", line_color="#fbbf24", annotation_text="high")
            st.plotly_chart(fig, use_container_width=True)

    # --- per-machine trend ---
    if machines:
        st.subheader("📈 Telemetry Trends")
        trend_machine = st.selectbox("Select machine", [m["machine_id"] for m in machines], key="trend")
        hist = fetch_machine_history(trend_machine, 60)
        if hist and len(hist) > 1:
            df_h = pd.DataFrame(hist)
            df_h["ts"] = pd.to_datetime(df_h["timestamp"])
            tcols = st.columns(3)
            for col, label, color in [
                ("temperature_c", "Temperature (°C)", "#f87171"),
                ("vibration_mm_s", "Vibration (mm/s)", "#fbbf24"),
                ("pressure_psi", "Pressure (psi)", "#38bdf8"),
            ]:
                with tcols[0 if col == "temperature_c" else 1 if col == "vibration_mm_s" else 2]:
                    fig2 = go.Figure(go.Scatter(x=df_h["ts"], y=df_h[col], line=dict(color=color, width=2)))
                    fig2.update_layout(
                        title=label, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                        font_color="#e5eefc", height=240, margin=dict(t=30, b=10),
                    )
                    st.plotly_chart(fig2, use_container_width=True)
        else:
            st.info("Collecting telemetry samples for trend charts…")

    st.markdown("---")

    # --- alerts feed ---
    st.subheader("🚨 Live Alerts Feed")
    if alerts:
        df_a = pd.DataFrame(alerts)[:15]
        for _, a in df_a.iterrows():
            msg = a.get("alert") or "—"
            color = "#f87171" if str(msg).startswith("CRITICAL") else "#fbbf24" if str(msg).startswith("HIGH") else "#38bdf8"
            st.markdown(
                f"<div class='metric-card' style='border-left:4px solid {color};margin-bottom:0.4rem'>"
                f"<b style='color:{color}'>{a.get('machine_id','')}</b> · "
                f"<span style='color:#cbd5e1'>{msg}</span> · "
                f"<span style='color:#64748b;font-size:0.75rem'>{a.get('timestamp','')}</span></div>",
                unsafe_allow_html=True,
            )
    else:
        st.success("✅ No active alerts — fleet operating within normal parameters")

    # --- modules ---
    if show_defect or show_demand:
        st.markdown("---")
        st.subheader("🧠 AI Modules")
        cols = st.columns(2)
        if show_defect:
            with cols[0]:
                st.markdown("#### 🔍 Defect Detection")
                try:
                    from importlib.util import spec_from_file_location, module_from_spec
                    spec = spec_from_file_location("dd", ROOT / "02-Defect-Detection" / "defect_detection.py")
                    dd = module_from_spec(spec); spec.loader.exec_module(dd)
                    df_d = pd.read_csv(ROOT / "02-Defect-Detection" / "defect_inspection_data.csv")
                    by_line = df_d.groupby("production_line")["is_defective"].mean().reset_index()
                    by_line.columns = ["Line", "Defect Rate"]
                    fig3 = px.bar(by_line, x="Line", y="Defect Rate",
                                  color_discrete_sequence=["#34d399"],
                                  title="Defect Rate by Production Line")
                    fig3.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                                       font_color="#e5eefc", height=280, yaxis_tickformat=".0%")
                    st.plotly_chart(fig3, use_container_width=True)
                    st.caption(f"Overall defect rate: **{df_d['is_defective'].mean():.1%}** · "
                               f"Inspection records: {len(df_d)}")
                except Exception as e:
                    st.warning(f"Defect module unavailable: {e}")
        if show_demand:
            with cols[1]:
                st.markdown("#### 📦 Demand Forecasting")
                try:
                    from importlib.util import spec_from_file_location, module_from_spec
                    spec = spec_from_file_location("dfm", ROOT / "03-Demand-Forecasting" / "demand_forecasting.py")
                    df_dh = pd.read_csv(ROOT / "03-Demand-Forecasting" / "demand_history.csv")
                    agg = df_dh.groupby("day_index")["demand"].sum().reset_index()
                    fig4 = go.Figure(go.Scatter(x=agg["day_index"], y=agg["demand"],
                                                line=dict(color="#7dd3fc", width=2)))
                    fig4.update_layout(title="Total Daily Demand (history)", paper_bgcolor="rgba(0,0,0,0)",
                                       plot_bgcolor="rgba(0,0,0,0)", font_color="#e5eefc", height=280,
                                       margin=dict(t=30, b=10))
                    st.plotly_chart(fig4, use_container_width=True)
                    st.caption(f"Products: {dfm.PRODUCTS.__len__()} · Days: {agg['day_index'].max()} · "
                               f"Avg daily demand: {int(agg['demand'].mean())}")
                except Exception as e:
                    st.warning(f"Demand module unavailable: {e}")

    # --- model metrics ---
    if show_model_metrics:
        st.markdown("---")
        st.subheader("🤖 Predictive Maintenance Model")
        meta_path = ROOT / "models" / "metadata.json"
        if meta_path.exists():
            with open(meta_path) as f:
                meta = json.load(f)
            mc1, mc2, mc3, mc4 = st.columns(4)
            mc1.metric("ROC-AUC", f"{meta.get('auc','—')}")
            mc2.metric("Precision", f"{meta.get('precision','—')}")
            mc3.metric("Recall", f"{meta.get('recall','—')}")
            mc4.metric("F1", f"{meta.get('f1','—')}")
            st.caption(f"Model: {meta.get('model_type','')} · Training rows: {meta.get('n_rows','')} · "
                       f"Features: {len(meta.get('feature_columns',[]))}")
        else:
            st.info("Run `make train` to train the model and display metrics.")


# --------------------------------------------------------------------------- #
# Main loop
# --------------------------------------------------------------------------- #
run_actions()

if auto_refresh:
    # Streamlit auto-rerun loop
    import time as _time

    render_control_tower()
    _time.sleep(refresh_sec)
    st.rerun()
else:
    render_control_tower()
