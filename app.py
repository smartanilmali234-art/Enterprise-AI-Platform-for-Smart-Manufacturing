"""
Enterprise AI Platform for Smart Manufacturing
=============================================
Premium industrial control-room dashboard.

A unified, executive-grade decision-support platform that integrates
Predictive Maintenance, AI Quality Inspection, Demand Forecasting and a
suite of operational modules into a single, beautiful control tower.
"""

import os
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime

import streamlit as st

try:
    import plotly.express as px
    import plotly.graph_objects as go
    PLOTLY_AVAILABLE = True
except Exception:
    PLOTLY_AVAILABLE = False

try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
except Exception:
    OpenAI = None
    OPENAI_AVAILABLE = False


# =====================================================================
# PAGE CONFIG
# =====================================================================
st.set_page_config(
    page_title="Enterprise AI Platform | Smart Manufacturing",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =====================================================================
# PREMIUM INDUSTRIAL DESIGN SYSTEM
# =====================================================================
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;600;700&display=swap');
    :root {
        --bg-base: #060b14;
        --bg-deep: #05080f;
        --panel: rgba(18, 28, 44, 0.82);
        --panel-solid: #121b2c;
        --panel-2: rgba(22, 33, 51, 0.9);
        --border: rgba(96, 130, 182, 0.18);
        --border-strong: rgba(96, 130, 182, 0.32);
        --text: #e8f0ff;
        --text-soft: #9fb3cf;
        --text-muted: #6b7f9a;
        --accent: #3b82f6;
        --accent-2: #22d3ee;
        --good: #34d399;
        --warn: #fbbf24;
        --bad: #f87171;
        --violet: #a78bfa;
    }

    html, body, [class*="css"] {
        font-family: 'Inter', system-ui, -apple-system, sans-serif !important;
    }

    html, body {
        background:
            radial-gradient(1200px 700px at 12% -8%, rgba(59,130,246,0.10) 0%, transparent 55%),
            radial-gradient(900px 600px at 92% 0%, rgba(34,211,238,0.08) 0%, transparent 50%),
            radial-gradient(800px 800px at 50% 120%, rgba(167,139,250,0.06) 0%, transparent 55%),
            linear-gradient(180deg, #0a1322 0%, #060b14 100%);
        color: var(--text);
        background-attachment: fixed;
    }

    .stApp { background: transparent; }

    /* Top header bar */
    header[data-testid="stHeader"] {
        background: rgba(6, 11, 20, 0.6);
        backdrop-filter: blur(10px);
    }

    /* Sidebar */
    div[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0b1424 0%, #060b14 100%);
        border-right: 1px solid var(--border);
        box-shadow: 6px 0 30px rgba(0,0,0,0.35);
    }
    div[data-testid="stSidebar"] * { color: var(--text); }
    div[data-testid="stSidebar"] .stRadio > label { font-weight: 600; }
    div[data-testid="stSidebar"] hr { border-color: var(--border); }

    /* Sidebar nav items styling */
    div[data-testid="stSidebar"] [data-testid="stRadio"] label {
        padding: 6px 4px;
    }

    .block-container {
        padding-top: 1.2rem;
        padding-bottom: 2.5rem;
        padding-left: 1.5rem;
        padding-right: 1.5rem;
        max-width: 100%;
    }

    /* ---------- Topbar ---------- */
    .topbar {
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 1rem;
        background: linear-gradient(120deg, rgba(18,28,44,0.92), rgba(14,22,38,0.92));
        border: 1px solid var(--border-strong);
        border-radius: 16px;
        padding: 0.7rem 1.1rem;
        margin-bottom: 1.1rem;
        box-shadow: 0 18px 50px rgba(0,0,0,0.4), inset 0 1px 0 rgba(255,255,255,0.04);
        position: relative;
        overflow: hidden;
    }
    .topbar::after {
        content: "";
        position: absolute; left:0; top:0; height:100%; width:4px;
        background: linear-gradient(180deg, var(--accent), var(--accent-2));
    }
    .topbar-left { display: flex; align-items: center; gap: 0.9rem; }
    .brand-badge {
        width: 2.6rem; height: 2.6rem; border-radius: 12px;
        display: grid; place-items: center;
        background: linear-gradient(145deg, rgba(59,130,246,0.28), rgba(34,211,238,0.20));
        border: 1px solid rgba(59,130,246,0.4);
        color: #bcdcff; font-weight: 800; font-size: 1rem;
        box-shadow: 0 0 18px rgba(59,130,246,0.25);
        font-family: 'JetBrains Mono', monospace;
    }
    .topbar-title { font-size: 1.05rem; font-weight: 700; line-height: 1.1; letter-spacing: 0.01em; }
    .topbar-subtitle { color: var(--text-soft); font-size: 0.78rem; margin-top: 0.18rem; }
    .topbar-right { display: flex; align-items: center; gap: 0.6rem; flex-wrap: wrap; }
    .pill {
        display: inline-flex; align-items: center; gap: 0.4rem;
        padding: 0.35rem 0.7rem; border-radius: 999px;
        background: rgba(255,255,255,0.04); border: 1px solid var(--border);
        font-size: 0.78rem; color: var(--text-soft);
        backdrop-filter: blur(4px);
    }
    .pill.live::before {
        content: ""; width: 0.5rem; height: 0.5rem; border-radius: 50%;
        background: var(--good); box-shadow: 0 0 10px rgba(52,211,153,0.9);
        animation: pulse 1.6s infinite;
    }
    .pill .clock { font-family: 'JetBrains Mono', monospace; color: var(--text); }
    @keyframes pulse { 0%,100%{opacity:1; transform:scale(1);} 50%{opacity:0.45; transform:scale(1.25);} }
    .avatar {
        width: 1.9rem; height: 1.9rem; border-radius: 50%; display: inline-grid;
        place-items: center; background: linear-gradient(145deg, #2d4364, #1c2c47);
        color: #eaf2ff; font-weight: 700; font-size: 0.78rem;
        border: 1px solid var(--border-strong);
    }

    /* ---------- Hero / banners ---------- */
    .hero-band {
        background:
            linear-gradient(90deg, rgba(18,28,44,0.96), rgba(16,26,42,0.92));
        border: 1px solid var(--border-strong);
        border-radius: 16px;
        padding: 0.95rem 1.15rem;
        margin-bottom: 1.1rem;
        box-shadow: 0 16px 40px rgba(0,0,0,0.35), inset 0 1px 0 rgba(255,255,255,0.04);
        position: relative; overflow: hidden;
    }
    .hero-band::before {
        content: ""; position: absolute; left:0; top:0; height:100%; width:4px;
        background: linear-gradient(180deg, var(--accent-2), var(--violet));
    }
    .hero-band strong { color: #ffffff; }
    .exec-banner { background: linear-gradient(90deg, rgba(18,28,44,0.96), rgba(16,26,42,0.92)); border: 1px solid var(--border-strong); border-radius: 16px; padding: 0.9rem 1.1rem; margin-bottom: 1rem; box-shadow: 0 14px 32px rgba(0,0,0,0.3); }
    .exec-banner strong { color: #ffffff; }

    /* ---------- Section titles ---------- */
    .section-title {
        font-size: 0.82rem; font-weight: 700; letter-spacing: 0.14em;
        text-transform: uppercase; color: var(--accent-2);
        margin: 1.2rem 0 0.9rem 0;
        display: flex; align-items: center; gap: 0.6rem;
    }
    .section-title::before {
        content: ""; width: 22px; height: 2px;
        background: linear-gradient(90deg, var(--accent), var(--accent-2));
        border-radius: 2px;
    }

    /* ---------- Panels ---------- */
    .panel-card {
        background: linear-gradient(180deg, rgba(20,30,46,0.9), rgba(14,22,36,0.92));
        border: 1px solid var(--border);
        border-radius: 16px;
        padding: 1rem 1.05rem;
        box-shadow: 0 16px 36px rgba(0,0,0,0.3), inset 0 1px 0 rgba(255,255,255,0.03);
    }
    .panel-title-row { display:flex; align-items:center; justify-content:space-between; margin-bottom:0.85rem; }
    .panel-title { font-size: 0.95rem; font-weight: 700; color: #ffffff; letter-spacing:0.01em; }
    .panel-live { color: var(--good); font-size: 0.76rem; display:inline-flex; align-items:center; gap:0.35rem; font-weight:600; text-transform:uppercase; letter-spacing:0.06em; }
    .panel-live::before { content:""; width:0.45rem; height:0.45rem; border-radius:50%; background: var(--good); box-shadow: 0 0 8px rgba(52,211,153,0.9); animation: pulse 1.6s infinite; }
    .panel-tag { color: var(--accent-2); font-size:0.74rem; font-weight:600; cursor:pointer; text-transform:uppercase; letter-spacing:0.06em; }

    /* ---------- KPI cards ---------- */
    .kpi-card {
        --accent: var(--accent);
        background: linear-gradient(160deg, rgba(22,32,50,0.95), rgba(13,20,33,0.95));
        border: 1px solid var(--border);
        border-radius: 16px;
        padding: 0.95rem 1rem 0.85rem 1rem;
        min-height: 150px;
        box-shadow: 0 14px 30px rgba(0,0,0,0.28), inset 0 1px 0 rgba(255,255,255,0.03);
        position: relative; overflow: hidden;
        transition: transform 0.2s ease, border-color 0.2s ease;
    }
    .kpi-card::before {
        content:""; position:absolute; top:0; left:0; width:100%; height:2px;
        background: linear-gradient(90deg, transparent, var(--accent), transparent);
        opacity: 0.9;
    }
    .kpi-card::after {
        content:""; position:absolute; right:-30px; top:-30px; width:90px; height:90px;
        border-radius:50%; background: var(--accent); opacity:0.06; filter: blur(8px);
    }
    .kpi-label { font-size:0.72rem; color: var(--text-muted); margin-bottom:0.4rem; text-transform:uppercase; letter-spacing:0.1em; font-weight:600; }
    .kpi-value { font-size:1.85rem; font-weight:800; line-height:1.15; color:#ffffff; letter-spacing:-0.01em; }
    .kpi-sub { font-size:0.78rem; color: var(--text-soft); margin-top:0.35rem; }
    .kpi-trend { margin-top:0.7rem; }
    .kpi-trend svg { width:100%; height:42px; display:block; }
    .kpi-trend polyline { fill:none; stroke: var(--accent); stroke-width:2.5; stroke-linecap:round; stroke-linejoin:round; }
    .kpi-trend .gridline { stroke: rgba(96,130,182,0.12); stroke-width:1; }
    .kpi-trend .area { fill: var(--accent); opacity:0.14; }
    .metric-compact { min-height: 120px; }
    .metric-compact .kpi-value { font-size:1.5rem; }

    /* status pills inside cards */
    .status-good { color: var(--good); font-weight:700; }
    .status-watch { color: var(--warn); font-weight:700; }
    .status-risk { color: var(--bad); font-weight:700; }

    .small-note { color: var(--text-soft); font-size:0.82rem; }

    /* Plotly chart container */
    .stPlotlyChart {
        background: rgba(10,16,27,0.5) !important;
        border-radius: 14px; border: 1px solid var(--border);
        padding: 0.3rem;
    }

    /* Dataframe tables */
    .stDataFrame { border-radius: 14px; overflow:hidden; }
    [data-testid="stDataFrame"] [data-testid="stTable"] {
        font-size: 0.82rem;
    }

    /* Headings */
    h1, h2, h3 { color: #ffffff !important; letter-spacing: -0.01em; }
    h4 { color: var(--text) !important; font-weight:700 !important; font-size:0.98rem !important; }

    /* Markdown horizontal rule */
    hr { border-color: var(--border) !important; }

    /* Chat */
    [data-testid="stChatMessage"] {
        border: 1px solid var(--border);
        border-radius: 14px;
        background: rgba(18,28,44,0.6);
    }

    /* Footer */
    .footer {
        text-align:center; color: var(--text-muted); font-size:0.78rem;
        padding: 1.5rem 0 0.5rem 0; letter-spacing:0.03em;
    }
    .footer .footer-brand { color: var(--accent-2); font-weight:700; }

    /* Scrollbar */
    ::-webkit-scrollbar { width: 10px; height: 10px; }
    ::-webkit-scrollbar-track { background: transparent; }
    ::-webkit-scrollbar-thumb { background: rgba(96,130,182,0.25); border-radius: 10px; }
    ::-webkit-scrollbar-thumb:hover { background: rgba(96,130,182,0.45); }

    /* Gauge ring (for OEE / health) */
    .gauge-wrap { display:flex; flex-direction:column; align-items:center; justify-content:center; }
    .gauge-ring { position:relative; width:130px; height:130px; }
    .gauge-center { position:absolute; inset:0; display:grid; place-items:center; flex-direction:column; }
    .gauge-center .gv { font-size:1.7rem; font-weight:800; color:#fff; }
    .gauge-center .gl { font-size:0.68rem; color: var(--text-muted); text-transform:uppercase; letter-spacing:0.1em; margin-top:2px; }

    .info-tile {
        background: rgba(255,255,255,0.03);
        border: 1px solid var(--border);
        border-radius: 12px;
        padding: 0.7rem 0.85rem;
        display:flex; align-items:center; gap:0.6rem;
    }
    .info-tile .dot { width:0.55rem; height:0.55rem; border-radius:50%; }
    .info-tile .it-label { font-size:0.74rem; color: var(--text-muted); text-transform:uppercase; letter-spacing:0.08em; }
    .info-tile .it-value { font-size:1.05rem; font-weight:700; color:#fff; }
    </style>
    """,
    unsafe_allow_html=True,
)


# =====================================================================
# HELPERS
# =====================================================================
ROOT = Path.cwd()


def find_first_file(patterns):
    for pattern in patterns:
        matches = list(ROOT.rglob(pattern))
        if matches:
            return matches[0]
    return None


def safe_read_csv(path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(path)
    except Exception:
        return pd.DataFrame()


def first_existing_column(df: pd.DataFrame, candidates):
    cols_lower = {c.lower(): c for c in df.columns}
    for c in candidates:
        if c.lower() in cols_lower:
            return cols_lower[c.lower()]
    return None


def standardize_pm_df(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df

    out = df.copy()
    mapping = {
        "machine_id": ["machine_id", "machine", "id", "asset_id"],
        "production_line": ["production_line", "line", "prod_line"],
        "shift": ["shift"],
        "operating_hours_per_day": ["operating_hours_per_day", "operating_hours", "hours_per_day", "run_hours"],
        "temperature_c": ["temperature_c", "temperature", "temp_c", "temp"],
        "vibration_mm_s": ["vibration_mm_s", "vibration", "vibration_mms"],
        "pressure_psi": ["pressure_psi", "pressure", "pressure_bar"],
        "current_a": ["current_a", "current", "ampere", "amps"],
        "failure": ["failure", "failure_flag", "breakdown", "target", "failure_next_7d"],
        "plant": ["plant", "site"],
    }
    renamed = {}
    for std_name, candidates in mapping.items():
        col = first_existing_column(out, candidates)
        if col:
            renamed[col] = std_name
    out = out.rename(columns=renamed)

    if "machine_id" not in out.columns:
        out["machine_id"] = [f"M-{i:03d}" for i in range(1, len(out) + 1)]
    if "production_line" not in out.columns:
        out["production_line"] = np.random.choice(["Line A", "Line B", "Line C"], len(out))
    if "shift" not in out.columns:
        out["shift"] = np.random.choice(["Day", "Night", "Swing"], len(out))
    if "operating_hours_per_day" not in out.columns:
        out["operating_hours_per_day"] = np.random.uniform(8, 22, len(out)).round(1)
    if "temperature_c" not in out.columns:
        out["temperature_c"] = np.random.uniform(55, 95, len(out)).round(1)
    if "vibration_mm_s" not in out.columns:
        out["vibration_mm_s"] = np.random.uniform(1.0, 12.0, len(out)).round(1)
    if "pressure_psi" not in out.columns:
        out["pressure_psi"] = np.random.uniform(70, 130, len(out)).round(1)
    if "current_a" not in out.columns:
        out["current_a"] = np.random.uniform(15, 60, len(out)).round(1)
    if "failure" not in out.columns:
        risk_score = (
            (out["temperature_c"] - out["temperature_c"].min()) / max(1e-9, (out["temperature_c"].max() - out["temperature_c"].min())) * 0.30
            + (out["vibration_mm_s"] - out["vibration_mm_s"].min()) / max(1e-9, (out["vibration_mm_s"].max() - out["vibration_mm_s"].min())) * 0.35
            + (out["pressure_psi"] - out["pressure_psi"].min()) / max(1e-9, (out["pressure_psi"].max() - out["pressure_psi"].min())) * 0.15
            + (out["current_a"] - out["current_a"].min()) / max(1e-9, (out["current_a"].max() - out["current_a"].min())) * 0.10
            + (out["operating_hours_per_day"] - out["operating_hours_per_day"].min()) / max(1e-9, (out["operating_hours_per_day"].max() - out["operating_hours_per_day"].min())) * 0.10
        )
        out["failure"] = (risk_score > 0.58).astype(int)
    if "plant" not in out.columns:
        out["plant"] = np.random.choice(["Plant SG", "Plant MY", "Plant TH"], len(out))
    return out


def _finalize_demand_df(out: pd.DataFrame) -> pd.DataFrame:
    out = out.copy()
    out["date"] = pd.to_datetime(out["date"], errors="coerce")
    out["forecast_error"] = out["forecast_demand"] - out["actual_demand"]
    out["abs_error"] = out["forecast_error"].abs()
    out["accuracy_pct"] = 100 - ((out["abs_error"] / out["actual_demand"].replace(0, np.nan)) * 100)
    out["accuracy_pct"] = out["accuracy_pct"].fillna(0).clip(lower=0, upper=100)
    return out


def standardize_demand_df(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame({
            "date": pd.date_range("2025-01-01", periods=12, freq="ME"),
            "product_id": np.random.choice(["P-100", "P-200", "P-300"], 12),
            "actual_demand": np.random.randint(80, 180, 12),
        }).assign(
            forecast_demand=lambda x: x["actual_demand"] + np.random.randint(-15, 16, len(x))
        ).pipe(_finalize_demand_df)

    out = df.copy()
    mapping = {
        "date": ["date", "month", "period"],
        "product_id": ["product_id", "product", "sku"],
        "actual_demand": ["actual_demand", "actual", "demand", "sales"],
        "forecast_demand": ["forecast_demand", "forecast", "predicted_demand", "prediction"],
    }
    renamed = {}
    for std_name, candidates in mapping.items():
        col = first_existing_column(out, candidates)
        if col:
            renamed[col] = std_name
    out = out.rename(columns=renamed)
    if "date" not in out.columns:
        out["date"] = pd.date_range("2025-01-01", periods=len(out), freq="ME")
    if "product_id" not in out.columns:
        out["product_id"] = np.random.choice(["P-100", "P-200", "P-300"], len(out))
    if "actual_demand" not in out.columns:
        out["actual_demand"] = np.random.randint(80, 180, len(out))
    if "forecast_demand" not in out.columns:
        out["forecast_demand"] = out["actual_demand"] + np.random.randint(-15, 16, len(out))
    return _finalize_demand_df(out)


def build_defect_df(n=120):
    np.random.seed(42)
    dates = pd.date_range("2025-01-01", periods=n, freq="D")
    lines = np.random.choice(["Line A", "Line B", "Line C"], n)
    units_checked = np.random.randint(800, 1400, n)
    defect_rate = np.random.uniform(0.8, 3.8, n)
    defects_found = (units_checked * defect_rate / 100).astype(int)
    return pd.DataFrame({
        "date": dates, "production_line": lines, "units_checked": units_checked,
        "defects_found": defects_found, "defect_rate_pct": defect_rate.round(2),
    })


def risk_band(prob):
    if prob >= 0.70:
        return "High"
    if prob >= 0.45:
        return "Medium"
    return "Low"


def traffic_status(value, good_threshold, watch_threshold, reverse=False):
    if reverse:
        if value <= good_threshold:
            return "Good"
        if value <= watch_threshold:
            return "Watch"
        return "Risk"
    if value >= good_threshold:
        return "Good"
    if value >= watch_threshold:
        return "Watch"
    return "Risk"


def status_badge_text(status):
    if status == "Good":
        return "🟢 Good"
    if status == "Watch":
        return "🟡 Watch"
    return "🔴 Risk"


def status_class(status):
    return {"Good": "status-good", "Watch": "status-watch", "Risk": "status-risk"}.get(status, "status-good")


def calc_pm_probability(row):
    temp_score = min(max((row["temperature_c"] - 55) / 40, 0), 1)
    vib_score = min(max((row["vibration_mm_s"] - 1) / 11, 0), 1)
    press_score = min(max((row["pressure_psi"] - 70) / 60, 0), 1)
    current_score = min(max((row["current_a"] - 15) / 45, 0), 1)
    hours_score = min(max((row["operating_hours_per_day"] - 8) / 14, 0), 1)
    prob = (0.30 * temp_score + 0.35 * vib_score + 0.12 * press_score
            + 0.10 * current_score + 0.13 * hours_score)
    return round(float(min(max(prob, 0), 1)), 4)


def metric_card(label, value, subtext="", accent="#3b82f6", spark_values=None, status=None):
    spark_html = sparkline_svg(spark_values, accent) if spark_values else ""
    sub_html = f'<div class="kpi-sub">{subtext}</div>' if subtext else ""
    if status:
        sub_html = f'<div class="kpi-sub {status_class(status)}">{status_badge_text(status)}</div>'
    st.markdown(
        f'<div class="kpi-card metric-compact" style="--accent:{accent}">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div>'
        f'{sub_html}{spark_html}'
        '</div>',
        unsafe_allow_html=True,
    )


def sparkline_svg(values, color="#3b82f6"):
    if not values:
        return ""
    arr = np.asarray(values, dtype=float)
    if np.allclose(arr.max(), arr.min()):
        norm = np.full_like(arr, 30.0)
    else:
        norm = 6 + (arr - arr.min()) / (arr.max() - arr.min()) * 36
    xs = np.linspace(4, 236, len(norm))
    points = " ".join(f"{x:.1f},{(44 - y):.1f}" for x, y in zip(xs, norm))
    fill_points = f"4,44 {points} 236,44"
    return (
        '<div class="kpi-trend">'
        '<svg viewBox="0 0 240 48" preserveAspectRatio="none" aria-hidden="true">'
        '<line class="gridline" x1="4" y1="14" x2="236" y2="14"></line>'
        '<line class="gridline" x1="4" y1="30" x2="236" y2="30"></line>'
        f'<polygon class="area" points="{fill_points}"></polygon>'
        f'<polyline style="stroke:{color}" points="{points}"></polyline>'
        '</svg>'
        '</div>'
    )


def gauge_ring_svg(value, color="#34d399", label="OEE"):
    pct = max(0, min(100, value))
    radius = 54
    circ = 2 * np.pi * radius
    dash = (pct / 100) * circ
    return (
        '<div class="gauge-wrap">'
        '<div class="gauge-ring">'
        f'<svg width="130" height="130" viewBox="0 0 130 130">'
        f'<circle cx="65" cy="65" r="{radius}" fill="none" stroke="rgba(96,130,182,0.18)" stroke-width="9"/>'
        f'<circle cx="65" cy="65" r="{radius}" fill="none" stroke="{color}" stroke-width="9" '
        f'stroke-dasharray="{dash:.2f} {circ:.2f}" stroke-linecap="round" transform="rotate(-90 65 65)" '
        f'style="filter: drop-shadow(0 0 6px {color}88);"/>'
        '</svg>'
        '<div class="gauge-center"><div>'
        f'<div class="gv">{pct:.1f}%</div><div class="gl">{label}</div>'
        '</div></div>'
        '</div>'
        '</div>'
    )


def gauge_panel_html(title, value, color, label, status=None):
    """Return a complete gauge panel as one HTML string (avoids f-string leak)."""
    gauge = gauge_ring_svg(value, color=color, label=label)
    status_line = ""
    if status:
        status_line = f'<div class="kpi-sub {status_class(status)}" style="margin-top:0.5rem;">{status_badge_text(status)}</div>'
    return (
        '<div class="panel-card" style="text-align:center;">'
        '<div class="panel-title-row" style="justify-content:center;">'
        f'<div class="panel-title">{title}</div></div>'
        f'{gauge}{status_line}'
        '</div>'
    )


def topbar_title(module_label):
    return {
        "Executive Overview": "Real-time Overview",
        "Predictive Maintenance": "Production Monitoring",
        "Defect Detection": "AI Quality Inspection",
        "Demand Forecasting": "Demand Forecasting",
        "Digital Twin": "Digital Twin",
        "Energy Management": "Energy Management",
        "Inventory Management": "Inventory Management",
        "Safety Monitoring": "Safety Monitoring",
        "Reports & Analytics": "Reports & Analytics",
        "Alerts Center": "Alerts Center",
        "User Management": "User Management",
        "System Settings": "System Settings",
        "AI Copilot": "AI Copilot",
    }.get(module_label, module_label)


def render_topbar(module_label):
    now_text = datetime.now().strftime("%H:%M:%S")
    st.markdown(
        f"""
        <div class="topbar">
            <div class="topbar-left">
                <div class="brand-badge">AI</div>
                <div>
                    <div class="topbar-title">Enterprise AI Platform</div>
                    <div class="topbar-subtitle">Smart Manufacturing Control Tower · {topbar_title(module_label)}</div>
                </div>
            </div>
            <div class="topbar-right">
                <span class="pill live">Live</span>
                <span class="pill"><span class="clock">{now_text}</span></span>
                <span class="pill">Plant 1 · Online</span>
                <span class="avatar">AM</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def build_dashboard_context():
    return {
        "platform_health_score": platform_health_score,
        "overall_pm_risk": overall_pm_risk,
        "high_risk_assets": high_risk_assets,
        "quality_yield": quality_yield,
        "forecast_accuracy": forecast_accuracy,
        "inventory_impact_pct": inventory_impact_pct,
        "pm_status": pm_status,
        "defect_status": defect_status,
        "forecast_status": forecast_status,
        "avg_downtime_cost": avg_downtime_cost,
    }


def get_openai_api_key():
    key = os.getenv("OPENAI_API_KEY")
    if key:
        return key
    try:
        return st.secrets.get("OPENAI_API_KEY", "")
    except Exception:
        return ""


def local_chat_reply(user_message: str, context: dict) -> str:
    text = user_message.lower().strip()
    if any(word in text for word in ["oee", "health", "overall", "overview"]):
        return (f"Platform health is {context['platform_health_score']}/100. "
                f"Reliability is {context['pm_status']}, quality is {context['defect_status']}, "
                f"and planning is {context['forecast_status']}.")
    if any(word in text for word in ["maintenance", "failure", "machine", "downtime"]):
        return (f"Predictive maintenance shows {context['overall_pm_risk']:.1f}% average failure risk "
                f"with {context['high_risk_assets']} high-risk assets. Estimated downtime exposure is "
                f"SGD {context['avg_downtime_cost']:,.0f}.")
    if any(word in text for word in ["defect", "quality", "inspection", "scrap"]):
        return (f"Quality yield is {context['quality_yield']:.1f}% and the defect module is {context['defect_status']}. "
                "Use the inspection panel to review line-level issues and defect trends.")
    if any(word in text for word in ["forecast", "demand", "planning", "inventory", "stock"]):
        return (f"Forecast accuracy is {context['forecast_accuracy']:.1f}%. "
                f"Estimated planning uplift is {context['inventory_impact_pct']:.1f}%, which supports inventory balancing.")
    if any(word in text for word in ["help", "what can you do", "capabilities"]):
        return ("I can answer questions about reliability, quality, demand planning, and the dashboard metrics. "
                "Try asking: 'Which machine is at highest risk?' or 'How is forecast accuracy trending?'")
    return ("I'm your manufacturing copilot. I can summarize platform KPIs, explain module status, "
            "and suggest next actions. Ask me about maintenance risk, defects, demand, or overall performance.")


def get_chat_reply(messages):
    api_key = get_openai_api_key()
    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    context = build_dashboard_context()
    system_prompt = f"""
You are an executive manufacturing copilot for a CIO dashboard.
Be concise, practical, and helpful.
Use the live dashboard context when relevant:
- Platform health score: {context['platform_health_score']}/100
- Average failure risk: {context['overall_pm_risk']:.1f}%
- High-risk assets: {context['high_risk_assets']}
- Quality yield: {context['quality_yield']:.1f}%
- Forecast accuracy: {context['forecast_accuracy']:.1f}%
- Planning uplift: {context['inventory_impact_pct']:.1f}%
If the user asks for advice, suggest operational next steps.
"""
    if OPENAI_AVAILABLE and api_key:
        try:
            client = OpenAI(api_key=api_key)
            chat_messages = [{"role": "system", "content": system_prompt}]
            for item in messages[-12:]:
                chat_messages.append({"role": item["role"], "content": item["content"]})
            response = client.chat.completions.create(model=model, messages=chat_messages, temperature=0.4)
            return response.choices[0].message.content.strip(), True, model
        except Exception as exc:
            return (f"{local_chat_reply(messages[-1]['content'], context)}\n\n"
                    f"Note: the OpenAI path failed locally, so I used the offline fallback. ({exc})"), False, "fallback"
    return local_chat_reply(messages[-1]["content"], context), False, "fallback"


def init_chat_state():
    if "copilot_messages" not in st.session_state:
        st.session_state.copilot_messages = [
            {"role": "assistant", "content":
             "I'm your Smart Manufacturing Copilot. Ask me about downtime risk, quality issues, "
             "demand forecasts, or overall platform health."}
        ]


def page_banner(title, subtitle):
    st.markdown(
        f"""<div class="hero-band"><strong>{title}</strong><br>{subtitle}</div>""",
        unsafe_allow_html=True,
    )


def render_info_grid(items):
    cols = st.columns(len(items))
    for col, item in zip(cols, items):
        with col:
            metric_card(item["label"], item["value"], item.get("subtext", ""), accent=item.get("accent", "#3b82f6"))


def render_simple_table(title, data):
    st.markdown(f"#### {title}")
    st.dataframe(pd.DataFrame(data), use_container_width=True, hide_index=True)


def plotly_base_layout(fig, height=340):
    fig.update_layout(
        height=height,
        margin=dict(l=12, r=12, t=20, b=20),
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#e8f0ff", family="Inter, sans-serif", size=12),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        colorway=["#3b82f6", "#22d3ee", "#34d399", "#fbbf24", "#a78bfa", "#f87171"],
    )
    fig.update_xaxes(gridcolor="rgba(96,130,182,0.12)", zerolinecolor="rgba(96,130,182,0.12)")
    fig.update_yaxes(gridcolor="rgba(96,130,182,0.12)", zerolinecolor="rgba(96,130,182,0.12)")
    return fig


# =====================================================================
# LOAD DATA
# =====================================================================
pm_path = find_first_file([
    "sample_machine_data.csv",
    "sample_predictive_maintenance_data.csv",
    "*machine*.csv",
    "*predictive*maintenance*.csv",
])
demand_path = find_first_file([
    "demand_forecast_sample.csv",
    "sample_demand_data.csv",
    "*demand*.csv",
    "*forecast*.csv",
])
defect_image = find_first_file(["defect_sample.png", "*.png", "*.jpg", "*.jpeg"])

pm_df = standardize_pm_df(safe_read_csv(pm_path) if pm_path else pd.DataFrame())
demand_df = standardize_demand_df(safe_read_csv(demand_path) if demand_path else pd.DataFrame())
defect_df = build_defect_df()

if pm_df.empty:
    st.error("No predictive maintenance data found.")
    st.stop()

# =====================================================================
# CORE CALCULATIONS
# =====================================================================
pm_df["failure_probability"] = pm_df.apply(calc_pm_probability, axis=1)
pm_df["risk_level"] = pm_df["failure_probability"].apply(risk_band)
pm_df["estimated_downtime_cost"] = (pm_df["failure_probability"] * 10000).round(0)

overall_pm_risk = pm_df["failure_probability"].mean() * 100
high_risk_assets = int((pm_df["risk_level"] == "High").sum())
avg_downtime_cost = pm_df["estimated_downtime_cost"].mean()

overall_defect_rate = defect_df["defect_rate_pct"].mean()
quality_yield = 100 - overall_defect_rate

forecast_accuracy = demand_df["accuracy_pct"].mean() if not demand_df.empty else 0
inventory_impact_pct = max(0, round((forecast_accuracy - 70) * 0.45, 1))

platform_health_score = round(
    ((100 - overall_pm_risk) * 0.40 + quality_yield * 0.30 + forecast_accuracy * 0.30), 1
)

overall_status = traffic_status(platform_health_score, 85, 70)
pm_status = traffic_status(100 - overall_pm_risk, 75, 55)
defect_status = traffic_status(overall_defect_rate, 1.5, 2.8, reverse=True)
forecast_status = traffic_status(forecast_accuracy, 88, 78)

# =====================================================================
# SIDEBAR NAVIGATION
# =====================================================================
st.sidebar.markdown(
    """
    <div style="display:flex; align-items:center; gap:0.6rem; margin-bottom:0.4rem;">
        <div style="width:1.8rem;height:1.8rem;border-radius:8px;display:grid;place-items:center;
        background:linear-gradient(145deg, rgba(59,130,246,0.3), rgba(34,211,238,0.2));
        border:1px solid rgba(59,130,246,0.4); color:#bcdcff; font-weight:800; font-size:0.72rem;
        font-family:'JetBrains Mono',monospace;">AI</div>
        <div>
            <div style="font-weight:800; font-size:0.95rem; color:#fff;">Control Tower</div>
            <div style="font-size:0.7rem; color:#9fb3cf;">Platform Navigation</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

module_labels = [
    "Real-time Overview",
    "Production Monitoring",
    "AI Quality Inspection",
    "Demand Forecasting",
    "Digital Twin",
    "Energy Management",
    "Inventory Management",
    "Safety Monitoring",
    "Reports & Analytics",
    "Alerts Center",
    "User Management",
    "System Settings",
    "AI Copilot",
]
module_map = {
    "Real-time Overview": "Executive Overview",
    "Production Monitoring": "Predictive Maintenance",
    "AI Quality Inspection": "Defect Detection",
    "Demand Forecasting": "Demand Forecasting",
    "Digital Twin": "Digital Twin",
    "Energy Management": "Energy Management",
    "Inventory Management": "Inventory Management",
    "Safety Monitoring": "Safety Monitoring",
    "Reports & Analytics": "Reports & Analytics",
    "Alerts Center": "Alerts Center",
    "User Management": "User Management",
    "System Settings": "System Settings",
    "AI Copilot": "AI Copilot",
}
module_label = st.sidebar.radio("Select Module", module_labels, label_visibility="collapsed")
module = module_map[module_label]

st.sidebar.markdown(
    f"""
    <div class="panel-card" style="margin-top:0.9rem;">
        <div class="panel-title-row">
            <div class="panel-title">Factory Status</div>
            <div class="panel-live">Online</div>
        </div>
        <div style="display:flex; flex-direction:column; gap:0.5rem;">
            <div class="info-tile">
                <span class="dot" style="background:#34d399;box-shadow:0 0 8px #34d399;"></span>
                <div><div class="it-label">Plant</div><div class="it-value">Plant 1 · SG</div></div>
            </div>
            <div class="info-tile">
                <span class="dot" style="background:#3b82f6;box-shadow:0 0 8px #3b82f6;"></span>
                <div><div class="it-label">Assets</div><div class="it-value">{len(pm_df)} Machines</div></div>
            </div>
            <div class="info-tile">
                <span class="dot" style="background:#fbbf24;box-shadow:0 0 8px #fbbf24;"></span>
                <div><div class="it-label">Health</div><div class="it-value">{platform_health_score}/100</div></div>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# =====================================================================
# SIDEBAR FILTERS
# =====================================================================
st.sidebar.markdown("---")

selected_line = "All"
selected_shift = "All"
selected_machine = None
selected_defect_line = "All"
selected_product = "All"
init_chat_state()

filtered_pm = pm_df.copy()
selected_row = pm_df.iloc[0]

if module == "Predictive Maintenance":
    st.sidebar.markdown("### Predictive Maintenance Filters")
    line_options = ["All"] + sorted(pm_df["production_line"].astype(str).unique().tolist())
    shift_options = ["All"] + sorted(pm_df["shift"].astype(str).unique().tolist())
    selected_line = st.sidebar.selectbox("Production Line", line_options)
    selected_shift = st.sidebar.selectbox("Shift", shift_options)
    if selected_line != "All":
        filtered_pm = filtered_pm[filtered_pm["production_line"] == selected_line]
    if selected_shift != "All":
        filtered_pm = filtered_pm[filtered_pm["shift"] == selected_shift]
    if filtered_pm.empty:
        filtered_pm = pm_df.copy()
    selected_machine = st.sidebar.selectbox("Select Machine", filtered_pm["machine_id"].astype(str).unique().tolist())
    selected_row = filtered_pm[filtered_pm["machine_id"] == selected_machine].iloc[0]

    st.sidebar.markdown("---")
    st.sidebar.markdown("### Simulation")
    sim_temp = st.sidebar.slider("Temperature (°C)", 40.0, 110.0, float(selected_row["temperature_c"]), 0.1)
    sim_vibration = st.sidebar.slider("Vibration (mm/s)", 0.0, 15.0, float(selected_row["vibration_mm_s"]), 0.1)
    sim_pressure = st.sidebar.slider("Pressure (psi)", 50.0, 150.0, float(selected_row["pressure_psi"]), 0.1)
    sim_current = st.sidebar.slider("Current (A)", 5.0, 80.0, float(selected_row["current_a"]), 0.1)
    sim_hours = st.sidebar.slider("Operating Hours / Day", 1.0, 24.0, float(selected_row["operating_hours_per_day"]), 0.1)
else:
    sim_temp = float(selected_row["temperature_c"])
    sim_vibration = float(selected_row["vibration_mm_s"])
    sim_pressure = float(selected_row["pressure_psi"])
    sim_current = float(selected_row["current_a"])
    sim_hours = float(selected_row["operating_hours_per_day"])

if module == "Defect Detection":
    st.sidebar.markdown("### Defect Detection Filters")
    defect_line_options = ["All"] + sorted(defect_df["production_line"].astype(str).unique().tolist())
    selected_defect_line = st.sidebar.selectbox("Inspection Line", defect_line_options)

if module == "Demand Forecasting":
    st.sidebar.markdown("### Demand Forecasting Filters")
    if not demand_df.empty:
        product_options = ["All"] + sorted(demand_df["product_id"].astype(str).unique().tolist())
        selected_product = st.sidebar.selectbox("Product", product_options)

if module == "Executive Overview":
    st.sidebar.info("Executive Overview shows platform-level KPIs across all modules.")

filtered_defect_df = defect_df.copy()
if selected_defect_line != "All":
    filtered_defect_df = filtered_defect_df[filtered_defect_df["production_line"] == selected_defect_line]

filtered_demand_df = demand_df.copy()
if selected_product != "All" and not demand_df.empty:
    filtered_demand_df = filtered_demand_df[filtered_demand_df["product_id"] == selected_product]

sim_probability = calc_pm_probability(pd.Series({
    "temperature_c": sim_temp, "vibration_mm_s": sim_vibration, "pressure_psi": sim_pressure,
    "current_a": sim_current, "operating_hours_per_day": sim_hours
}))
sim_risk = risk_band(sim_probability)
sim_cost = round(sim_probability * 10000, 0)

# =====================================================================
# HEADER
# =====================================================================
render_topbar(module)
st.markdown(
    f"""
    <div class="hero-band">
        <strong>Executive Summary:</strong>
        Platform Health Score is <strong>{platform_health_score}</strong>/100.
        Predictive Maintenance is <strong>{status_badge_text(pm_status)}</strong>,
        Quality AI is <strong>{status_badge_text(defect_status)}</strong>,
        and Demand Forecasting is <strong>{status_badge_text(forecast_status)}</strong>.
    </div>
    """,
    unsafe_allow_html=True,
)

# =====================================================================
# EXECUTIVE OVERVIEW
# =====================================================================
if module == "Executive Overview":
    production_today = int(filtered_defect_df["units_checked"].sum())
    energy_today = round(1.42 + ((100 - overall_pm_risk) / 100) * 0.12 + max(forecast_accuracy - 70, 0) * 0.002, 2)
    oee_score = round(min(99.5, platform_health_score), 1)
    availability_score = round(100 - overall_pm_risk, 1)
    performance_score = round(min(99.5, 88 + max(forecast_accuracy - 80, 0) * 0.12), 1)
    quality_score = round(quality_yield, 1)
    oee_spark = [oee_score - 5, oee_score - 2, oee_score - 4, oee_score - 1, oee_score - 3, oee_score, oee_score + 1, oee_score + 0.5]
    avail_spark = [availability_score - 4, availability_score - 2, availability_score - 3, availability_score - 1, availability_score - 2, availability_score, availability_score + 1, availability_score + 0.5]
    perf_spark = [performance_score - 4, performance_score - 2, performance_score - 3, performance_score - 1, performance_score - 2, performance_score, performance_score + 1, performance_score + 0.5]
    qual_spark = [quality_score - 1.5, quality_score - 1.0, quality_score - 1.2, quality_score - 0.8, quality_score - 0.6, quality_score - 0.3, quality_score - 0.2, quality_score]
    prod_spark = [production_today * v for v in [0.84, 0.88, 0.86, 0.91, 0.95, 0.93, 0.97, 1.0]]
    energy_spark = [energy_today * v for v in [0.86, 0.88, 0.92, 0.91, 0.95, 0.96, 0.98, 1.0]]

    st.markdown('<div class="section-title">Operations Control Tower</div>', unsafe_allow_html=True)

    # Top KPI row with gauge + metrics
    gauge_col, k1, k2, k3, k4, k5 = st.columns([1.0, 1, 1, 1, 1, 1])
    with gauge_col:
        st.markdown(gauge_panel_html("Overall OEE", oee_score, "#34d399", "OEE", status=overall_status), unsafe_allow_html=True)
    with k1:
        metric_card("Availability", f"{availability_score:.1f}%", f"vs yesterday {availability_score - 0.8:+.1f}%", accent="#3b82f6", spark_values=avail_spark)
    with k2:
        metric_card("Performance", f"{performance_score:.1f}%", f"vs yesterday {performance_score - 0.6:+.1f}%", accent="#fbbf24", spark_values=perf_spark)
    with k3:
        metric_card("Quality", f"{quality_score:.1f}%", f"vs yesterday {quality_score - 0.3:+.1f}%", accent="#a78bfa", spark_values=qual_spark)
    with k4:
        metric_card("Production Today", f"{production_today:,}", "Units", accent="#22d3ee", spark_values=prod_spark)
    with k5:
        metric_card("Energy Today", f"{energy_today:.2f}", "MWh", accent="#34d399", spark_values=energy_spark)

    left, center, right = st.columns([1.12, 1.08, 1.0], gap="large")

    with left:
        st.markdown('<div class="panel-card"><div class="panel-title-row"><div class="panel-title">Live Production Line</div><div class="panel-live">Live</div></div>', unsafe_allow_html=True)
        if PLOTLY_AVAILABLE:
            live_df = pd.DataFrame({
                "time": pd.date_range("2025-01-01 06:00", periods=10, freq="45min"),
                "actual": np.array([420, 380, 360, 390, 455, 470, 510, 495, 520, 535]),
                "target": np.array([430, 430, 430, 440, 450, 460, 470, 480, 490, 500]),
            })
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=live_df["time"], y=live_df["target"], mode="lines", name="Target", line=dict(color="#9ec5ff", dash="dash")))
            fig.add_trace(go.Scatter(x=live_df["time"], y=live_df["actual"], mode="lines+markers", name="Actual", line=dict(color="#3b82f6", width=3)))
            st.plotly_chart(plotly_base_layout(fig, 300), use_container_width=True)
        else:
            st.info("Plotly is not installed, so the live production chart is unavailable.")
        line_summary = pd.DataFrame({"Line": ["Line 1", "Line 2", "Line 3", "Line 4"], "Status": ["Live", "Live", "Live", "Live"], "Output": ["1.2K", "1.0K", "1.1K", "0.9K"]})
        st.dataframe(line_summary, use_container_width=True, hide_index=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with center:
        st.markdown('<div class="panel-card"><div class="panel-title-row"><div class="panel-title">Real-time Production Metrics</div><div class="panel-live">Live</div></div>', unsafe_allow_html=True)
        if PLOTLY_AVAILABLE:
            metrics_df = pd.DataFrame({
                "time": pd.date_range("2025-01-01 06:00", periods=10, freq="45min"),
                "target": np.array([750, 750, 750, 760, 760, 770, 770, 775, 775, 780]),
                "actual": np.array([480, 430, 360, 410, 540, 585, 620, 655, 700, 740]),
                "trend": np.array([470, 440, 390, 430, 520, 560, 600, 640, 690, 760]),
            })
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=metrics_df["time"], y=metrics_df["target"], mode="lines", name="Target", line=dict(color="#9ec5ff", dash="dash")))
            fig.add_trace(go.Scatter(x=metrics_df["time"], y=metrics_df["actual"], mode="lines+markers", name="Actual", line=dict(color="#3b82f6", width=3)))
            fig.add_trace(go.Scatter(x=metrics_df["time"], y=metrics_df["trend"], mode="lines", name="Trend", line=dict(color="#34d399", width=3)))
            st.plotly_chart(plotly_base_layout(fig, 300), use_container_width=True)
        else:
            st.info("Plotly is not installed, so the production metrics chart is unavailable.")
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            metric_card("Cycle Time", "45.2s", "↓ 4.2s", accent="#34d399")
        with m2:
            metric_card("Throughput", "312/h", "↑ 18", accent="#3b82f6")
        with m3:
            metric_card("Reject Rate", "0.48%", "↓ 0.12%", accent="#fbbf24")
        with m4:
            metric_card("Downtime", "18 min", "↓ 7 min", accent="#f87171")
        st.markdown("</div>", unsafe_allow_html=True)

    with right:
        st.markdown('<div class="panel-card"><div class="panel-title-row"><div class="panel-title">AI Quality Inspection</div><div class="panel-live">Live</div></div>', unsafe_allow_html=True)
        if defect_image and defect_image.exists():
            st.image(str(defect_image), use_container_width=True)
        else:
            st.info("No inspection image found in the repository.")
        q1, q2, q3 = st.columns(3)
        with q1:
            metric_card("Inspected", f"{production_today:,}", "Units", accent="#22d3ee")
        with q2:
            metric_card("OK", f"{int(production_today * (quality_yield / 100)):,}", f"{quality_yield:.1f}%", accent="#34d399")
        with q3:
            metric_card("Defects", f"{int(production_today * (overall_defect_rate / 100)):,}", f"{overall_defect_rate:.1f}%", accent="#f87171")
        st.markdown('<div class="kpi-card metric-compact" style="--accent:#a78bfa; margin-top:0.8rem;"><div class="kpi-label">Model Confidence</div><div class="kpi-value">98.7%</div><div class="kpi-sub">Vision model accuracy</div></div>', unsafe_allow_html=True)

    st.markdown('<div class="section-title">Operational Signals</div>', unsafe_allow_html=True)
    lower_left, lower_right = st.columns([1.15, 1.0], gap="large")
    with lower_left:
        st.markdown('<div class="panel-card"><div class="panel-title-row"><div class="panel-title">Predictive Maintenance</div><div class="panel-live">Live</div></div>', unsafe_allow_html=True)
        pm_view = pm_df.sort_values("failure_probability", ascending=False)[["machine_id", "failure_probability", "risk_level", "production_line"]].head(5).copy()
        pm_view["failure_probability"] = (pm_view["failure_probability"] * 100).round(1).astype(str) + "%"
        st.dataframe(pm_view, use_container_width=True, hide_index=True)
        st.markdown("</div>", unsafe_allow_html=True)
    with lower_right:
        st.markdown('<div class="panel-card"><div class="panel-title-row"><div class="panel-title">AI Alerts</div><div class="panel-tag">View All</div></div>', unsafe_allow_html=True)
        alerts = pd.DataFrame([
            {"Time": "10:32 AM", "Alert": "Motor-04 vibration exceeds threshold", "Severity": "High"},
            {"Time": "10:28 AM", "Alert": "Quality issue detected in Line 2", "Severity": "Medium"},
            {"Time": "10:21 AM", "Alert": "Energy consumption anomaly detected", "Severity": "Medium"},
            {"Time": "10:15 AM", "Alert": "Preventive maintenance due", "Severity": "Low"},
        ])
        st.dataframe(alerts, use_container_width=True, hide_index=True)
        st.markdown("</div>", unsafe_allow_html=True)

# =====================================================================
# PREDICTIVE MAINTENANCE
# =====================================================================
elif module == "Predictive Maintenance":
    st.markdown('<div class="section-title">Predictive Maintenance</div>', unsafe_allow_html=True)
    machine_status = "Risk" if sim_risk == "High" else "Watch" if sim_risk == "Medium" else "Good"
    risk_accent = "#f87171" if sim_risk == "High" else "#fbbf24" if sim_risk == "Medium" else "#34d399"

    st.markdown(
        f"""
        <div class="exec-banner">
            <strong>Executive Summary:</strong>
            Machine <strong>{selected_machine}</strong> has a predicted failure probability of
            <strong>{sim_probability * 100:.2f}%</strong>, categorized as
            <strong>{sim_risk}</strong> risk. Estimated downtime exposure is
            <strong>SGD {sim_cost:,.0f}</strong>.
        </div>
        """,
        unsafe_allow_html=True,
    )

    g_col, c1, c2, c3 = st.columns([0.85, 1, 1, 1])
    with g_col:
        st.markdown(
            f'<div class="panel-card" style="text-align:center;">'
            '<div class="panel-title-row" style="justify-content:center;"><div class="panel-title">Failure Risk</div></div>'
            f'{gauge_ring_svg(sim_probability * 100, color=risk_accent, label=selected_machine)}'
            f'<div class="kpi-sub" style="margin-top:0.5rem;">{sim_risk} Risk · {selected_row["production_line"]}</div>'
            '</div>',
            unsafe_allow_html=True,
        )
    with c1:
        metric_card("Machine Status", status_badge_text(machine_status), f"{selected_machine}", status=machine_status)
    with c2:
        metric_card("Failure Probability", f"{sim_probability * 100:.2f}%", f"Risk band: {sim_risk}")
    with c3:
        metric_card("Downtime Cost", f"SGD {sim_cost:,.0f}", "Business exposure")

    d1, d2 = st.columns([1.15, 1])
    with d1:
        st.markdown("#### Selected Machine Details")
        detail_df = pd.DataFrame({
            "Attribute": ["Machine ID", "Plant", "Production Line", "Shift", "Operating Hours / Day", "Temperature (°C)", "Vibration (mm/s)", "Pressure (psi)", "Current (A)"],
            "Value": [selected_machine, selected_row["plant"], selected_row["production_line"], selected_row["shift"], sim_hours, sim_temp, sim_vibration, sim_pressure, sim_current],
        })
        st.dataframe(detail_df, use_container_width=True, hide_index=True)

    with d2:
        st.markdown("#### Recommended Action")
        if sim_risk == "High":
            st.error("Immediate maintenance inspection recommended. High probability of failure.")
        elif sim_risk == "Medium":
            st.warning("Monitor closely and schedule maintenance in next cycle.")
        else:
            st.success("Operating within acceptable range. Continue normal monitoring.")
        st.markdown(
            f"""
- **Prediction Class:** {"1 (Potential Failure)" if sim_probability >= 0.5 else "0 (Normal)"}  
- **Risk Level:** {sim_risk}  
- **Estimated Downtime Cost:** SGD {sim_cost:,.0f}  
- **Business Interpretation:** {"Potential production disruption" if sim_probability >= 0.5 else "Acceptable operating profile"}  
"""
        )

    if PLOTLY_AVAILABLE:
        st.markdown("#### Machine Risk Driver Profile")
        risk_driver_df = pd.DataFrame({
            "Parameter": ["Temperature", "Vibration", "Pressure", "Current", "Operating Hours"],
            "Value": [sim_temp, sim_vibration, sim_pressure, sim_current, sim_hours],
        })
        fig = px.bar(risk_driver_df, x="Parameter", y="Value", text="Value")
        st.plotly_chart(plotly_base_layout(fig, 360), use_container_width=True)

        st.markdown("#### Portfolio Risk by Machine")
        pm_rank = filtered_pm.sort_values("failure_probability", ascending=False)[["machine_id", "failure_probability", "production_line"]].head(12)
        fig2 = px.bar(pm_rank, x="machine_id", y="failure_probability", color="production_line", text="failure_probability")
        st.plotly_chart(plotly_base_layout(fig2, 400), use_container_width=True)

# =====================================================================
# DEFECT DETECTION
# =====================================================================
elif module == "Defect Detection":
    current_defect_rate = filtered_defect_df["defect_rate_pct"].mean()
    current_quality_yield = 100 - current_defect_rate
    current_defect_status = traffic_status(current_defect_rate, 1.5, 2.8, reverse=True)

    st.markdown('<div class="section-title">AI Quality Inspection</div>', unsafe_allow_html=True)
    st.markdown(
        f"""
        <div class="exec-banner">
            <strong>Executive Summary:</strong>
            Current average defect rate is <strong>{current_defect_rate:.2f}%</strong>,
            translating to an estimated quality yield of <strong>{current_quality_yield:.2f}%</strong>.
            Overall module status is <strong>{status_badge_text(current_defect_status)}</strong>.
        </div>
        """,
        unsafe_allow_html=True,
    )

    g_col, c1, c2, c3 = st.columns([0.85, 1, 1, 1])
    with g_col:
        st.markdown(
            f'<div class="panel-card" style="text-align:center;">'
            '<div class="panel-title-row" style="justify-content:center;"><div class="panel-title">Quality Yield</div></div>'
            f'{gauge_ring_svg(current_quality_yield, color="#34d399", label="Yield")}'
            f'<div class="kpi-sub {status_class(current_defect_status)}" style="margin-top:0.5rem;">{status_badge_text(current_defect_status)}</div>'
            '</div>',
            unsafe_allow_html=True,
        )
    with c1:
        metric_card("Defect Rate", f"{current_defect_rate:.2f}%", "Avg across batches")
    with c2:
        metric_card("Units Checked", f"{int(filtered_defect_df['units_checked'].sum()):,}", "Inspection coverage", accent="#22d3ee")
    with c3:
        metric_card("Defects Found", f"{int(filtered_defect_df['defects_found'].sum()):,}", "Detected issues", accent="#f87171")

    if defect_image and defect_image.exists():
        st.markdown("#### Sample Inspection Image")
        st.image(str(defect_image), use_container_width=True)
    else:
        st.info("No defect sample image found. Add a PNG/JPG into the defect detection folder if you want it shown here.")

    if PLOTLY_AVAILABLE:
        st.markdown("#### Defect Trend")
        defect_daily = filtered_defect_df.groupby("date", as_index=False)["defect_rate_pct"].mean()
        fig = px.line(defect_daily, x="date", y="defect_rate_pct")
        st.plotly_chart(plotly_base_layout(fig, 340), use_container_width=True)

        st.markdown("#### Defect Rate by Production Line")
        line_df = filtered_defect_df.groupby("production_line", as_index=False)["defect_rate_pct"].mean()
        fig2 = px.bar(line_df, x="production_line", y="defect_rate_pct", text="defect_rate_pct")
        st.plotly_chart(plotly_base_layout(fig2, 340), use_container_width=True)

    st.markdown("#### Quality Management Interpretation")
    st.markdown("""
- **Business Use Case:** Reduce manual inspection effort and defect leakage.
- **Operational Value:** Earlier detection improves yield and reduces rework.
- **Leadership Signal:** Defect trend should be monitored alongside line performance and scrap cost.
""")

# =====================================================================
# DEMAND FORECASTING
# =====================================================================
elif module == "Demand Forecasting":
    current_forecast_accuracy = filtered_demand_df["accuracy_pct"].mean() if not filtered_demand_df.empty else 0
    current_inventory_impact = max(0, round((current_forecast_accuracy - 70) * 0.45, 1))
    current_forecast_status = traffic_status(current_forecast_accuracy, 88, 78)
    avg_actual_demand = filtered_demand_df["actual_demand"].mean() if "actual_demand" in filtered_demand_df.columns and not filtered_demand_df.empty else 0
    avg_forecast_demand = filtered_demand_df["forecast_demand"].mean() if "forecast_demand" in filtered_demand_df.columns and not filtered_demand_df.empty else 0

    st.markdown('<div class="section-title">Demand Forecasting</div>', unsafe_allow_html=True)
    st.markdown(
        f"""
        <div class="exec-banner">
            <strong>Executive Summary:</strong>
            Current forecast accuracy is <strong>{current_forecast_accuracy:.2f}%</strong>,
            with estimated planning and inventory benefit of <strong>{current_inventory_impact:.1f}%</strong>.
            Overall module status is <strong>{status_badge_text(current_forecast_status)}</strong>.
        </div>
        """,
        unsafe_allow_html=True,
    )

    g_col, c1, c2, c3 = st.columns([0.85, 1, 1, 1])
    with g_col:
        st.markdown(gauge_panel_html("Forecast Accuracy", current_forecast_accuracy, "#3b82f6", "Accuracy", status=current_forecast_status), unsafe_allow_html=True)
    with c1:
        metric_card("Avg Actual Demand", f"{avg_actual_demand:.0f}", "Across periods", accent="#34d399")
    with c2:
        metric_card("Avg Forecast", f"{avg_forecast_demand:.0f}", "Model output", accent="#22d3ee")
    with c3:
        metric_card("Planning Gain", f"{current_inventory_impact:.1f}%", "Estimated impact", accent="#a78bfa")

    if PLOTLY_AVAILABLE and not filtered_demand_df.empty:
        st.markdown("#### Actual vs Forecast Demand")
        trend_df = filtered_demand_df.groupby("date", as_index=False)[["actual_demand", "forecast_demand"]].sum()
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=trend_df["date"], y=trend_df["actual_demand"], mode="lines+markers", name="Actual Demand"))
        fig.add_trace(go.Scatter(x=trend_df["date"], y=trend_df["forecast_demand"], mode="lines+markers", name="Forecast Demand"))
        st.plotly_chart(plotly_base_layout(fig, 360), use_container_width=True)

        st.markdown("#### Product-Level Forecast Accuracy")
        product_summary = filtered_demand_df.groupby("product_id", as_index=False)["accuracy_pct"].mean()
        fig2 = px.bar(product_summary, x="product_id", y="accuracy_pct", text="accuracy_pct")
        st.plotly_chart(plotly_base_layout(fig2, 340), use_container_width=True)

    st.markdown("#### Forecasting Management Interpretation")
    st.markdown("""
- **Business Use Case:** Improve production planning and inventory alignment.
- **Operational Value:** Better forecast accuracy reduces stock imbalance and schedule volatility.
- **Leadership Signal:** Forecast performance should be reviewed alongside service level and inventory days.
""")

# =====================================================================
# AI COPILOT
# =====================================================================
elif module == "AI Copilot":
    st.markdown('<div class="section-title">AI Copilot</div>', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="hero-band">
            <strong>Chat with your manufacturing assistant.</strong>
            Ask about downtime, quality, planning, or any KPI on the dashboard. The assistant keeps
            conversation memory like ChatGPT and can use OpenAI when an API key is available.
        </div>
        """,
        unsafe_allow_html=True,
    )

    chat_col, helper_col = st.columns([1.45, 0.75], gap="large")
    with helper_col:
        st.markdown('<div class="panel-card"><div class="panel-title-row"><div class="panel-title">Assistant Mode</div><div class="panel-live">Ready</div></div><div class="small-note">Choose a quick prompt or type your own question below.</div></div>', unsafe_allow_html=True)
        if get_openai_api_key() and OPENAI_AVAILABLE:
            st.success("OpenAI connected. Responses will use ChatGPT-style generation.")
        else:
            st.info("No OpenAI key found. The app is using the offline copilot fallback.")
        if st.button("Clear chat", use_container_width=True):
            st.session_state.copilot_messages = st.session_state.copilot_messages[:1]
            st.rerun()
        st.markdown("#### Quick prompts")
        quick_prompts = ["What is the platform health score?", "Which module is most at risk?", "How can we reduce downtime?", "What should I focus on this week?"]
        for prompt in quick_prompts:
            if st.button(prompt, use_container_width=True, key=f"prompt_{prompt}"):
                st.session_state.copilot_messages.append({"role": "user", "content": prompt})
                reply, _, _ = get_chat_reply(st.session_state.copilot_messages)
                st.session_state.copilot_messages.append({"role": "assistant", "content": reply})
                st.rerun()

    with chat_col:
        st.markdown('<div class="panel-card">', unsafe_allow_html=True)
        for message in st.session_state.copilot_messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
        user_prompt = st.chat_input("Ask anything about the manufacturing platform...")
        if user_prompt:
            st.session_state.copilot_messages.append({"role": "user", "content": user_prompt})
            reply, used_openai, source_label = get_chat_reply(st.session_state.copilot_messages)
            st.session_state.copilot_messages.append({"role": "assistant", "content": reply})
            st.session_state.copilot_source = source_label
            st.session_state.copilot_used_openai = used_openai
            st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)

# =====================================================================
# DIGITAL TWIN
# =====================================================================
elif module == "Digital Twin":
    page_banner("Digital Twin", "Virtual plant view, live asset sync, and simulation readiness across production lines.")
    render_info_grid([
        {"label": "Twin Fidelity", "value": "96.8%", "subtext": "Model sync confidence", "accent": "#3b82f6"},
        {"label": "Active Assets", "value": f"{len(pm_df):,}", "subtext": "Connected machines", "accent": "#34d399"},
        {"label": "Anomalies", "value": "4", "subtext": "Requires review", "accent": "#fbbf24"},
        {"label": "Plant Coverage", "value": "100%", "subtext": "All lines mapped", "accent": "#a78bfa"},
    ])
    left, right = st.columns([1.05, 0.95], gap="large")
    with left:
        st.markdown("#### Twin Status Map")
        twin_df = pd.DataFrame({"Zone": ["Line A", "Line B", "Line C", "Warehouse", "Utilities"], "Status": ["Live", "Live", "Watch", "Live", "Live"], "Model Drift": ["1.1%", "1.6%", "3.8%", "0.9%", "1.3%"]})
        st.dataframe(twin_df, use_container_width=True, hide_index=True)
    with right:
        st.markdown("#### Twin Insights")
        st.markdown("""
- Simulation engine can mirror machine risk before production impact.
- Asset behavior is aligned to maintenance and quality data.
- This panel is ideal for what-if analysis and scenario planning.
""")
        if PLOTLY_AVAILABLE:
            fig = px.bar(pd.DataFrame({"Area": ["Machines", "Lines", "Warehouses", "Utilities"], "Coverage": [98, 95, 92, 90]}), x="Area", y="Coverage", text="Coverage")
            st.plotly_chart(plotly_base_layout(fig, 320), use_container_width=True)

# =====================================================================
# ENERGY MANAGEMENT
# =====================================================================
elif module == "Energy Management":
    page_banner("Energy Management", "Track energy cost, usage patterns, and efficiency opportunities across the plant.")
    render_info_grid([
        {"label": "Current Power", "value": "1.42 MW", "subtext": "Live demand", "accent": "#34d399"},
        {"label": "Energy Today", "value": "34.2 MWh", "subtext": "Plant consumption", "accent": "#3b82f6"},
        {"label": "Peak Today", "value": "1.78 MW", "subtext": "Maximum draw", "accent": "#fbbf24"},
        {"label": "Energy Cost", "value": "SGD 8,240", "subtext": "Estimated daily", "accent": "#f87171"},
    ])
    left, right = st.columns([1.1, 0.9], gap="large")
    with left:
        st.markdown("#### Energy Trend")
        if PLOTLY_AVAILABLE:
            energy_df = pd.DataFrame({"time": pd.date_range("2025-01-01 06:00", periods=10, freq="45min"), "usage": [0.52, 0.64, 0.71, 0.93, 1.02, 1.11, 1.15, 1.08, 0.97, 0.89]})
            fig = px.line(energy_df, x="time", y="usage")
            st.plotly_chart(plotly_base_layout(fig, 320), use_container_width=True)
    with right:
        render_simple_table("Energy Actions", [
            {"Action": "Shift peak loads", "Impact": "High"},
            {"Action": "Optimize idle time", "Impact": "Medium"},
            {"Action": "Tune compressed air", "Impact": "Medium"},
            {"Action": "Review HVAC schedule", "Impact": "High"},
        ])

# =====================================================================
# INVENTORY MANAGEMENT
# =====================================================================
elif module == "Inventory Management":
    page_banner("Inventory Management", "Monitor stock health, reorder signals, and forecast alignment.")
    render_info_grid([
        {"label": "Stock Coverage", "value": "18 days", "subtext": "Average coverage", "accent": "#3b82f6"},
        {"label": "On-hand SKUs", "value": "248", "subtext": "Tracked items", "accent": "#34d399"},
        {"label": "Reorder Alerts", "value": "12", "subtext": "Need replenishment", "accent": "#fbbf24"},
        {"label": "Service Level", "value": "98.4%", "subtext": "Fill rate proxy", "accent": "#a78bfa"},
    ])
    st.markdown("#### Inventory Snapshot")
    inv_df = pd.DataFrame({"SKU": ["P-100", "P-200", "P-300", "P-400"], "On Hand": [1240, 860, 430, 1080], "Reorder Point": [900, 750, 500, 800], "Status": ["Healthy", "Watch", "Low", "Healthy"]})
    st.dataframe(inv_df, use_container_width=True, hide_index=True)

# =====================================================================
# SAFETY MONITORING
# =====================================================================
elif module == "Safety Monitoring":
    page_banner("Safety Monitoring", "Track incidents, compliance, and high-risk conditions before they become events.")
    render_info_grid([
        {"label": "Safety Score", "value": "97.2%", "subtext": "Overall compliance", "accent": "#34d399"},
        {"label": "Incidents", "value": "1", "subtext": "Last 30 days", "accent": "#f87171"},
        {"label": "PPE Compliance", "value": "99.1%", "subtext": "Observed checks", "accent": "#3b82f6"},
        {"label": "High Risk Zones", "value": "2", "subtext": "Review required", "accent": "#fbbf24"},
    ])
    render_simple_table("Recent Safety Events", [
        {"Time": "09:42 AM", "Event": "Forklift route blocked", "Severity": "Medium"},
        {"Time": "11:10 AM", "Event": "PPE reminder issued", "Severity": "Low"},
        {"Time": "01:05 PM", "Event": "High temperature zone alert", "Severity": "Medium"},
    ])

# =====================================================================
# REPORTS & ANALYTICS
# =====================================================================
elif module == "Reports & Analytics":
    page_banner("Reports & Analytics", "Executive reporting view for trends, KPIs, and business performance.")
    render_info_grid([
        {"label": "Reports Generated", "value": "28", "subtext": "This month", "accent": "#3b82f6"},
        {"label": "Dashboard KPIs", "value": "24", "subtext": "Tracked metrics", "accent": "#34d399"},
        {"label": "Open Insights", "value": "7", "subtext": "Actionable items", "accent": "#fbbf24"},
        {"label": "Refresh Cadence", "value": "5 min", "subtext": "Auto update", "accent": "#a78bfa"},
    ])
    if PLOTLY_AVAILABLE:
        report_df = pd.DataFrame({"Area": ["Reliability", "Quality", "Planning", "Energy"], "Score": [round(100 - overall_pm_risk, 1), round(quality_yield, 1), round(forecast_accuracy, 1), 92.4]})
        fig = px.bar(report_df, x="Area", y="Score", text="Score")
        st.plotly_chart(plotly_base_layout(fig, 360), use_container_width=True)
    render_simple_table("Executive Summary Table", [
        {"Module": "Maintenance", "Status": pm_status, "Owner": "Reliability"},
        {"Module": "Quality", "Status": defect_status, "Owner": "Quality"},
        {"Module": "Planning", "Status": forecast_status, "Owner": "Supply Chain"},
    ])

# =====================================================================
# ALERTS CENTER
# =====================================================================
elif module == "Alerts Center":
    page_banner("Alerts Center", "Central view for operational alerts, notifications, and escalations.")
    render_info_grid([
        {"label": "Critical", "value": "2", "subtext": "Immediate action", "accent": "#f87171"},
        {"label": "Warnings", "value": "6", "subtext": "Monitor closely", "accent": "#fbbf24"},
        {"label": "Info", "value": "9", "subtext": "Routine updates", "accent": "#3b82f6"},
        {"label": "Ack Rate", "value": "94%", "subtext": "Reviewed alerts", "accent": "#34d399"},
    ])
    alerts_df = pd.DataFrame([
        {"Time": "10:32 AM", "Alert": "Motor-04 vibration exceeds threshold", "Severity": "High"},
        {"Time": "10:28 AM", "Alert": "Quality issue detected in Line 2", "Severity": "Medium"},
        {"Time": "10:21 AM", "Alert": "Energy consumption anomaly detected", "Severity": "Medium"},
        {"Time": "10:15 AM", "Alert": "Preventive maintenance due", "Severity": "Low"},
    ])
    st.dataframe(alerts_df, use_container_width=True, hide_index=True)

# =====================================================================
# USER MANAGEMENT
# =====================================================================
elif module == "User Management":
    page_banner("User Management", "Manage access, roles, and visibility across the platform.")
    render_info_grid([
        {"label": "Active Users", "value": "24", "subtext": "Current accounts", "accent": "#3b82f6"},
        {"label": "Admins", "value": "3", "subtext": "Full access", "accent": "#fbbf24"},
        {"label": "Operators", "value": "15", "subtext": "Daily users", "accent": "#34d399"},
        {"label": "Guests", "value": "6", "subtext": "Read-only", "accent": "#a78bfa"},
    ])
    user_df = pd.DataFrame([
        {"User": "Admin", "Role": "Administrator", "Status": "Active"},
        {"User": "Plant Manager", "Role": "Manager", "Status": "Active"},
        {"User": "QA Lead", "Role": "Quality", "Status": "Active"},
        {"User": "Viewer", "Role": "Read-only", "Status": "Invited"},
    ])
    st.dataframe(user_df, use_container_width=True, hide_index=True)

# =====================================================================
# SYSTEM SETTINGS
# =====================================================================
elif module == "System Settings":
    page_banner("System Settings", "Tune platform preferences, alert thresholds, and refresh behavior.")
    render_info_grid([
        {"label": "Auto Refresh", "value": "On", "subtext": "5 minute cycle", "accent": "#34d399"},
        {"label": "Alert Threshold", "value": "Medium", "subtext": "Default severity", "accent": "#fbbf24"},
        {"label": "Theme", "value": "Dark", "subtext": "Control room style", "accent": "#3b82f6"},
        {"label": "Data Sync", "value": "Enabled", "subtext": "Live updates", "accent": "#a78bfa"},
    ])
    settings_df = pd.DataFrame([
        {"Setting": "Refresh interval", "Value": "5 min"},
        {"Setting": "Default module", "Value": "Real-time Overview"},
        {"Setting": "Notifications", "Value": "Enabled"},
        {"Setting": "API access", "Value": "OpenAI optional"},
    ])
    st.dataframe(settings_df, use_container_width=True, hide_index=True)

# =====================================================================
# FOOTER
# =====================================================================
st.markdown("---")
st.markdown(
    "<div class='footer'><span class='footer-brand'>Enterprise AI Platform</span> · Smart Manufacturing Control Tower · "
    "CIO-led portfolio across reliability, quality & planning</div>",
    unsafe_allow_html=True,
)
