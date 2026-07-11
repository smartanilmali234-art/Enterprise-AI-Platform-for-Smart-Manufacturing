import numpy as np
import pandas as pd
import os
import streamlit as st
from pathlib import Path
from datetime import datetime

# Optional plotting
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


# -----------------------------
# Page config
# -----------------------------
st.set_page_config(
    page_title="Enterprise AI Platform for Smart Manufacturing",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -----------------------------
# Styling
# -----------------------------
st.markdown("""
<style>
html, body, [class*="css"] {
    background: radial-gradient(circle at top left, #132238 0%, #0a1220 40%, #060b14 100%);
    color: #e5eefc;
}

header[data-testid="stHeader"] {
    background: rgba(9, 16, 28, 0.8);
}

div[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0c1728 0%, #0a1322 100%);
    border-right: 1px solid rgba(148, 163, 184, 0.12);
}

div[data-testid="stSidebar"] * {
    color: #e7efff;
}

.block-container {
    padding-top: 1rem;
    padding-bottom: 2rem;
    padding-left: 1.4rem;
    padding-right: 1.4rem;
}

.topbar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 1rem;
    background: rgba(12, 20, 33, 0.88);
    border: 1px solid rgba(148, 163, 184, 0.16);
    border-radius: 18px;
    padding: 0.85rem 1rem;
    margin-bottom: 1rem;
    box-shadow: 0 14px 50px rgba(0, 0, 0, 0.28);
}

.topbar-left {
    display: flex;
    align-items: center;
    gap: 0.9rem;
}

.brand-badge {
    width: 2.7rem;
    height: 2.7rem;
    border-radius: 0.9rem;
    display: grid;
    place-items: center;
    background: linear-gradient(145deg, rgba(79, 141, 245, 0.26), rgba(103, 228, 128, 0.18));
    border: 1px solid rgba(79, 141, 245, 0.35);
    color: #9ed0ff;
    font-size: 1.1rem;
    font-weight: 700;
}

.topbar-title {
    font-size: 1.1rem;
    font-weight: 700;
    line-height: 1.1;
}

.topbar-subtitle {
    color: #8fa3bf;
    font-size: 0.84rem;
    margin-top: 0.15rem;
}

.topbar-right {
    display: flex;
    align-items: center;
    gap: 0.75rem;
    color: #d9e6f7;
    flex-wrap: wrap;
}

.pill {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    padding: 0.42rem 0.75rem;
    border-radius: 999px;
    background: rgba(255, 255, 255, 0.04);
    border: 1px solid rgba(148, 163, 184, 0.18);
    font-size: 0.85rem;
}

.pill.live::before {
    content: "";
    width: 0.55rem;
    height: 0.55rem;
    border-radius: 50%;
    background: #67e480;
    box-shadow: 0 0 10px rgba(103, 228, 128, 0.9);
}

.avatar {
    width: 2rem;
    height: 2rem;
    border-radius: 50%;
    display: inline-grid;
    place-items: center;
    background: #2d4364;
    color: #eaf2ff;
    font-weight: 700;
}

.hero-band {
    background: linear-gradient(90deg, rgba(13, 23, 39, 0.98), rgba(15, 28, 48, 0.92));
    border: 1px solid rgba(148, 163, 184, 0.16);
    border-radius: 18px;
    padding: 1rem 1.1rem;
    margin-bottom: 1rem;
}

.exec-banner {
    background: linear-gradient(90deg, rgba(13, 23, 39, 0.98), rgba(15, 28, 48, 0.92));
    border: 1px solid rgba(148, 163, 184, 0.16);
    border-radius: 18px;
    padding: 1rem 1.1rem;
    margin-bottom: 1rem;
}

.hero-band strong {
    color: #f4f8ff;
}

.section-title {
    font-size: 1.02rem;
    font-weight: 700;
    margin-top: 0.8rem;
    margin-bottom: 0.8rem;
    letter-spacing: 0.01em;
    color: #f4f8ff;
}

.panel-card {
    background: linear-gradient(180deg, rgba(18, 27, 41, 0.98), rgba(13, 20, 33, 0.98));
    border: 1px solid rgba(148, 163, 184, 0.16);
    border-radius: 18px;
    padding: 1rem;
    box-shadow: 0 14px 30px rgba(0, 0, 0, 0.22);
}

.panel-title-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 0.8rem;
}

.panel-title {
    font-size: 0.98rem;
    font-weight: 700;
    color: #f4f8ff;
}

.panel-live {
    color: #67e480;
    font-size: 0.82rem;
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
}

.panel-live::before {
    content: "";
    width: 0.45rem;
    height: 0.45rem;
    border-radius: 50%;
    background: #67e480;
    box-shadow: 0 0 8px rgba(103, 228, 128, 0.9);
}

.kpi-card {
    --accent: #4f8df5;
    background: linear-gradient(180deg, rgba(18, 28, 44, 0.98), rgba(12, 19, 31, 0.98));
    border: 1px solid rgba(148, 163, 184, 0.16);
    border-radius: 18px;
    padding: 1rem 1rem 0.9rem 1rem;
    min-height: 160px;
    box-shadow: 0 14px 28px rgba(0, 0, 0, 0.2);
    position: relative;
    overflow: hidden;
}

.kpi-card::before {
    content: "";
    position: absolute;
    inset: 0 auto auto 0;
    width: 100%;
    height: 2px;
    background: linear-gradient(90deg, transparent, var(--accent), transparent);
    opacity: 0.85;
}

.kpi-label {
    font-size: 0.82rem;
    color: #8fa3bf;
    margin-bottom: 0.35rem;
    text-transform: uppercase;
    letter-spacing: 0.04em;
}

.kpi-value {
    font-size: 2rem;
    font-weight: 700;
    line-height: 1.2;
    color: #f4f8ff;
}

.kpi-sub {
    font-size: 0.86rem;
    color: #8fa3bf;
    margin-top: 0.35rem;
}

.kpi-trend {
    margin-top: 0.9rem;
}

.kpi-trend svg {
    width: 100%;
    height: 46px;
    display: block;
}

.kpi-trend polyline {
    fill: none;
    stroke: var(--accent);
    stroke-width: 3;
    stroke-linecap: round;
    stroke-linejoin: round;
}

.kpi-trend .gridline {
    stroke: rgba(148, 163, 184, 0.15);
    stroke-width: 1;
}

.kpi-trend .area {
    fill: rgba(79, 141, 245, 0.12);
}

.metric-compact {
    background: rgba(255, 255, 255, 0.03);
    border: 1px solid rgba(148, 163, 184, 0.12);
    border-radius: 14px;
    padding: 0.9rem;
}

.metric-compact .kpi-value {
    font-size: 1.65rem;
}

.small-note {
    color: #8fa3bf;
    font-size: 0.85rem;
}

.stPlotlyChart {
    background: rgba(10, 16, 27, 0.86);
    border-radius: 16px;
    border: 1px solid rgba(148, 163, 184, 0.12);
    padding: 0.35rem;
}

[data-testid="stSidebar"] hr {
    border-color: rgba(148, 163, 184, 0.14);
}
</style>
""", unsafe_allow_html=True)


# -----------------------------
# Helpers
# -----------------------------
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
        "failure": ["failure", "failure_flag", "breakdown", "target"],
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


def standardize_demand_df(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        # Build a small synthetic fallback so the dashboard still renders
        # when no demand CSV is available in the repository.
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
        noise = np.random.randint(-15, 16, len(out))
        out["forecast_demand"] = out["actual_demand"] + noise

    return _finalize_demand_df(out)


def _finalize_demand_df(out: pd.DataFrame) -> pd.DataFrame:
    out = out.copy()
    out["date"] = pd.to_datetime(out["date"], errors="coerce")
    out["forecast_error"] = out["forecast_demand"] - out["actual_demand"]
    out["abs_error"] = out["forecast_error"].abs()
    out["accuracy_pct"] = 100 - ((out["abs_error"] / out["actual_demand"].replace(0, np.nan)) * 100)
    out["accuracy_pct"] = out["accuracy_pct"].fillna(0).clip(lower=0, upper=100)
    return out


def build_defect_df(n=120):
    np.random.seed(42)
    dates = pd.date_range("2025-01-01", periods=n, freq="D")
    lines = np.random.choice(["Line A", "Line B", "Line C"], n)
    units_checked = np.random.randint(800, 1400, n)
    defect_rate = np.random.uniform(0.8, 3.8, n)
    defects_found = (units_checked * defect_rate / 100).astype(int)

    return pd.DataFrame({
        "date": dates,
        "production_line": lines,
        "units_checked": units_checked,
        "defects_found": defects_found,
        "defect_rate_pct": defect_rate.round(2),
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
    else:
        if value >= good_threshold:
            return "Good"
        if value >= watch_threshold:
            return "Watch"
        return "Risk"


def status_badge_text(status):
    if status == "Good":
        return "🟢 Good"
    if status == "Watch":
        return "🟠 Watch"
    return "🔴 Risk"


def calc_pm_probability(row):
    temp_score = min(max((row["temperature_c"] - 55) / 40, 0), 1)
    vib_score = min(max((row["vibration_mm_s"] - 1) / 11, 0), 1)
    press_score = min(max((row["pressure_psi"] - 70) / 60, 0), 1)
    current_score = min(max((row["current_a"] - 15) / 45, 0), 1)
    hours_score = min(max((row["operating_hours_per_day"] - 8) / 14, 0), 1)

    prob = (
        0.30 * temp_score
        + 0.35 * vib_score
        + 0.12 * press_score
        + 0.10 * current_score
        + 0.13 * hours_score
    )
    return round(float(min(max(prob, 0), 1)), 4)


def metric_card(label, value, subtext="", accent="#4f8df5", spark_values=None):
    spark_html = sparkline_svg(spark_values, accent) if spark_values else ""
    st.markdown(
        f"""
        <div class="kpi-card metric-compact" style="--accent:{accent}">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub">{subtext}</div>
            {spark_html}
        </div>
        """,
        unsafe_allow_html=True
    )


def sparkline_svg(values, color="#4f8df5"):
    if not values:
        return ""

    arr = np.asarray(values, dtype=float)
    if np.allclose(arr.max(), arr.min()):
        norm = np.full_like(arr, 30.0)
    else:
        norm = 6 + (arr - arr.min()) / (arr.max() - arr.min()) * 36

    xs = np.linspace(4, 236, len(norm))
    points = " ".join(f"{x:.1f},{(48 - y):.1f}" for x, y in zip(xs, norm))
    fill_points = f"4,44 {points} 236,44"
    return f"""
    <div class="kpi-trend">
        <svg viewBox="0 0 240 52" preserveAspectRatio="none" aria-hidden="true">
            <line class="gridline" x1="4" y1="14" x2="236" y2="14"></line>
            <line class="gridline" x1="4" y1="30" x2="236" y2="30"></line>
            <polygon class="area" points="{fill_points}"></polygon>
            <polyline style="stroke:{color}" points="{points}"></polyline>
        </svg>
    </div>
    """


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
    now_text = datetime.now().strftime("%I:%M:%S %p")
    st.markdown(
        f"""
        <div class="topbar">
            <div class="topbar-left">
                <div class="brand-badge">AI</div>
                <div>
                    <div class="topbar-title">Enterprise AI Platform</div>
                    <div class="topbar-subtitle">Dashboard / {topbar_title(module_label)}</div>
                </div>
            </div>
            <div class="topbar-right">
                <span class="pill live">Real-time</span>
                <span class="pill">{now_text}</span>
                <span class="avatar">AM</span>
                <span>Admin</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True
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
        return (
            f"Platform health is {context['platform_health_score']}/100. "
            f"Reliability is {context['pm_status']}, quality is {context['defect_status']}, "
            f"and planning is {context['forecast_status']}."
        )
    if any(word in text for word in ["maintenance", "failure", "machine", "downtime"]):
        return (
            f"Predictive maintenance shows {context['overall_pm_risk']:.1f}% average failure risk "
            f"with {context['high_risk_assets']} high-risk assets. Estimated downtime exposure is "
            f"SGD {context['avg_downtime_cost']:,.0f}."
        )
    if any(word in text for word in ["defect", "quality", "inspection", "scrap"]):
        return (
            f"Quality yield is {context['quality_yield']:.1f}% and the defect module is {context['defect_status']}. "
            "Use the inspection panel to review line-level issues and defect trends."
        )
    if any(word in text for word in ["forecast", "demand", "planning", "inventory", "stock"]):
        return (
            f"Forecast accuracy is {context['forecast_accuracy']:.1f}%. "
            f"Estimated planning uplift is {context['inventory_impact_pct']:.1f}%, which supports inventory balancing."
        )
    if any(word in text for word in ["help", "what can you do", "capabilities"]):
        return (
            "I can answer questions about reliability, quality, demand planning, and the dashboard metrics. "
            "Try asking: 'Which machine is at highest risk?' or 'How is forecast accuracy trending?'"
        )

    return (
        "I’m your manufacturing copilot. I can summarize platform KPIs, explain module status, "
        "and suggest next actions. Ask me about maintenance risk, defects, demand, or overall performance."
    )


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
            response = client.chat.completions.create(
                model=model,
                messages=chat_messages,
                temperature=0.4,
            )
            return response.choices[0].message.content.strip(), True, model
        except Exception as exc:
            return (
                f"{local_chat_reply(messages[-1]['content'], context)}\n\n"
                f"Note: the OpenAI path failed locally, so I used the offline fallback. ({exc})"
            ), False, "fallback"

    return local_chat_reply(messages[-1]["content"], context), False, "fallback"


def init_chat_state():
    if "copilot_messages" not in st.session_state:
        st.session_state.copilot_messages = [
            {
                "role": "assistant",
                "content": (
                    "I’m your Smart Manufacturing Copilot. Ask me about downtime risk, quality issues, "
                    "demand forecasts, or overall platform health."
                ),
            }
        ]


def page_banner(title, subtitle):
    st.markdown(
        f"""
        <div class="hero-band">
            <strong>{title}</strong><br>
            {subtitle}
        </div>
        """,
        unsafe_allow_html=True
    )


def render_info_grid(items):
    cols = st.columns(len(items))
    for col, item in zip(cols, items):
        with col:
            metric_card(item["label"], item["value"], item.get("subtext", ""), accent=item.get("accent", "#4f8df5"))


def render_simple_table(title, data):
    st.markdown(f"#### {title}")
    st.dataframe(pd.DataFrame(data), use_container_width=True, hide_index=True)


# -----------------------------
# Load data
# -----------------------------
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

defect_image = find_first_file([
    "defect_sample.png",
    "*.png",
    "*.jpg",
    "*.jpeg",
])

pm_df = standardize_pm_df(safe_read_csv(pm_path) if pm_path else pd.DataFrame())
demand_df = standardize_demand_df(safe_read_csv(demand_path) if demand_path else pd.DataFrame())
defect_df = build_defect_df()

if pm_df.empty:
    st.error("No predictive maintenance data found.")
    st.stop()

# -----------------------------
# Core calculations
# -----------------------------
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
    (
        (100 - overall_pm_risk) * 0.40
        + quality_yield * 0.30
        + forecast_accuracy * 0.30
    ),
    1
)

overall_status = traffic_status(platform_health_score, good_threshold=85, watch_threshold=70, reverse=False)
pm_status = traffic_status(100 - overall_pm_risk, good_threshold=75, watch_threshold=55, reverse=False)
defect_status = traffic_status(overall_defect_rate, good_threshold=1.5, watch_threshold=2.8, reverse=True)
forecast_status = traffic_status(forecast_accuracy, good_threshold=88, watch_threshold=78, reverse=False)

# -----------------------------
# Sidebar navigation
# -----------------------------
st.sidebar.markdown("### Platform Navigation")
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
    """
    <div class="panel-card" style="margin-top:0.9rem;">
        <div class="panel-title-row">
            <div class="panel-title">Factory</div>
            <div class="panel-live">Online</div>
        </div>
        <div style="font-size:1.05rem; font-weight:700; color:#f4f8ff;">Plant 1</div>
        <div class="small-note" style="margin-top:0.35rem;">Connected systems operating normally</div>
    </div>
    """,
    unsafe_allow_html=True
)

# -----------------------------
# Sidebar filters - module specific
# -----------------------------
st.sidebar.markdown("---")

selected_line = "All"
selected_shift = "All"
selected_machine = None
selected_defect_line = "All"
selected_product = "All"
init_chat_state()

filtered_pm = pm_df.copy()
selected_row = pm_df.iloc[0]

# Predictive Maintenance sidebar only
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

    selected_machine = st.sidebar.selectbox(
        "Select Machine",
        filtered_pm["machine_id"].astype(str).unique().tolist()
    )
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

# Defect Detection sidebar only
if module == "Defect Detection":
    st.sidebar.markdown("### Defect Detection Filters")
    defect_line_options = ["All"] + sorted(defect_df["production_line"].astype(str).unique().tolist())
    selected_defect_line = st.sidebar.selectbox("Inspection Line", defect_line_options)

# Demand Forecasting sidebar only
if module == "Demand Forecasting":
    st.sidebar.markdown("### Demand Forecasting Filters")
    if not demand_df.empty:
        product_options = ["All"] + sorted(demand_df["product_id"].astype(str).unique().tolist())
        selected_product = st.sidebar.selectbox("Product", product_options)

# Executive Overview sidebar
if module == "Executive Overview":
    st.sidebar.info("Executive Overview shows platform-level KPIs across all modules.")

# -----------------------------
# Filtered datasets
# -----------------------------
filtered_defect_df = defect_df.copy()
if selected_defect_line != "All":
    filtered_defect_df = filtered_defect_df[filtered_defect_df["production_line"] == selected_defect_line]

filtered_demand_df = demand_df.copy()
if selected_product != "All" and not demand_df.empty:
    filtered_demand_df = filtered_demand_df[filtered_demand_df["product_id"] == selected_product]

# -----------------------------
# PM simulation metrics
# -----------------------------
sim_probability = calc_pm_probability(pd.Series({
    "temperature_c": sim_temp,
    "vibration_mm_s": sim_vibration,
    "pressure_psi": sim_pressure,
    "current_a": sim_current,
    "operating_hours_per_day": sim_hours
}))
sim_risk = risk_band(sim_probability)
sim_cost = round(sim_probability * 10000, 0)

# -----------------------------
# Header
# -----------------------------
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
    unsafe_allow_html=True
)

# -----------------------------
# Executive Overview
# -----------------------------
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
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    with k1:
        metric_card("Overall OEE", f"{oee_score:.1f}%", status_badge_text(overall_status), accent="#67e480", spark_values=oee_spark)
    with k2:
        metric_card("Availability", f"{availability_score:.1f}%", f"vs yesterday {availability_score - 0.8:+.1f}%", accent="#4f8df5", spark_values=avail_spark)
    with k3:
        metric_card("Performance", f"{performance_score:.1f}%", f"vs yesterday {performance_score - 0.6:+.1f}%", accent="#f7c948", spark_values=perf_spark)
    with k4:
        metric_card("Quality", f"{quality_score:.1f}%", f"vs yesterday {quality_score - 0.3:+.1f}%", accent="#a78bfa", spark_values=qual_spark)
    with k5:
        metric_card("Production (Today)", f"{production_today:,}", "Units", accent="#60a5fa", spark_values=prod_spark)
    with k6:
        metric_card("Energy (Today)", f"{energy_today:.2f}", "MWh", accent="#67e480", spark_values=energy_spark)

    left, center, right = st.columns([1.12, 1.08, 1.0], gap="large")

    with left:
        st.markdown(
            """
            <div class="panel-card">
                <div class="panel-title-row">
                    <div class="panel-title">Live Production Line</div>
                    <div class="panel-live">Live</div>
                </div>
            """,
            unsafe_allow_html=True
        )
        if PLOTLY_AVAILABLE:
            live_df = pd.DataFrame({
                "time": pd.date_range("2025-01-01 06:00", periods=10, freq="45min"),
                "actual": np.array([420, 380, 360, 390, 455, 470, 510, 495, 520, 535]),
                "target": np.array([430, 430, 430, 440, 450, 460, 470, 480, 490, 500]),
            })
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=live_df["time"], y=live_df["target"], mode="lines", name="Target", line=dict(color="#9ec5ff", dash="dash")))
            fig.add_trace(go.Scatter(x=live_df["time"], y=live_df["actual"], mode="lines+markers", name="Actual", line=dict(color="#4f8df5", width=3)))
            fig.update_layout(
                height=320,
                margin=dict(l=20, r=20, t=14, b=20),
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#e5eefc"),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Plotly is not installed, so the live production chart is unavailable.")

        line_summary = pd.DataFrame({
            "Line": ["Line 1", "Line 2", "Line 3", "Line 4"],
            "Status": ["Live", "Live", "Live", "Live"],
            "Output": ["1.2K", "1.0K", "1.1K", "0.9K"],
        })
        st.dataframe(line_summary, use_container_width=True, hide_index=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with center:
        st.markdown(
            """
            <div class="panel-card">
                <div class="panel-title-row">
                    <div class="panel-title">Real-time Production Metrics</div>
                    <div class="panel-live">Live</div>
                </div>
            """,
            unsafe_allow_html=True
        )
        if PLOTLY_AVAILABLE:
            metrics_df = pd.DataFrame({
                "time": pd.date_range("2025-01-01 06:00", periods=10, freq="45min"),
                "target": np.array([750, 750, 750, 760, 760, 770, 770, 775, 775, 780]),
                "actual": np.array([480, 430, 360, 410, 540, 585, 620, 655, 700, 740]),
                "trend": np.array([470, 440, 390, 430, 520, 560, 600, 640, 690, 760]),
            })
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=metrics_df["time"], y=metrics_df["target"], mode="lines", name="Target", line=dict(color="#9ec5ff", dash="dash")))
            fig.add_trace(go.Scatter(x=metrics_df["time"], y=metrics_df["actual"], mode="lines+markers", name="Actual", line=dict(color="#4f8df5", width=3)))
            fig.add_trace(go.Scatter(x=metrics_df["time"], y=metrics_df["trend"], mode="lines", name="Trend", line=dict(color="#67e480", width=3)))
            fig.update_layout(
                height=320,
                margin=dict(l=20, r=20, t=14, b=20),
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#e5eefc"),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Plotly is not installed, so the production metrics chart is unavailable.")

        m1, m2, m3, m4 = st.columns(4)
        with m1:
            metric_card("Cycle Time", "45.2 sec", "↓ 4.2 sec", accent="#67e480")
        with m2:
            metric_card("Throughput", "312 units/hr", "↑ 18 units", accent="#4f8df5")
        with m3:
            metric_card("Reject Rate", "0.48%", "↓ 0.12%", accent="#f7c948")
        with m4:
            metric_card("Downtime", "18 min", "↓ 7 min", accent="#f87171")
        st.markdown("</div>", unsafe_allow_html=True)

    with right:
        st.markdown(
            """
            <div class="panel-card">
                <div class="panel-title-row">
                    <div class="panel-title">AI Quality Inspection</div>
                    <div class="panel-live">Live</div>
                </div>
            """,
            unsafe_allow_html=True
        )
        if defect_image and defect_image.exists():
            st.image(str(defect_image), use_container_width=True)
        else:
            st.info("No inspection image found in the repository.")

        q1, q2, q3 = st.columns(3)
        with q1:
            metric_card("Total Inspected", f"{production_today:,}", "Batches", accent="#60a5fa")
        with q2:
            metric_card("OK", f"{int(production_today * (quality_yield / 100)):,}", f"{quality_yield:.1f}%", accent="#67e480")
        with q3:
            metric_card("Defects", f"{int(production_today * (overall_defect_rate / 100)):,}", f"{overall_defect_rate:.1f}%", accent="#f87171")
        st.markdown(
            f"""
            <div class="kpi-card metric-compact" style="--accent:#a78bfa; margin-top:0.8rem;">
                <div class="kpi-label">Accuracy</div>
                <div class="kpi-value">98.7%</div>
                <div class="kpi-sub">Vision model confidence</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.markdown('<div class="section-title">Operational Signals</div>', unsafe_allow_html=True)
    lower_left, lower_right = st.columns([1.15, 1.0], gap="large")
    with lower_left:
        st.markdown(
            """
            <div class="panel-card">
                <div class="panel-title-row">
                    <div class="panel-title">Predictive Maintenance</div>
                    <div class="panel-live">Live</div>
                </div>
            """,
            unsafe_allow_html=True
        )
        pm_view = pm_df.sort_values("failure_probability", ascending=False)[["machine_id", "failure_probability", "risk_level", "production_line"]].head(5).copy()
        pm_view["failure_probability"] = (pm_view["failure_probability"] * 100).round(1).astype(str) + "%"
        st.dataframe(pm_view, use_container_width=True, hide_index=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with lower_right:
        st.markdown(
            """
            <div class="panel-card">
                <div class="panel-title-row">
                    <div class="panel-title">AI Alerts</div>
                    <div class="panel-live">View All</div>
                </div>
            """,
            unsafe_allow_html=True
        )
        alerts = pd.DataFrame([
            {"Time": "10:32 AM", "Alert": "Motor-04 vibration exceeds threshold", "Severity": "High"},
            {"Time": "10:28 AM", "Alert": "Quality issue detected in Line 2", "Severity": "Medium"},
            {"Time": "10:21 AM", "Alert": "Energy consumption anomaly detected", "Severity": "Medium"},
            {"Time": "10:15 AM", "Alert": "Preventive maintenance due", "Severity": "Low"},
        ])
        st.dataframe(alerts, use_container_width=True, hide_index=True)
        st.markdown("</div>", unsafe_allow_html=True)

# -----------------------------
# Predictive Maintenance
# -----------------------------
elif module == "Predictive Maintenance":
    st.markdown('<div class="section-title">Predictive Maintenance</div>', unsafe_allow_html=True)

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
        unsafe_allow_html=True
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        metric_card("Machine Status", status_badge_text("Risk" if sim_risk == "High" else "Watch" if sim_risk == "Medium" else "Good"), f"{selected_machine}")
    with c2:
        metric_card("Failure Probability", f"{sim_probability * 100:.2f}%", f"Risk band: {sim_risk}")
    with c3:
        metric_card("Production Line", f"{selected_row['production_line']}", f"Shift: {selected_row['shift']}")
    with c4:
        metric_card("Estimated Downtime Cost", f"SGD {sim_cost:,.0f}", "Business exposure")

    d1, d2 = st.columns([1.15, 1])
    with d1:
        st.markdown("#### Selected Machine Details")
        detail_df = pd.DataFrame({
            "Attribute": [
                "Machine ID", "Plant", "Production Line", "Shift",
                "Operating Hours / Day", "Temperature (°C)", "Vibration (mm/s)",
                "Pressure (psi)", "Current (A)"
            ],
            "Value": [
                selected_machine,
                selected_row["plant"],
                selected_row["production_line"],
                selected_row["shift"],
                sim_hours,
                sim_temp,
                sim_vibration,
                sim_pressure,
                sim_current
            ]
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
            "Value": [sim_temp, sim_vibration, sim_pressure, sim_current, sim_hours]
        })
        fig = px.bar(risk_driver_df, x="Parameter", y="Value", text="Value")
        fig.update_layout(height=380, margin=dict(l=20, r=20, t=20, b=20))
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("#### Portfolio Risk by Machine")
        pm_rank = filtered_pm.sort_values("failure_probability", ascending=False)[["machine_id", "failure_probability", "production_line"]].head(12)
        fig2 = px.bar(pm_rank, x="machine_id", y="failure_probability", color="production_line", text="failure_probability")
        fig2.update_layout(height=420, margin=dict(l=20, r=20, t=20, b=20))
        st.plotly_chart(fig2, use_container_width=True)

# -----------------------------
# Defect Detection
# -----------------------------
elif module == "Defect Detection":
    current_defect_rate = filtered_defect_df["defect_rate_pct"].mean()
    current_quality_yield = 100 - current_defect_rate
    current_defect_status = traffic_status(current_defect_rate, good_threshold=1.5, watch_threshold=2.8, reverse=True)

    st.markdown('<div class="section-title">Defect Detection</div>', unsafe_allow_html=True)

    st.markdown(
        f"""
        <div class="exec-banner">
            <strong>Executive Summary:</strong>
            Current average defect rate is <strong>{current_defect_rate:.2f}%</strong>,
            translating to an estimated quality yield of <strong>{current_quality_yield:.2f}%</strong>.
            Overall module status is <strong>{status_badge_text(current_defect_status)}</strong>.
        </div>
        """,
        unsafe_allow_html=True
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        metric_card("Defect Rate", f"{current_defect_rate:.2f}%", "Average across inspected batches")
    with c2:
        metric_card("Quality Yield", f"{current_quality_yield:.2f}%", "Proxy first-pass quality")
    with c3:
        metric_card("Units Checked", f"{int(filtered_defect_df['units_checked'].sum()):,}", "Inspection coverage")
    with c4:
        metric_card("Defects Found", f"{int(filtered_defect_df['defects_found'].sum()):,}", "Detected quality issues")

    if defect_image and defect_image.exists():
        st.markdown("#### Sample Inspection Image")
        st.image(str(defect_image), use_container_width=True)
    else:
        st.info("No defect sample image found. Add a PNG/JPG into the defect detection folder if you want it shown here.")

    if PLOTLY_AVAILABLE:
        st.markdown("#### Defect Trend")
        defect_daily = filtered_defect_df.groupby("date", as_index=False)["defect_rate_pct"].mean()
        fig = px.line(defect_daily, x="date", y="defect_rate_pct")
        fig.update_layout(height=360, margin=dict(l=20, r=20, t=20, b=20))
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("#### Defect Rate by Production Line")
        line_df = filtered_defect_df.groupby("production_line", as_index=False)["defect_rate_pct"].mean()
        fig2 = px.bar(line_df, x="production_line", y="defect_rate_pct", text="defect_rate_pct")
        fig2.update_layout(height=360, margin=dict(l=20, r=20, t=20, b=20))
        st.plotly_chart(fig2, use_container_width=True)

    st.markdown("#### Quality Management Interpretation")
    st.markdown("""
- **Business Use Case:** Reduce manual inspection effort and defect leakage.
- **Operational Value:** Earlier detection improves yield and reduces rework.
- **Leadership Signal:** Defect trend should be monitored alongside line performance and scrap cost.
""")

# -----------------------------
# Demand Forecasting
# -----------------------------
elif module == "Demand Forecasting":
    current_forecast_accuracy = filtered_demand_df["accuracy_pct"].mean() if not filtered_demand_df.empty else 0
    current_inventory_impact = max(0, round((current_forecast_accuracy - 70) * 0.45, 1))
    current_forecast_status = traffic_status(current_forecast_accuracy, good_threshold=88, watch_threshold=78, reverse=False)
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
        unsafe_allow_html=True
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        metric_card("Forecast Accuracy", f"{current_forecast_accuracy:.2f}%", "Portfolio accuracy")
    with c2:
        metric_card("Average Actual Demand", f"{avg_actual_demand:.0f}", "Across demand periods")
    with c3:
        metric_card("Average Forecast", f"{avg_forecast_demand:.0f}", "Model output average")
    with c4:
        metric_card("Inventory / Planning Gain", f"{current_inventory_impact:.1f}%", "Estimated impact proxy")

    if PLOTLY_AVAILABLE and not filtered_demand_df.empty:
        st.markdown("#### Actual vs Forecast Demand")
        trend_df = filtered_demand_df.groupby("date", as_index=False)[["actual_demand", "forecast_demand"]].sum()
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=trend_df["date"], y=trend_df["actual_demand"], mode="lines+markers", name="Actual Demand"))
        fig.add_trace(go.Scatter(x=trend_df["date"], y=trend_df["forecast_demand"], mode="lines+markers", name="Forecast Demand"))
        fig.update_layout(height=380, margin=dict(l=20, r=20, t=20, b=20))
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("#### Product-Level Forecast Accuracy")
        product_summary = filtered_demand_df.groupby("product_id", as_index=False)["accuracy_pct"].mean()
        fig2 = px.bar(product_summary, x="product_id", y="accuracy_pct", text="accuracy_pct")
        fig2.update_layout(height=360, margin=dict(l=20, r=20, t=20, b=20))
        st.plotly_chart(fig2, use_container_width=True)

    st.markdown("#### Forecasting Management Interpretation")
    st.markdown("""
- **Business Use Case:** Improve production planning and inventory alignment.
- **Operational Value:** Better forecast accuracy reduces stock imbalance and schedule volatility.
- **Leadership Signal:** Forecast performance should be reviewed alongside service level and inventory days.
""")

# -----------------------------
# AI Copilot
# -----------------------------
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
        unsafe_allow_html=True
    )

    chat_col, helper_col = st.columns([1.45, 0.75], gap="large")

    with helper_col:
        st.markdown(
            """
            <div class="panel-card">
                <div class="panel-title-row">
                    <div class="panel-title">Assistant Mode</div>
                    <div class="panel-live">Ready</div>
                </div>
                <div class="small-note">Choose a quick prompt or type your own question below.</div>
            </div>
            """,
            unsafe_allow_html=True
        )

        if get_openai_api_key() and OPENAI_AVAILABLE:
            st.success("OpenAI connected. Responses will use ChatGPT-style generation.")
        else:
            st.info("No OpenAI key found. The app is using the offline copilot fallback.")

        if st.button("Clear chat", use_container_width=True):
            st.session_state.copilot_messages = st.session_state.copilot_messages[:1]
            st.rerun()

        st.markdown("#### Quick prompts")
        quick_prompts = [
            "What is the platform health score?",
            "Which module is most at risk?",
            "How can we reduce downtime?",
            "What should I focus on this week?",
        ]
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

# -----------------------------
# Digital Twin
# -----------------------------
elif module == "Digital Twin":
    page_banner(
        "Digital Twin",
        "Virtual plant view, live asset sync, and simulation readiness across production lines."
    )
    render_info_grid([
        {"label": "Twin Fidelity", "value": "96.8%", "subtext": "Model sync confidence", "accent": "#4f8df5"},
        {"label": "Active Assets", "value": f"{len(pm_df):,}", "subtext": "Connected machines", "accent": "#67e480"},
        {"label": "Anomalies", "value": "4", "subtext": "Requires review", "accent": "#f7c948"},
        {"label": "Plant Coverage", "value": "100%", "subtext": "All lines mapped", "accent": "#a78bfa"},
    ])
    left, right = st.columns([1.05, 0.95], gap="large")
    with left:
        st.markdown("#### Twin Status Map")
        twin_df = pd.DataFrame({
            "Zone": ["Line A", "Line B", "Line C", "Warehouse", "Utilities"],
            "Status": ["Live", "Live", "Watch", "Live", "Live"],
            "Model Drift": ["1.1%", "1.6%", "3.8%", "0.9%", "1.3%"],
        })
        st.dataframe(twin_df, use_container_width=True, hide_index=True)
    with right:
        st.markdown("#### Twin Insights")
        st.markdown(
            """
- Simulation engine can mirror machine risk before production impact.
- Asset behavior is aligned to maintenance and quality data.
- This panel is ideal for what-if analysis and scenario planning.
""")
        if PLOTLY_AVAILABLE:
            fig = px.bar(pd.DataFrame({"Area": ["Machines", "Lines", "Warehouses", "Utilities"], "Coverage": [98, 95, 92, 90]}),
                         x="Area", y="Coverage", text="Coverage")
            fig.update_layout(height=320, template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig, use_container_width=True)

# -----------------------------
# Energy Management
# -----------------------------
elif module == "Energy Management":
    page_banner(
        "Energy Management",
        "Track energy cost, usage patterns, and efficiency opportunities across the plant."
    )
    render_info_grid([
        {"label": "Current Power", "value": "1.42 MW", "subtext": "Live demand", "accent": "#67e480"},
        {"label": "Energy Today", "value": "34.2 MWh", "subtext": "Plant consumption", "accent": "#4f8df5"},
        {"label": "Peak Today", "value": "1.78 MW", "subtext": "Maximum draw", "accent": "#f7c948"},
        {"label": "Energy Cost", "value": "SGD 8,240", "subtext": "Estimated daily", "accent": "#f87171"},
    ])
    left, right = st.columns([1.1, 0.9], gap="large")
    with left:
        st.markdown("#### Energy Trend")
        if PLOTLY_AVAILABLE:
            energy_df = pd.DataFrame({
                "time": pd.date_range("2025-01-01 06:00", periods=10, freq="45min"),
                "usage": [0.52, 0.64, 0.71, 0.93, 1.02, 1.11, 1.15, 1.08, 0.97, 0.89],
            })
            fig = px.line(energy_df, x="time", y="usage")
            fig.update_layout(height=320, template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig, use_container_width=True)
    with right:
        render_simple_table("Energy Actions", [
            {"Action": "Shift peak loads", "Impact": "High"},
            {"Action": "Optimize idle time", "Impact": "Medium"},
            {"Action": "Tune compressed air", "Impact": "Medium"},
            {"Action": "Review HVAC schedule", "Impact": "High"},
        ])

# -----------------------------
# Inventory Management
# -----------------------------
elif module == "Inventory Management":
    page_banner(
        "Inventory Management",
        "Monitor stock health, reorder signals, and forecast alignment."
    )
    render_info_grid([
        {"label": "Stock Coverage", "value": "18 days", "subtext": "Average coverage", "accent": "#4f8df5"},
        {"label": "On-hand SKUs", "value": "248", "subtext": "Tracked items", "accent": "#67e480"},
        {"label": "Reorder Alerts", "value": "12", "subtext": "Need replenishment", "accent": "#f7c948"},
        {"label": "Service Level", "value": "98.4%", "subtext": "Fill rate proxy", "accent": "#a78bfa"},
    ])
    st.markdown("#### Inventory Snapshot")
    inv_df = pd.DataFrame({
        "SKU": ["P-100", "P-200", "P-300", "P-400"],
        "On Hand": [1240, 860, 430, 1080],
        "Reorder Point": [900, 750, 500, 800],
        "Status": ["Healthy", "Watch", "Low", "Healthy"],
    })
    st.dataframe(inv_df, use_container_width=True, hide_index=True)

# -----------------------------
# Safety Monitoring
# -----------------------------
elif module == "Safety Monitoring":
    page_banner(
        "Safety Monitoring",
        "Track incidents, compliance, and high-risk conditions before they become events."
    )
    render_info_grid([
        {"label": "Safety Score", "value": "97.2%", "subtext": "Overall compliance", "accent": "#67e480"},
        {"label": "Incidents", "value": "1", "subtext": "Last 30 days", "accent": "#f87171"},
        {"label": "PPE Compliance", "value": "99.1%", "subtext": "Observed checks", "accent": "#4f8df5"},
        {"label": "High Risk Zones", "value": "2", "subtext": "Review required", "accent": "#f7c948"},
    ])
    render_simple_table("Recent Safety Events", [
        {"Time": "09:42 AM", "Event": "Forklift route blocked", "Severity": "Medium"},
        {"Time": "11:10 AM", "Event": "PPE reminder issued", "Severity": "Low"},
        {"Time": "01:05 PM", "Event": "High temperature zone alert", "Severity": "Medium"},
    ])

# -----------------------------
# Reports & Analytics
# -----------------------------
elif module == "Reports & Analytics":
    page_banner(
        "Reports & Analytics",
        "Executive reporting view for trends, KPIs, and business performance."
    )
    render_info_grid([
        {"label": "Reports Generated", "value": "28", "subtext": "This month", "accent": "#4f8df5"},
        {"label": "Dashboard KPIs", "value": "24", "subtext": "Tracked metrics", "accent": "#67e480"},
        {"label": "Open Insights", "value": "7", "subtext": "Actionable items", "accent": "#f7c948"},
        {"label": "Refresh Cadence", "value": "5 min", "subtext": "Auto update", "accent": "#a78bfa"},
    ])
    if PLOTLY_AVAILABLE:
        report_df = pd.DataFrame({
            "Area": ["Reliability", "Quality", "Planning", "Energy"],
            "Score": [round(100 - overall_pm_risk, 1), round(quality_yield, 1), round(forecast_accuracy, 1), 92.4],
        })
        fig = px.bar(report_df, x="Area", y="Score", text="Score")
        fig.update_layout(height=360, template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)
    render_simple_table("Executive Summary Table", [
        {"Module": "Maintenance", "Status": pm_status, "Owner": "Reliability"},
        {"Module": "Quality", "Status": defect_status, "Owner": "Quality"},
        {"Module": "Planning", "Status": forecast_status, "Owner": "Supply Chain"},
    ])

# -----------------------------
# Alerts Center
# -----------------------------
elif module == "Alerts Center":
    page_banner(
        "Alerts Center",
        "Central view for operational alerts, notifications, and escalations."
    )
    render_info_grid([
        {"label": "Critical", "value": "2", "subtext": "Immediate action", "accent": "#f87171"},
        {"label": "Warnings", "value": "6", "subtext": "Monitor closely", "accent": "#f7c948"},
        {"label": "Info", "value": "9", "subtext": "Routine updates", "accent": "#4f8df5"},
        {"label": "Ack Rate", "value": "94%", "subtext": "Reviewed alerts", "accent": "#67e480"},
    ])
    alerts_df = pd.DataFrame([
        {"Time": "10:32 AM", "Alert": "Motor-04 vibration exceeds threshold", "Severity": "High"},
        {"Time": "10:28 AM", "Alert": "Quality issue detected in Line 2", "Severity": "Medium"},
        {"Time": "10:21 AM", "Alert": "Energy consumption anomaly detected", "Severity": "Medium"},
        {"Time": "10:15 AM", "Alert": "Preventive maintenance due", "Severity": "Low"},
    ])
    st.dataframe(alerts_df, use_container_width=True, hide_index=True)

# -----------------------------
# User Management
# -----------------------------
elif module == "User Management":
    page_banner(
        "User Management",
        "Manage access, roles, and visibility across the platform."
    )
    render_info_grid([
        {"label": "Active Users", "value": "24", "subtext": "Current accounts", "accent": "#4f8df5"},
        {"label": "Admins", "value": "3", "subtext": "Full access", "accent": "#f7c948"},
        {"label": "Operators", "value": "15", "subtext": "Daily users", "accent": "#67e480"},
        {"label": "Guests", "value": "6", "subtext": "Read-only", "accent": "#a78bfa"},
    ])
    user_df = pd.DataFrame([
        {"User": "Admin", "Role": "Administrator", "Status": "Active"},
        {"User": "Plant Manager", "Role": "Manager", "Status": "Active"},
        {"User": "QA Lead", "Role": "Quality", "Status": "Active"},
        {"User": "Viewer", "Role": "Read-only", "Status": "Invited"},
    ])
    st.dataframe(user_df, use_container_width=True, hide_index=True)

# -----------------------------
# System Settings
# -----------------------------
elif module == "System Settings":
    page_banner(
        "System Settings",
        "Tune platform preferences, alert thresholds, and refresh behavior."
    )
    render_info_grid([
        {"label": "Auto Refresh", "value": "On", "subtext": "5 minute cycle", "accent": "#67e480"},
        {"label": "Alert Threshold", "value": "Medium", "subtext": "Default severity", "accent": "#f7c948"},
        {"label": "Theme", "value": "Dark", "subtext": "Control room style", "accent": "#4f8df5"},
        {"label": "Data Sync", "value": "Enabled", "subtext": "Live updates", "accent": "#a78bfa"},
    ])
    settings_df = pd.DataFrame([
        {"Setting": "Refresh interval", "Value": "5 min"},
        {"Setting": "Default module", "Value": "Real-time Overview"},
        {"Setting": "Notifications", "Value": "Enabled"},
        {"Setting": "API access", "Value": "OpenAI optional"},
    ])
    st.dataframe(settings_df, use_container_width=True, hide_index=True)

# -----------------------------
# Footer
# -----------------------------
st.markdown("---")
st.markdown(
    "<div class='small-note'>Enterprise AI Platform for Smart Manufacturing | CIO-led portfolio demonstration across reliability, quality, and planning</div>",
    unsafe_allow_html=True
)
