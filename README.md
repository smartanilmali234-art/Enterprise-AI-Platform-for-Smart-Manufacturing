<div align="center">

# 🏭 Enterprise AI Platform for Smart Manufacturing

### A unified, executive-grade control tower for AI-driven manufacturing operations

**Predictive Maintenance · AI Quality Inspection · Demand Forecasting · Digital Twin · Energy · Safety · Copilot**

<br>

<img alt="Python" src="https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white">
<img alt="Streamlit" src="https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit&logoColor=white">
<img alt="Plotly" src="https://img.shields.io/badge/Plotly-Visualizations-3F4F75?logo=plotly&logoColor=white">
<img alt="scikit-learn" src="https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikit-learn&logoColor=white">
<img alt="OpenAI" src="https://img.shields.io/badge/OpenAI-Copilot-412991?logo=openai&logoColor=white">
<img alt="License" src="https://img.shields.io/badge/License-MIT-green">

</div>

---

## 🎯 Executive Summary

As a CIO leading digital transformation, I designed and implemented an **Enterprise AI Platform** to modernize manufacturing operations through data-driven intelligence, predictive capabilities, and scalable cloud architecture.

This platform demonstrates how organizations can transition from **reactive operations to predictive, AI-driven decision-making**, directly impacting cost, efficiency, and operational resilience. Instead of isolated AI models, it provides a **unified control tower** that translates shop-floor data into operational and financial decisions for leadership.

---

## 🚀 Quick Start

```bash
# 1. Clone the repository
gh repo clone smartanilmali234-art/Enterprise-AI-Platform-for-Smart-Manufacturing

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch the executive control tower
streamlit run app.py
```

The dashboard opens in your browser at `http://localhost:8501`.

> 💡 The platform ships with sample data and a heuristic risk engine, so it runs **out of the box** without any external API keys. Add an `OPENAI_API_KEY` to enable the ChatGPT-style AI Copilot.

---

## 🏆 Business Outcomes

This platform is designed to deliver measurable enterprise value:

| Outcome | Capability | Module |
|---------|-----------|--------|
| 📉 Reduce unplanned downtime | Predict equipment failure before it occurs | Predictive Maintenance |
| 💰 Lower operational costs | Optimize maintenance scheduling and forecasting | Demand Forecasting |
| 🏭 Improve production quality | AI-driven defect detection and yield tracking | AI Quality Inspection |
| 📊 Enhance executive decisions | Real-time, unified KPI dashboards | Executive Overview |
| ⚙️ Increase operational efficiency | Connected workflows across functions | All Modules |

---

## 🧠 AI Use Cases Delivered

### 1️⃣ Predictive Maintenance
Predict equipment failure before it occurs. The module scores every connected asset with a failure probability, classifies risk (High / Medium / Low), and quantifies estimated downtime exposure in financial terms — enabling proactive, prioritized asset management.

### 2️⃣ AI Quality Inspection
Identify product defects using analytics and vision models. Track defect rates per line, monitor first-pass yield trends, and reduce manual inspection effort and defect leakage. The module reports vision-model confidence alongside line-level quality metrics.

### 3️⃣ Demand Forecasting
Predict future demand patterns to optimize inventory, supply-chain planning, and production scheduling. The module compares forecasts against actuals, detects bias, scores accuracy per product, and estimates the downstream planning and inventory benefit.

---

## 🏗️ Enterprise Architecture Overview

This architecture integrates factory operations, cloud AI platforms, and business applications into a unified ecosystem.

### 🔑 Key Capabilities

- End-to-end data pipeline from shop floor to executive dashboards
- Unified AI platform supporting multiple use cases
- Secure, scalable, and cloud-ready design
- API-driven integration across systems
- Alignment with business KPIs (cost, quality, efficiency)

> Architecture diagrams are documented in [`05-Architecture-Diagrams`](05-Architecture-Diagrams).

---

## 📊 Executive Dashboard

The platform includes a **Streamlit-based executive control tower** with a premium, industrial control-room design. It unifies all modules into a single real-time decision surface.

### Modules

| Module | Description |
|--------|-------------|
| 🟢 Real-time Overview | Operations control tower with OEE gauges, live production, and AI alerts |
| ⚙️ Production Monitoring | Predictive maintenance with per-asset risk, simulation, and recommendations |
| 🔍 AI Quality Inspection | Defect-rate tracking, yield gauges, and line-level comparison |
| 📈 Demand Forecasting | Actual vs forecast, accuracy scoring, and planning uplift |
| 🧊 Digital Twin | Virtual plant view and asset sync readiness |
| ⚡ Energy Management | Energy usage, cost, and efficiency opportunities |
| 📦 Inventory Management | Stock health, reorder signals, and forecast alignment |
| 🦺 Safety Monitoring | Incidents, PPE compliance, and high-risk zones |
| 📋 Reports & Analytics | Executive reporting view across all KPIs |
| 🔔 Alerts Center | Central operational alerts and escalations |
| 👥 User Management | Access, roles, and visibility |
| ⚙️ System Settings | Platform preferences and thresholds |
| 🤖 AI Copilot | Conversational assistant for platform KPIs (OpenAI optional) |

---

## 🛠️ Technology Stack

- **Python** — Data processing & AI models
- **Streamlit** — Executive control tower dashboard
- **Plotly** — Interactive data visualizations
- **scikit-learn** — Predictive maintenance models
- **OpenAI** — Optional conversational AI copilot
- **Cloud Architecture** — Scalable AI platform design
- **Data Pipeline Integration** — Simulated MES / IoT data flow

---

## 📁 Project Structure

```
Enterprise-AI-Platform-for-Smart-Manufacturing/
│
├── app.py                              # Main executive control tower dashboard
├── requirements.txt                    # Python dependencies
├── Portfolio_Case_Study.md             # Detailed case study
├── README.md                           # This file
│
├── 01-Predictive-Maintenance/          # Reliability module
│   ├── app.py                          # Predictive maintenance dashboard
│   ├── train_model.py                  # Model training script
│   ├── sample_machine_data.csv         # Sample machine telemetry
│   ├── assets/                         # Generated charts
│   └── README.md
│
├── 02-Defect-Detection/                # Quality module
│   ├── assets/
│   └── README.md
│
├── 03-Demand-Forecasting/              # Planning module
│   ├── assets/
│   └── README.md
│
├── 05-Architecture-Diagrams/           # Enterprise architecture
│   └── README.md
│
└── 06-Screenshots/                     # Platform screenshots
    └── README.md
```

---

## 🟢 CIO Perspective: Strategic Value

This initiative reflects how IT evolves from a support function into a **strategic business enabler**.

### Key Leadership Contributions

- Designed enterprise-wide AI architecture aligned with business strategy
- Established foundation for scalable AI adoption across multiple plants
- Integrated data, analytics, and operations into a unified platform
- Enabled faster, data-driven executive decision-making
- Positioned IT as a driver of operational excellence and innovation

---

## 🔒 Governance, Security & Scalability

- Secure data pipeline from factory to cloud
- Scalable architecture for multi-site deployment
- Designed with enterprise-grade governance principles
- Supports future AI/ML expansion and integration

---

## 🗺️ Future Roadmap

- Integration with real-time IoT / MES systems
- Deployment on Azure / AWS cloud platforms
- MLOps pipeline for continuous model improvement
- AI governance and model monitoring framework
- Expansion to full Smart Factory ecosystem

---

## 👤 Author

**Vincent Eng**
CIO · Digital Transformation Leader · AI Strategy & Smart Manufacturing

---

## 💡 Final Note

This project represents a practical implementation of how enterprises can leverage AI to achieve **measurable business outcomes**, not just technical experimentation. It reflects a leadership approach where **technology, data, and business strategy converge to drive transformation**.
