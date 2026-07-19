# 🏭 Enterprise AI Platform for Smart Manufacturing — Real-Time Edition

A production-grade, **real-time** smart-manufacturing platform that streams live
shop-floor IoT telemetry, runs ML inference on every sample, and drives an
executive **Control Tower** dashboard with live KPIs, failure prediction, and
alerts.

> This repository was upgraded from a static portfolio demo into a real,
> runnable, end-to-end real-time industrial system. The original code had a
> broken ML pipeline (training and serving disagreed on column names, so the
> model could never be loaded) and no real-time layer. Both are now fixed and
> extended — see [What changed](#-what-changed-from-the-original).

---

## 🎯 Business Outcomes

- 📉 **Reduce unplanned downtime** — predict equipment failure 7 days ahead
- 💰 **Lower maintenance cost** — risk-based, proactive asset management
- 🏭 **Improve production quality** — AI defect detection on the inspection line
- 📦 **Optimize planning** — demand forecasting for inventory & scheduling
- 📊 **Real-time executive visibility** — live OEE, alerts, and machine health

---

## ✨ What's Inside (Live, Real-Time)

| Capability | Status |
|---|---|
| Live IoT telemetry simulator (12 machines, 5 types) | ✅ |
| Real-time FastAPI inference service + SSE stream | ✅ |
| Predictive maintenance model (AUC 0.94, F1 0.90) | ✅ |
| Defect detection model (AUC 0.81) | ✅ |
| Demand forecasting (MAPE 9.3%, R² 0.61) | ✅ |
| Streamlit Control Tower dashboard (auto-refresh) | ✅ |
| Operator actions (inject fault / perform maintenance) | ✅ |
| Docker + docker-compose packaging | ✅ |
| Automated test suite (25 tests, all green) | ✅ |

---

## 🏗️ Architecture

![Architecture Diagram](05-Architecture-Diagrams/architecture.png)

**Data flow:** Shop-floor machines → IoT simulator → FastAPI SSE stream →
live ML inference → in-memory time-series buffer → Control Tower dashboard.

---

## 🚀 Quick Start

### Option A — Run locally (recommended for development)

```bash
# 1. Install dependencies
make install          # or: pip install -r requirements.txt

# 2. Train the predictive-maintenance model
make train            # creates models/model.joblib + models/metadata.json

# 3. Run the real-time API (terminal 1)
make api              # http://localhost:8000

# 4. Run the control tower dashboard (terminal 2)
make dashboard        # http://localhost:8501
```

Open **http://localhost:8501** to see the live Control Tower.

### Option B — Run the full stack with Docker

```bash
make up               # builds + starts API + dashboard
# API:       http://localhost:8000
# Dashboard: http://localhost:8501
make down             # stop
```

### Verify it works

```bash
curl http://localhost:8000/health      # service health + model status
curl http://localhost:8000/metrics     # live fleet KPIs (OEE, alerts...)
curl http://localhost:8000/machines    # latest reading per machine
curl -N http://localhost:8000/stream   # live SSE telemetry stream
```

---

## 📁 Project Structure

```
Enterprise-AI-Platform-for-Smart-Manufacturing/
├── app.py                          # Streamlit real-time Control Tower
├── api/                            # FastAPI real-time inference + SSE service
│   ├── app.py                      #   endpoints: /predict /stream /metrics /alerts
│   └── buffer.py                   #   in-memory rolling time-series buffer
├── sensors/                        # IoT telemetry simulator
│   └── iot_simulator.py            #   machines, health decay, fault injection
├── models/                         # shared ML feature pipeline + artifacts
│   ├── features.py                 #   schema, preprocessing, inference helpers
│   ├── model.joblib                #   trained model artifact (after `make train`)
│   └── metadata.json               #   model metrics + schema
├── 01-Predictive-Maintenance/      # failure prediction (GradientBoosting)
│   ├── train_model.py              #   trains + evaluates + saves artifact
│   └── sample_predictive_maintenance_data.csv
├── 02-Defect-Detection/            # quality inspection classifier
│   ├── defect_detection.py
│   └── defect_inspection_data.csv
├── 03-Demand-Forecasting/          # time-series demand forecasting
│   ├── demand_forecasting.py
│   └── demand_history.csv
├── tests/                          # 25 automated tests (simulator, model, API, modules)
├── 05-Architecture-Diagrams/       # architecture.png
├── 06-Screenshots/                 # control_tower_live.png
├── Dockerfile                      # container image
├── docker-compose.yml              # full stack (api + dashboard)
├── Makefile                        # install / train / api / dashboard / up / test
├── requirements.txt
└── .env.example
```

---

## 🧠 The AI Models

### 1. Predictive Maintenance (Reliability)

Predicts the probability that a machine will fail within the next 7 days,
using live telemetry (temperature, vibration, pressure, current, humidity,
line speed, operating hours, days since maintenance, defect rate, energy
spikes) plus categorical machine/line/shift features.

| Metric | Value |
|---|---|
| Model | GradientBoostingClassifier |
| ROC-AUC | **0.94** |
| Precision | 0.87 |
| Recall | 0.92 |
| F1 | **0.90** |
| Training rows | 2,500 |

Risk levels: `Low < 20% ≤ Medium < 40% ≤ High < 70% ≤ Critical`.

### 2. Defect Detection (Quality)

Classifies whether a manufactured unit is defective from inspection signals
(cycle time, camera confidence, sensor deviation, temperature, vibration).

| Metric | Value |
|---|---|
| Model | GradientBoostingClassifier |
| ROC-AUC | **0.81** |
| F1 | 0.66 |

### 3. Demand Forecasting (Planning)

Forecasts daily product demand using lag/rolling features + seasonality.

| Metric | Value |
|---|---|
| Model | GradientBoostingRegressor |
| MAPE | **9.3%** |
| R² | 0.61 |

---

## 🔌 API Reference

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Service info |
| GET | `/health` | Liveness + model status |
| GET | `/metrics` | Live fleet KPIs (OEE, failure prob, alerts) |
| GET | `/machines` | Latest reading + risk per machine |
| GET | `/machines/{id}` | Latest reading for one machine |
| GET | `/machines/{id}/history` | Recent telemetry history |
| POST | `/machines/{id}/maintenance` | Reset a machine (repair) |
| POST | `/machines/{id}/fault` | Inject a fault (demo alerts) |
| GET | `/predict` | Batch-score the live fleet |
| GET | `/alerts` | Recent critical/high alerts |
| GET | `/stream` | **SSE** live telemetry + inference stream |

---

## 🧪 Testing

```bash
make test            # 25 tests across simulator, model, API, and modules
```

Covers: telemetry generation, label integrity, feature pipeline, model
load + predict, all API endpoints (200/404 cases), and module training.

---

## 🔧 What Changed From the Original

The original repository was a static portfolio demo with critical defects:

1. **Broken ML pipeline** — `train_model.py` trained on 4 imaginary columns
   (`temperature, pressure, vibration, humidity`) that did **not** exist in the
   CSV (which uses `temperature_c, pressure_psi, vibration_mm_s` and target
   `failure_next_7d`). The saved `model.pkl` could never be loaded by `app.py`.
   → **Fixed**: a shared `models/features.py` guarantees train/serve schema
   parity; the model now trains, evaluates, saves, and is served live.

2. **No real-time layer** — it was a "click to predict" static page.
   → **Added**: a full real-time stack (IoT simulator → FastAPI SSE → live
   inference → auto-refreshing dashboard).

3. **Missing modules** — `02-Defect-Detection`, `03-Demand-Forecasting`,
   `05-Architecture-Diagrams`, `06-Screenshots` were referenced but absent.
   → **Added**: both AI modules with trained models + data, architecture
   diagram, and a live dashboard screenshot.

4. **No production hardening** — no tests, no Docker, no dependency pinning.
   → **Added**: 25-test suite, Dockerfile, docker-compose, Makefile,
   `.env.example`, pinned `requirements.txt`.

---

## 🔮 Roadmap

- Replace the simulator with real MQTT/OPC-UA IoT connectors
- Persist the time-series buffer to InfluxDB / TimescaleDB
- MLOps: model registry, drift monitoring, automated retraining
- Cloud deployment (AWS/Azure) with autoscaling
- Role-based access + SSO for the control tower

---

## 👤 Author

Built and upgraded as a real-time industrial AI platform demonstrating how
manufacturing operations can move from reactive to **predictive, AI-driven,
real-time decision-making**.
