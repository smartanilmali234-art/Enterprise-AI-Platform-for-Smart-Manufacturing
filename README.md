# Enterprise AI Platform for Smart Manufacturing

A portfolio demonstration of a manufacturing operations dashboard built with Python and Streamlit. It brings sample reliability, quality, and demand-planning indicators into one interface. **The included data and several dashboard metrics are simulated; this repository is not connected to a factory and is not an industrial control system.**

## What works today

- Streamlit dashboard with executive, predictive-maintenance, quality, demand, digital-twin, and energy views.
- Predictive-maintenance sample module with a reproducible Random Forest training script, held-out evaluation metrics, and a Streamlit inference view.
- Local sample CSVs and generated fallback data so the main dashboard can be explored without plant connectivity.
- Optional AI copilot integration when an OpenAI API key is configured; otherwise a local rule-based response is used.

## Important limitations

- Bundled maintenance data is synthetic. The target is the sample CSV's `failure` label; it does **not** define a seven-day failure horizon.
- Holdout metrics are illustrative and do not establish performance on real assets, plants, or future periods.
- The root dashboard includes heuristic or generated quality, demand, and risk indicators. They are not validated production models or live telemetry.
- No OPC UA/MQTT ingestion, MES/ERP connection, persistent operational database, authentication, work-order integration, or production deployment configuration is included.
- Do not use this demo to make maintenance, safety, quality-release, or production-control decisions.

## Run the main dashboard

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r 01-Predictive-Maintenance/requirements.txt
pip install plotly openai
streamlit run app.py
```

The OpenAI integration is optional. Set `OPENAI_API_KEY` in your environment to enable it; without a key, the local fallback is used.

## Run the predictive-maintenance demo

From the repository root:

```bash
python 01-Predictive-Maintenance/train_model.py
streamlit run 01-Predictive-Maintenance/app.py
```

The training command reads `01-Predictive-Maintenance/sample_predictive_maintenance_data.csv`, writes `model.joblib` and refreshed `metrics.json` to that folder, and prints the holdout metrics. You can select alternate files with `--data`, `--model-out`, and `--metrics-out`. Generated model files are ignored by Git.

## Repository layout

```text
app.py                              Main multi-module dashboard
01-Predictive-Maintenance/
  app.py                            Standalone sample inference view
  train_model.py                    Reproducible holdout training/evaluation
  sample_predictive_maintenance_data.csv
  sample_machine_data.csv
  metrics.json                      Example evaluation output
Portfolio_Case_Study.md             Narrative case study
```

## Suggested next steps for an industrial prototype

1. Replace synthetic inputs with a documented, read-only telemetry connector or simulator using timestamps, asset IDs, units, and data-quality checks.
2. Define the failure label and prediction horizon with maintenance engineers; evaluate on time-separated data and report calibration and actionable alert rates.
3. Record operator review and maintenance outcomes so predictions can be checked against real outcomes.
4. Implement quality inspection and demand forecasting as separate evaluated models, and label simulation clearly in the UI.
5. Add identity and access controls, audit logs, model/data version tracking, monitoring, and a deployment pipeline before any operational pilot.

## License and attribution

See repository history and included assets for project provenance. Add an explicit license before redistributing or reusing this project.
