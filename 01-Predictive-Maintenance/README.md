# Predictive Maintenance Demo

This folder contains a synthetic-data portfolio demo for a binary machine-failure classification workflow. It is not validated for real equipment, maintenance decisions, or safety use.

## Data and target

`sample_predictive_maintenance_data.csv` is synthetic. The supplied `failure` label has no documented time horizon, so the model does not currently predict failure within seven days. `sample_machine_data.csv` supports the broader dashboard demo and is also sample data.

## Train and evaluate

From the repository root:

```bash
python 01-Predictive-Maintenance/train_model.py
```

The script checks the required columns, creates a stratified 75/25 holdout split, trains a reproducible Random Forest, and reports accuracy, precision, recall, F1, ROC AUC, average precision, and a confusion matrix. It writes `model.joblib` and `metrics.json` in this directory. To use another CSV or output path, pass `--data`, `--model-out`, or `--metrics-out`.

All reported metrics are illustrative holdout metrics on synthetic data. They do not measure expected plant performance.

## Run the standalone demo

Install the repository's listed dependencies, train the model, then run:

```bash
streamlit run 01-Predictive-Maintenance/app.py
```

The app displays a clear synthetic-data warning and scores the sample rows with the trained model.

## Industrial prototype work still needed

- Agree a failure definition and forecast horizon with maintenance engineers.
- Evaluate with time-separated data from representative assets and plants.
- Review calibration and alert burden with operators before setting a useful threshold.
- Add input validation, monitoring, model version tracking, and a human-reviewed work-order workflow.
- Keep model recommendations advisory; this demo has no control-system integration.
