# Passenger Flow Forecasting

Educational machine learning prototype for passenger-flow analysis, forecasting and interactive visualization.

## Project goal

The project prepares hourly passenger-flow data, trains a forecasting model and displays historical values and predictions in a Streamlit application.

## Data

The project uses a synthetic dataset. It does not contain official railway statistics or real passenger records.

The dataset includes time-related fields, weather-like synthetic values, event indicators and hourly passenger counts.

## Workflow

1. Generate and validate the data.
2. Build time-based features.
3. Train the model.
4. Save the model with Joblib.
5. Display forecasts in Streamlit.

## Metrics

The project reports MAE and MAPE when metrics are available in the generated reports.

## Installation

```bash
pip install -r requirements.txt
```

## Run the application

```bash
streamlit run app.py
```

If generated data or a trained model is missing, follow the instructions shown by the application.

## Repository structure

- `data/` — processed synthetic data
- `models/` — saved model artifacts
- `reports/` — metrics and analysis
- `src/` — data and training modules
- `tests/` — automated checks
- `app.py` — Streamlit application

## Limitations

The current application uses synthetic data and time-related features. It does not represent official transport statistics.
