"""Streamlit prototype for passenger flow forecasting."""
from pathlib import Path
import json
import joblib
import pandas as pd
import streamlit as st
from src.train_model import add_features, FEATURES

st.set_page_config(page_title="Прогноз пассажиропотока", layout="wide")
st.title("Прогноз пассажиропотока на маршруте")
st.caption("Учебный прототип на синтетических данных. Это не реальные данные РЖД.")

data_path = Path("data/processed/passengers.csv")
model_path = Path("models/passenger_model.joblib")
if not data_path.exists():
    st.info("Сначала выполните: python -m src.data_generation")
    st.stop()

data = add_features(pd.read_csv(data_path)).sort_values("timestamp")
st.subheader("Исторический пассажиропоток")
st.line_chart(data.set_index("timestamp")["passengers"])

if not model_path.exists():
    st.info("Обучите модель: python -m src.train_model")
    st.stop()

model = joblib.load(model_path)
selected_date = st.date_input("Дата прогноза", value=pd.Timestamp.today().date())
hours = pd.date_range(pd.Timestamp(selected_date), periods=24, freq="h")
future = add_features(pd.DataFrame({"timestamp": hours}))
future["forecast_passengers"] = model.predict(future[FEATURES]).round().clip(0)
st.subheader("Прогноз на выбранный день")
st.line_chart(future.set_index("timestamp")["forecast_passengers"])
st.dataframe(future[["timestamp", "forecast_passengers"]], hide_index=True)

metrics_path = Path("reports/metrics.json")
if metrics_path.exists():
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    st.metric("MAE (пассажиров)", f"{metrics['mae']:.1f}")
    if metrics["mape"] is not None:
        st.metric("MAPE", f"{metrics['mape']:.1f}%")
st.caption("Модель использует только признаки времени, поэтому не учитывает погоду и события.")
