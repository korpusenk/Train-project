"""Демонстрация почасового пассажиропотока на одном маршруте."""
import json
from datetime import timedelta

import pandas as pd
import plotly.express as px
import streamlit as st

from src.train_model import DATA, METRICS, MODEL, forecast_day


def flow_chart(frame, column, color, hourly=False):
    figure = px.line(
        frame, x="timestamp", y=column, markers=hourly,
        labels={"timestamp": "Время", column: "Пассажиры за час"},
        color_discrete_sequence=[color],
    )
    figure.update_traces(
        hovertemplate="%{x|%d.%m %H:%M} · %{y} пасс.<extra></extra>"
    )
    figure.update_xaxes(tickformat="%H:%M" if hourly else "%d.%m", title=None)
    figure.update_yaxes(rangemode="tozero")
    figure.update_layout(height=310, margin=dict(l=0, r=10, t=10, b=0))
    st.plotly_chart(figure, use_container_width=True)


def quality():
    st.subheader("Качество на тестовом периоде")
    if not METRICS.exists():
        st.info("Для расчёта метрик выполните python -m src.train_model.")
        return
    scores = json.loads(METRICS.read_text(encoding="utf-8"))
    start = pd.Timestamp(scores["test_start"])
    end = pd.Timestamp(scores["test_end"])
    st.caption(f"{start:%d.%m.%Y} — {end:%d.%m.%Y} · {scores['test_rows']} часов")
    rows = []
    for method, prefix in [("Среднее по часу и типу дня", "baseline_"), ("Случайный лес", "")]:
        mape = scores[prefix + "mape"]
        rows.append({
            "Метод": method, "MAE, пасс.": f"{scores[prefix + 'mae']:.2f}",
            "MAPE, %": "—" if mape is None else f"{mape:.2f}",
        })
    st.table(pd.DataFrame(rows).set_index("Метод"))
    st.write("MAE показывает, на сколько пассажиров в среднем расходятся почасовой прогноз "
             "и факт. MAPE выражает ошибку в процентах. Часы с нулевым фактом исключены из MAPE.")


st.set_page_config(page_title="Пассажиропоток на маршруте", layout="wide")
st.title("Пассажиропоток на маршруте")
st.caption("Учебный проект · Данные синтетические. Точность на реальном маршруте требует отдельной проверки.")
if not DATA.exists():
    st.error("Отсутствует data/processed/passengers.csv. Восстановите файл из репозитория.")
    st.stop()

history = pd.read_csv(DATA, usecols=["timestamp", "passengers"], parse_dates=["timestamp"])
history = history.sort_values("timestamp")
last_day = history["timestamp"].max().date()
forecast_tab, history_tab, quality_tab = st.tabs(["Прогноз", "История", "Качество модели"])

with history_tab:
    st.subheader("История наблюдений")
    window = st.radio("Период", ["Последние 7 дней", "Весь период"], horizontal=True)
    visible = history
    if window == "Последние 7 дней":
        visible = history[history["timestamp"] >= pd.Timestamp(last_day - timedelta(days=6))]
    st.caption(f"{visible.timestamp.min():%d.%m.%Y} — {visible.timestamp.max():%d.%m.%Y}"
               f" · {len(visible)} почасовых наблюдений")
    flow_chart(visible, "passengers", "#247082")

with quality_tab:
    quality()

with forecast_tab:
    st.subheader("Прогноз на сутки")
    day_col, rain_col, event_col = st.columns(3)
    day = day_col.date_input("Дата прогноза", last_day + timedelta(days=1), format="DD.MM.YYYY")
    rain = rain_col.number_input("Осадки, мм за час", min_value=0.0, step=0.5)
    event = event_col.checkbox("Массовое событие")
    st.caption("Параметры сценария действуют все 24 часа. По умолчанию заданы 0 мм осадков "
               "и день без события. Погода и расписание мероприятий из внешних источников не загружаются.")
    if not MODEL.exists():
        st.info("Чтобы получить прогноз, обучите модель командой python -m src.train_model.")
        st.stop()
    forecast = forecast_day(day, rain_mm=rain, event_flag=event)
    peak = forecast.loc[forecast["forecast_passengers"].idxmax()]
    total_col, peak_col = st.columns(2)
    total_col.metric("Пассажиров за сутки", f"{forecast.forecast_passengers.sum():,}".replace(",", " "))
    peak_col.metric(f"Пик в {peak.timestamp:%H:%M}", f"{peak.forecast_passengers} пасс./ч")
    flow_chart(forecast, "forecast_passengers", "#BA542B", hourly=True)
    with st.expander("Все 24 часа"):
        st.dataframe(pd.DataFrame({
            "Время": forecast.timestamp.dt.strftime("%H:%M"),
            "Прогноз, пассажиров": forecast.forecast_passengers,
        }), hide_index=True, use_container_width=True)
