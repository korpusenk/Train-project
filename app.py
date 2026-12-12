"""Демонстрация почасового пассажиропотока на одном маршруте."""
import json
from hashlib import sha256
from datetime import timedelta

import pandas as pd
import plotly.express as px
import streamlit as st

from src.train_model import BOOST, DATA, METRICS, MODEL, forecast_day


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
    st.plotly_chart(figure, width="stretch")


def quality(scores):
    st.subheader("Факт и прогноз на тестовом периоде")
    frame = pd.DataFrame(scores["comparison"])
    frame["timestamp"] = pd.to_datetime(frame["timestamp"])
    days = frame.timestamp.dt.date.unique().tolist()
    day = st.selectbox("День проверки", days, format_func=lambda d: d.strftime("%d.%m.%Y"))
    shown = frame[frame.timestamp.dt.date == day].rename(columns={
        "actual": "Факт", "forest": "Случайный лес", "boost": "Бустинг", "baseline": "Среднее"
    })
    chart = px.line(shown, x="timestamp", y=["Факт", "Случайный лес", "Бустинг", "Среднее"],
                    color_discrete_sequence=["#152b44", "#db660e", "#147a71", "#9164ab"],
                    labels={"value": "Пассажиры за час", "variable": "Метод"})
    chart.update_layout(hovermode="x unified", legend_title_text="", legend_orientation="h")
    chart.update_xaxes(title=None, tickformat="%H:%M")
    st.plotly_chart(chart, width="stretch")
    st.subheader(f"Ошибки за весь тестовый период · {len(frame)} часов")
    st.caption(f"{days[0]:%d.%m.%Y} — {days[-1]:%d.%m.%Y}. Для проверки используем "
               "либо известные осадки и события, либо условия по умолчанию на каждый час.")
    default = st.toggle("Считать все дни сухими и без событий")
    context = "default_" if default else ""
    rows = []
    for method, prefix in [("Среднее по часу и типу дня", "baseline_"),
                           ("Случайный лес", context), ("Градиентный бустинг", context + "boost_")]:
        mape = scores[prefix + "mape"]
        rows.append({"Метод": method, "MAE, пасс.": f"{scores[prefix + 'mae']:.2f}",
                     "MAPE, %": "—" if mape is None else f"{mape:.2f}"})
    st.table(pd.DataFrame(rows).set_index("Метод"))
    st.caption("Переключатель меняет только таблицу. На графике условия известны. "
               "MAE показывает среднюю абсолютную ошибку за час, MAPE выражает "
               "её в процентах от факта за каждый час. При нулевом факте час исключаем из MAPE.")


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

rebuild = "Выполните python -m src.train_model и обновите страницу."
try:
    scores = json.loads(METRICS.read_text(encoding="utf-8"))
    digest = sha256(DATA.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    if scores.get("data_sha256") != digest:
        raise ValueError("Data changed")
    with quality_tab:
        quality(scores)
except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError):
    st.error("Метрики отсутствуют или устарели. " + rebuild)
    st.stop()

with forecast_tab:
    st.subheader("Прогноз на сутки")
    method = st.radio("Модель", ["Случайный лес", "Градиентный бустинг"], horizontal=True)
    artifact = MODEL if method == "Случайный лес" else BOOST
    day_col, rain_col, event_col = st.columns(3)
    day = day_col.date_input("Дата прогноза", last_day + timedelta(days=1), min_value=last_day + timedelta(days=1), format="DD.MM.YYYY")
    rain = rain_col.number_input("Осадки, мм за час", min_value=0.0, step=0.5)
    event = event_col.checkbox("Массовое событие")
    st.caption("Параметры сценария действуют все 24 часа. По умолчанию заданы 0 мм осадков "
               "и день без события. Погода и расписание мероприятий из внешних источников не загружаются.")
    if event:
        st.warning(f"В обучении всего {scores['event_days']} дня с событием, все по понедельникам. "
                   "Оценка эффекта ненадёжна, особенно для других дней недели.")
    try:
        forecast = forecast_day(day, rain_mm=rain, event_flag=event, model_path=artifact,
                                expected_digest=digest)
    except Exception as error:
        st.error(f"Модель недоступна ({type(error).__name__}). " + rebuild)
        st.stop()
    peak = forecast.loc[forecast["forecast_passengers"].idxmax()]
    total_col, peak_col = st.columns(2)
    total_col.metric("Пассажиров за сутки", f"{forecast.forecast_passengers.sum():,}".replace(",", " "))
    peak_col.metric(f"Пик в {peak.timestamp:%H:%M}", f"{peak.forecast_passengers} пасс./ч")
    flow_chart(forecast, "forecast_passengers", "#BA542B", hourly=True)
    with st.expander("Все 24 часа"):
        st.dataframe(pd.DataFrame({
            "Время": forecast.timestamp.dt.strftime("%H:%M"),
            "Прогноз, пассажиров": forecast.forecast_passengers,
        }), hide_index=True, width="stretch")
