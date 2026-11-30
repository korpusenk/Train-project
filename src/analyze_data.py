"""Validate the passenger dataset and create lightweight SVG charts."""
from __future__ import annotations

import html
import json
from pathlib import Path

import pandas as pd

DATA = Path("data/processed/passengers.csv")
REPORT = Path("reports/data_quality_report.md")
FIGURES = Path("reports/figures")

REQUIRED_COLUMNS = {
    "timestamp", "date", "hour", "day_of_week", "day_name",
    "is_weekend", "temperature_c", "rain_mm", "event_flag", "passengers",
}


def render_line_chart(title: str, series: list[tuple[str, list[float], str]],
                      labels: list[str], output: Path, y_label: str) -> None:
    """Write a dependency-free SVG line chart."""
    width, height = 1000, 480
    left, right, top, bottom = 76, 28, 76, 92
    plot_w, plot_h = width - left - right, height - top - bottom
    values = [value for _, points, _ in series for value in points]
    y_max = max(10, max(values) * 1.12)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{left}" y="38" font-family="Arial,sans-serif" font-size="24" font-weight="bold" fill="#172033">{html.escape(title)}</text>',
    ]
    for tick in range(5):
        value = y_max * tick / 4
        y = top + plot_h - plot_h * tick / 4
        parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{width-right}" y2="{y:.1f}" stroke="#e5e7eb"/>')
        parts.append(f'<text x="{left-12}" y="{y+5:.1f}" text-anchor="end" font-family="Arial" font-size="12" fill="#596273">{value:.0f}</text>')
    parts.append(f'<text x="20" y="{top + plot_h/2:.1f}" transform="rotate(-90 20 {top + plot_h/2:.1f})" font-family="Arial" font-size="13" fill="#596273">{html.escape(y_label)}</text>')

    for name, points, color in series:
        coords = []
        for index, value in enumerate(points):
            x = left + (plot_w * index / max(1, len(points) - 1))
            y = top + plot_h - (plot_h * value / y_max)
            coords.append(f"{x:.1f},{y:.1f}")
        joined = " ".join(coords)
        parts.append(f'<polyline fill="none" stroke="{color}" stroke-width="3" stroke-linejoin="round" stroke-linecap="round" points="{joined}"/>')

    step = max(1, len(labels) // 8)
    for index in range(0, len(labels), step):
        x = left + plot_w * index / max(1, len(labels) - 1)
        parts.append(f'<text x="{x:.1f}" y="{height-54}" text-anchor="middle" font-family="Arial" font-size="11" fill="#596273">{html.escape(str(labels[index]))}</text>')

    legend_x = left
    for name, _, color in series:
        parts.append(f'<line x1="{legend_x}" y1="{height-22}" x2="{legend_x+24}" y2="{height-22}" stroke="{color}" stroke-width="3"/>')
        parts.append(f'<text x="{legend_x+32}" y="{height-17}" font-family="Arial" font-size="12" fill="#374151">{html.escape(name)}</text>')
        legend_x += 190
    parts.append("</svg>")
    output.write_text("\n".join(parts), encoding="utf-8")


def validate_data(data: pd.DataFrame) -> dict:
    missing_columns = sorted(REQUIRED_COLUMNS - set(data.columns))
    if missing_columns:
        raise ValueError(f"Отсутствуют обязательные столбцы: {missing_columns}")

    parsed = data.copy()
    parsed["timestamp"] = pd.to_datetime(parsed["timestamp"], errors="coerce")
    missing_cells = int(parsed.isna().sum().sum())
    duplicate_timestamps = int(parsed["timestamp"].duplicated().sum())
    negative_passengers = int((parsed["passengers"] < 0).sum())
    negative_rainfall = int((parsed["rain_mm"] < 0).sum())
    invalid_hours = int((~parsed["hour"].between(0, 23)).sum())
    invalid_weekdays = int((~parsed["day_of_week"].between(0, 6)).sum())
    intervals = parsed["timestamp"].diff().dropna()
    out_of_order = int((intervals <= pd.Timedelta(0)).sum())
    non_hourly_intervals = int((intervals != pd.Timedelta(hours=1)).sum())
    date_mismatch = int((parsed["date"] != parsed["timestamp"].dt.strftime("%Y-%m-%d")).sum())
    hour_mismatch = int((parsed["hour"] != parsed["timestamp"].dt.hour).sum())
    weekday_mismatch = int((parsed["day_of_week"] != parsed["timestamp"].dt.dayofweek).sum())
    weekend_expected = parsed["timestamp"].dt.dayofweek >= 5
    weekend_mismatch = int((parsed["is_weekend"].astype(bool) != weekend_expected).sum())

    checks = {
        "rows": int(len(parsed)),
        "columns": int(len(parsed.columns)),
        "date_start": str(parsed["date"].min()),
        "date_end": str(parsed["date"].max()),
        "missing_cells": missing_cells,
        "duplicate_timestamps": duplicate_timestamps,
        "negative_passengers": negative_passengers,
        "negative_rainfall": negative_rainfall,
        "invalid_hours": invalid_hours,
        "invalid_weekdays": invalid_weekdays,
        "out_of_order_timestamps": out_of_order,
        "non_hourly_intervals": non_hourly_intervals,
        "date_mismatch": date_mismatch,
        "hour_mismatch": hour_mismatch,
        "weekday_mismatch": weekday_mismatch,
        "weekend_mismatch": weekend_mismatch,
        "passengers_min": int(parsed["passengers"].min()),
        "passengers_max": int(parsed["passengers"].max()),
        "passengers_mean": round(float(parsed["passengers"].mean()), 2),
        "event_hours": int(parsed["event_flag"].sum()),
    }
    failures = [
        key for key in (
            "missing_cells", "duplicate_timestamps", "negative_passengers",
            "negative_rainfall", "invalid_hours", "invalid_weekdays",
            "out_of_order_timestamps", "non_hourly_intervals",
            "date_mismatch", "hour_mismatch", "weekday_mismatch",
            "weekend_mismatch",
        ) if checks[key] != 0
    ]
    if failures:
        raise ValueError(f"Не пройдены проверки качества данных: {failures}")
    if checks["rows"] < 28 * 24:
        raise ValueError("Набор данных должен содержать не менее четырёх недель почасовых наблюдений")
    return checks


def main() -> None:
    data = pd.read_csv(DATA)
    checks = validate_data(data)
    FIGURES.mkdir(parents=True, exist_ok=True)
    REPORT.parent.mkdir(parents=True, exist_ok=True)

    frame = data.copy()
    frame["timestamp"] = pd.to_datetime(frame["timestamp"])
    hourly = frame.groupby("hour")["passengers"].mean().reindex(range(24))
    daily = frame.groupby("date")["passengers"].sum()
    split = frame.groupby(["is_weekend", "hour"])["passengers"].mean()

    render_line_chart(
        "Средний пассажиропоток по часам",
        [("Все дни", hourly.tolist(), "#2563eb")],
        [f"{hour:02d}:00" for hour in range(24)],
        FIGURES / "hourly_profile.svg", "Пассажиров в час",
    )
    render_line_chart(
        "Суммарный пассажиропоток по дням",
        [("Пассажиры", daily.tolist(), "#0f766e")],
        [date[5:] for date in daily.index],
        FIGURES / "daily_passengers.svg", "Пассажиров в день",
    )
    render_line_chart(
        "Почасовой пассажиропоток: будни и выходные",
        [
            ("Будни", split.loc[False].reindex(range(24)).tolist(), "#2563eb"),
            ("Выходные", split.loc[True].reindex(range(24)).tolist(), "#d97706"),
        ],
        [f"{hour:02d}:00" for hour in range(24)],
        FIGURES / "weekday_weekend.svg", "Среднее число пассажиров в час",
    )

    check_rows = [
        ("Пропущенные значения", "missing_cells"),
        ("Повторяющиеся отметки времени", "duplicate_timestamps"),
        ("Отрицательное число пассажиров", "negative_passengers"),
        ("Отрицательные значения осадков", "negative_rainfall"),
        ("Некорректные значения часа", "invalid_hours"),
        ("Некорректные значения дня недели", "invalid_weekdays"),
        ("Нарушение порядка времени", "out_of_order_timestamps"),
        ("Интервалы, отличные от одного часа", "non_hourly_intervals"),
        ("Несоответствие даты отметке времени", "date_mismatch"),
        ("Несоответствие часа отметке времени", "hour_mismatch"),
        ("Несоответствие дня недели отметке времени", "weekday_mismatch"),
        ("Несоответствие признака выходного дня", "weekend_mismatch"),
    ]
    quality_table = "\n".join(
        f"| {label} | {checks[key]} |" for label, key in check_rows
    )
    report = f"""# Проверка качества данных и исследовательский анализ

## Описание набора данных

- Источник: синтетические данные, созданные скриптом `src/data_generation.py`.
- Частота наблюдений: один раз в час.
- Период: {checks['date_start']} — {checks['date_end']} ({checks['rows'] // 24} дней).
- Строк: {checks['rows']}; столбцов: {checks['columns']}.
- Целевая переменная: `passengers` — число пассажиров за один час.
- Дополнительные признаки: час, день недели, признак выходного, синтетическая температура, количество осадков и признак события.

## Проверка качества данных

| Проверка | Результат |
|---|---:|
{quality_table}

Все автоматические проверки качества данных пройдены.

## Описательная статистика

- Диапазон числа пассажиров: {checks['passengers_min']}–{checks['passengers_max']} за час.
- Среднее число пассажиров: {checks['passengers_mean']:.2f} за час.
- Общее число пассажиров по всем синтетическим почасовым наблюдениям: {int(frame['passengers'].sum())}.
- Среднее число пассажиров в будние дни: {frame.loc[~frame['is_weekend'], 'passengers'].mean():.2f} за час.
- Среднее число пассажиров в выходные дни: {frame.loc[frame['is_weekend'], 'passengers'].mean():.2f} за час.
- Число наблюдений с признаком события: {checks['event_hours']} часов.

## Интерпретация результатов

Нулевые значения в таблице означают отсутствие нарушений по перечисленным проверкам, но не подтверждают точность будущей модели прогноза. Её качество оценивается отдельно на тестовой выборке.

## Основные наблюдения

- В будние дни заметны утренний и вечерний пики пассажиропотока.
- В выходные повышенный пассажиропоток смещён на дневные и послеобеденные часы.
- Признаки осадков и событий добавлены как синтетический контекст для дальнейших экспериментов с признаками модели.
- Все закономерности смоделированы для учебного прототипа и не являются официальной транспортной статистикой.

## Графики

- [Средний пассажиропоток по часам](figures/hourly_profile.svg)
- [Суммарный пассажиропоток по дням](figures/daily_passengers.svg)
- [Сравнение будней и выходных](figures/weekday_weekend.svg)

## Повторное формирование данных и отчёта

```bash
python -m src.data_generation
python -m src.analyze_data
```
"""
    REPORT.write_text(report, encoding="utf-8")
    print(json.dumps(checks, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
