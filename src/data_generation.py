"""Create a reproducible synthetic hourly passenger-flow dataset."""
from __future__ import annotations

import math
from pathlib import Path

import pandas as pd

OUTPUT = Path("data/processed/passengers.csv")
START_DATE = "2026-09-01"
DEFAULT_DAYS = 56
DAY_NAMES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

WEEKDAY_PROFILE = [9, 6, 4, 3, 4, 12, 35, 78, 105, 72, 48, 42,
                   45, 46, 48, 55, 72, 100, 112, 84, 55, 38, 25, 15]
WEEKEND_PROFILE = [8, 6, 4, 3, 4, 7, 14, 24, 38, 52, 68, 82,
                   92, 98, 96, 88, 78, 65, 50, 38, 28, 20, 14, 10]
DAY_MULTIPLIERS = [0.94, 1.00, 1.02, 1.03, 1.08, 0.84, 0.76]
EVENT_DAYS = {6, 20, 34, 48}


class DeterministicRandom:
    """Small portable PRNG so the committed CSV can be regenerated exactly."""

    def __init__(self, seed: int = 42) -> None:
        self.state = seed & 0xFFFFFFFF

    def uniform(self) -> float:
        self.state = (1664525 * self.state + 1013904223) & 0xFFFFFFFF
        return (self.state + 0.5) / 4294967296

    def normal(self) -> float:
        u1 = max(self.uniform(), 1e-12)
        u2 = self.uniform()
        return math.sqrt(-2 * math.log(u1)) * math.cos(2 * math.pi * u2)


def generate_data(days: int = DEFAULT_DAYS, seed: int = 42) -> pd.DataFrame:
    """Generate hourly observations; small periods are allowed for unit tests."""
    if days < 1:
        raise ValueError("days must be positive")

    rng = DeterministicRandom(seed)
    timestamps = pd.date_range(START_DATE, periods=days * 24, freq="h")
    rows = []

    for day_index in range(days):
        day_start = timestamps[day_index * 24]
        temperature = round(
            11 + 4 * math.sin(2 * math.pi * day_index / DEFAULT_DAYS)
            + rng.normal() * 2,
            1,
        )
        rain = (
            round(0.5 + rng.uniform() * 8, 1)
            if rng.uniform() < 0.28
            else 0.0
        )
        event_flag = day_index in EVENT_DAYS

        for hour in range(24):
            timestamp = day_start + pd.Timedelta(hours=hour)
            day_of_week = int(timestamp.dayofweek)
            is_weekend = day_of_week >= 5
            profile = WEEKEND_PROFILE if is_weekend else WEEKDAY_PROFILE

            expected = profile[hour] * DAY_MULTIPLIERS[day_of_week]
            if event_flag:
                expected *= 1.20
            if rain > 0 and 6 <= hour <= 21:
                expected *= 0.94

            noise = rng.normal() * (math.sqrt(expected) * 0.28 + 2.5)
            passengers = max(0, math.floor(expected + noise + 0.5))

            rows.append({
                "timestamp": timestamp.strftime("%Y-%m-%d %H:%M:%S"),
                "date": timestamp.strftime("%Y-%m-%d"),
                "hour": hour,
                "day_of_week": day_of_week,
                "day_name": DAY_NAMES[day_of_week],
                "is_weekend": is_weekend,
                "temperature_c": temperature,
                "rain_mm": rain,
                "event_flag": event_flag,
                "passengers": passengers,
            })

    return pd.DataFrame(rows)


def main() -> None:
    data = generate_data()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(OUTPUT, index=False, lineterminator="\n")
    print(f"Сохранено {len(data)} строк в {OUTPUT}")
    print(
        f"Период {data['date'].min()} — {data['date'].max()}; "
        f"пассажиров {data['passengers'].min()}–{data['passengers'].max()}"
    )


if __name__ == "__main__":
    main()
