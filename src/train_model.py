"""Train and evaluate a simple hourly passenger-flow forecast (WSP-362)."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed/passengers.csv"
MODEL = ROOT / "models/passenger_model.joblib"
METRICS = ROOT / "reports/metrics.json"

# Future forecasts need only a date/time, planned events and a rain estimate.
# Temperature is excluded: it does not influence the synthetic data generator.
FEATURES = ["hour", "day_of_week", "is_weekend", "rain_mm", "event_flag"]


def add_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Prepare features, without changing the caller's data.

    If weather/event context is unknown at prediction time, assume a dry
    day without a special event. These assumptions are not a weather forecast.
    """
    result = frame.copy()
    result["timestamp"] = pd.to_datetime(result["timestamp"], errors="raise")
    if result["timestamp"].isna().any():
        raise ValueError("timestamp must not contain missing values")
    result["hour"] = result["timestamp"].dt.hour
    result["day_of_week"] = result["timestamp"].dt.dayofweek
    result["is_weekend"] = (result["day_of_week"] >= 5).astype(int)
    if "rain_mm" not in result.columns:
        result["rain_mm"] = 0.0
    if "event_flag" not in result.columns:
        result["event_flag"] = False
    result["rain_mm"] = pd.to_numeric(result["rain_mm"], errors="raise")
    if result[FEATURES].isna().any().any():
        raise ValueError("model input contains missing values")
    if (result["rain_mm"] < 0).any():
        raise ValueError("rain_mm cannot be negative")
    result["event_flag"] = result["event_flag"].astype(int)
    if not result["event_flag"].isin([0, 1]).all():
        raise ValueError("event_flag must be a boolean or 0/1")
    return result


def safe_mape(actual, predicted) -> float | None:
    """MAPE (%) for nonzero actual values; None if all actuals are zero."""
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    if actual.shape != predicted.shape:
        raise ValueError("actual and predicted must have the same shape")
    valid = actual != 0
    if not valid.any():
        return None
    return float(np.mean(np.abs((actual[valid] - predicted[valid]) / actual[valid])) * 100)


def chronological_split(data: pd.DataFrame, test_days: int = 14):
    """Reserve the last test_days for evaluation, without shuffling."""
    ordered = data.sort_values("timestamp").reset_index(drop=True)
    test_start = ordered["timestamp"].max().normalize() - pd.Timedelta(days=test_days - 1)
    train = ordered.loc[ordered["timestamp"] < test_start].copy()
    test = ordered.loc[ordered["timestamp"] >= test_start].copy()
    if train.empty or test.empty:
        raise ValueError("Need training data and a nonempty test period")
    return train, test


def train_and_save(
    data_path: Path = DATA,
    model_path: Path = MODEL,
    metrics_path: Path = METRICS,
) -> dict:
    """Fit on historical records; evaluate only on the last 14 days."""
    data = add_features(pd.read_csv(data_path))
    if data["passengers"].isna().any() or (data["passengers"] < 0).any():
        raise ValueError("passengers must be nonnegative and not missing")
    train, test = chronological_split(data)
    model = RandomForestRegressor(
        n_estimators=200, min_samples_leaf=5, random_state=42, n_jobs=-1
    )
    model.fit(train[FEATURES], train["passengers"])
    predicted = np.clip(model.predict(test[FEATURES]), 0, None)

    # Stronger baseline than a global average: expected traffic for each
    # (weekday/weekend, hour) group, learned ONLY from training observations.
    hour_means = train.groupby(["is_weekend", "hour"])["passengers"].mean()
    baseline = test.set_index(["is_weekend", "hour"]).index.map(hour_means)
    baseline = pd.Series(baseline, index=test.index).fillna(train["passengers"].mean())

    metrics = {
        "mae": float(mean_absolute_error(test["passengers"], predicted)),
        "mape": safe_mape(test["passengers"], predicted),
        "baseline_mae": float(mean_absolute_error(test["passengers"], baseline)),
        "baseline_mape": safe_mape(test["passengers"], baseline),
        "train_rows": len(train),
        "test_rows": len(test),
        "train_start": str(train["timestamp"].min()),
        "train_end": str(train["timestamp"].max()),
        "test_start": str(test["timestamp"].min()),
        "test_end": str(test["timestamp"].max()),
        "model": "RandomForestRegressor",
        "baseline": "Mean passengers grouped by is_weekend and hour (train only)",
        "features": FEATURES,
        "mape_note": "Rows with zero actual passengers are excluded from MAPE",
    }
    model_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return metrics


def predict_passengers(
    timestamp: str | pd.Timestamp,
    rain_mm: float = 0.0,
    event_flag: bool = False,
    model_path: Path = MODEL,
) -> int:
    """Return a nonnegative hourly passenger forecast (rounded to an integer)."""
    features = add_features(pd.DataFrame({
        "timestamp": [timestamp], "rain_mm": [rain_mm], "event_flag": [event_flag],
    }))
    model = joblib.load(model_path)
    return int(np.rint(np.clip(model.predict(features[FEATURES])[0], 0, None)))


def forecast_day(
    date: str | pd.Timestamp,
    rain_mm: float = 0.0,
    event_flag: bool = False,
    model_path: Path = MODEL,
) -> pd.DataFrame:
    """Return 24 hourly forecasts; ready for a Streamlit line chart."""
    day = pd.Timestamp(date).normalize()
    frame = pd.DataFrame({
        "timestamp": pd.date_range(day, periods=24, freq="h"),
        "rain_mm": rain_mm,
        "event_flag": event_flag,
    })
    features = add_features(frame)
    model = joblib.load(model_path)
    predicted = np.rint(np.clip(model.predict(features[FEATURES]), 0, None)).astype(int)
    return pd.DataFrame({"timestamp": frame["timestamp"], "forecast_passengers": predicted})


def main() -> None:
    print(json.dumps(train_and_save(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
