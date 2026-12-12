"""Tests for hourly passenger forecasting."""
import joblib
import pandas as pd
import pytest

from src.data_generation import generate_data
from src.train_model import (
    FEATURES, add_features, chronological_split, forecast_day,
    predict_passengers, safe_mape, train_and_save,
)


def test_chronological_split_uses_last_two_weeks():
    data = add_features(generate_data(days=56))
    train, test = chronological_split(data)
    assert len(train) == 42 * 24
    assert len(test) == 14 * 24
    assert train["timestamp"].max() < test["timestamp"].min()
    assert test["timestamp"].is_monotonic_increasing


def test_preprocessing_defaults_for_app_and_keeps_original_unchanged():
    original = pd.DataFrame({"timestamp": ["2026-09-06 09:00:00"]})
    result = add_features(original)
    assert "rain_mm" not in original.columns
    assert "event_flag" not in original.columns
    assert result.loc[0, "is_weekend"] == 1
    assert result.loc[0, "rain_mm"] == 0
    assert result.loc[0, "event_flag"] == 0
    assert "passengers" not in FEATURES


def test_preprocessing_rejects_negative_rain():
    with pytest.raises(ValueError, match="rain_mm"):
        add_features(pd.DataFrame({"timestamp": ["2026-09-01"], "rain_mm": [-1]}))


def test_safe_mape_preserves_existing_zero_policy():
    assert safe_mape([0, 100], [100, 90]) == pytest.approx(10)
    assert safe_mape([0, 0], [1, 2]) is None


def test_training_artifacts_and_forecast_api(tmp_path):
    data_path = tmp_path / "passengers.csv"
    model_path = tmp_path / "passenger_model.joblib"
    metrics_path = tmp_path / "metrics.json"
    generate_data(days=56).to_csv(data_path, index=False)
    metrics = train_and_save(data_path, model_path, metrics_path)
    assert (metrics["train_rows"], metrics["test_rows"]) == (1008, 336)
    assert metrics["mae"] >= 0
    assert metrics["baseline_mae"] >= 0
    assert model_path.exists() and metrics_path.exists()
    assert joblib.load(model_path).n_features_in_ == len(FEATURES)
    hour = predict_passengers("2026-11-03 08:00:00", model_path=model_path)
    day = forecast_day("2026-11-03", model_path=model_path)
    assert isinstance(hour, int) and hour >= 0
    assert list(day.columns) == ["timestamp", "forecast_passengers"]
    assert len(day) == 24
    assert day.loc[8, "forecast_passengers"] == hour
    assert (day["forecast_passengers"] >= 0).all()


def test_metrics_on_holdout_and_default_context(tmp_path):
    import numpy as np
    from sklearn.metrics import mean_absolute_error

    data = generate_data()
    path = tmp_path / "data.csv"
    data.to_csv(path, index=False)
    scores = train_and_save(path, tmp_path / "forest.joblib", tmp_path / "scores.json")
    holdout = pd.DataFrame(scores["comparison"])
    assert holdout.actual.tolist() == data.passengers.tail(336).tolist()
    for column, prefix in [("forest", ""), ("boost", "boost_"), ("baseline", "baseline_")]:
        assert scores[prefix + "mae"] == pytest.approx(
            mean_absolute_error(holdout.actual, holdout[column]), abs=0.0001)
    boost = joblib.load(tmp_path / "boost.joblib")
    x = add_features(data.tail(336)).assign(event_flag=0, rain_mm=0.0)
    y = np.clip(boost.predict(x[FEATURES]), 0, None)
    assert scores["default_boost_mape"] == pytest.approx(safe_mape(holdout.actual, y))
    with pytest.raises(ValueError, match="Outdated"):
        forecast_day("2026-10-27", model_path=tmp_path / "boost.joblib", expected_digest="old")


@pytest.mark.parametrize("column,value", [("event_flag", 0.3), ("rain_mm", float("inf"))])
def test_bad_scenario(column, value):
    with pytest.raises(ValueError, match=column):
        add_features(pd.DataFrame({"timestamp": ["2026-10-27"], column: [value]}))
