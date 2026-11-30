import pandas as pd

from src.data_generation import generate_data
from src.train_model import add_features, safe_mape


def test_generate_data_has_expected_rows_and_columns():
    data = generate_data(days=7, seed=7)
    assert len(data) == 7 * 24
    assert list(data.columns) == ["timestamp", "passengers"]
    assert data["passengers"].ge(0).all()


def test_generate_data_is_reproducible():
    first = generate_data(days=3, seed=123)
    second = generate_data(days=3, seed=123)
    pd.testing.assert_frame_equal(first, second)


def test_add_features_creates_expected_time_features():
    frame = pd.DataFrame({"timestamp": ["2026-11-30 08:00:00", "2026-11-29 12:00:00"]})
    result = add_features(frame)
    assert result.loc[0, "hour"] == 8
    assert result.loc[0, "day_of_week"] == 0
    assert result.loc[0, "is_weekend"] == 0
    assert result.loc[1, "is_weekend"] == 1


def test_safe_mape_ignores_zero_actual_values():
    assert safe_mape([0, 100], [50, 90]) == 10.0


def test_safe_mape_returns_none_when_all_actuals_are_zero():
    assert safe_mape([0, 0], [1, 2]) is None
