"""Train an hourly passenger-flow forecaster and save evaluation outputs."""
from pathlib import Path
import json
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

DATA = Path("data/processed/passengers.csv")
MODEL = Path("models/passenger_model.joblib")
METRICS = Path("reports/metrics.json")
FEATURES = ["hour", "day_of_week", "is_weekend"]

def add_features(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    result["timestamp"] = pd.to_datetime(result["timestamp"])
    result["hour"] = result["timestamp"].dt.hour
    result["day_of_week"] = result["timestamp"].dt.dayofweek
    result["is_weekend"] = (result["day_of_week"] >= 5).astype(int)
    return result

def safe_mape(actual, predicted):
    actual = pd.Series(actual).reset_index(drop=True)
    predicted = pd.Series(predicted).reset_index(drop=True)
    valid = actual != 0
    return float((abs((actual[valid] - predicted[valid]) / actual[valid])).mean() * 100) if valid.any() else None

def main():
    data = add_features(pd.read_csv(DATA)).sort_values("timestamp")
    cutoff = int(len(data) * 0.8)
    train, test = data.iloc[:cutoff], data.iloc[cutoff:]
    model = RandomForestRegressor(n_estimators=100, random_state=42, min_samples_leaf=3)
    model.fit(train[FEATURES], train["passengers"])
    predicted = model.predict(test[FEATURES])
    hour_means = train.groupby("hour")["passengers"].mean()
    baseline = test["hour"].map(hour_means).fillna(train["passengers"].mean())
    metrics = {
        "mae": float(mean_absolute_error(test["passengers"], predicted)),
        "mape": safe_mape(test["passengers"], predicted),
        "baseline_mae": float(mean_absolute_error(test["passengers"], baseline)),
        "baseline_mape": safe_mape(test["passengers"], baseline),
        "test_rows": len(test)
    }
    MODEL.parent.mkdir(parents=True, exist_ok=True)
    METRICS.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL)
    METRICS.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(metrics)

if __name__ == "__main__":
    main()
