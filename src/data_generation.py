"""Generate reproducible synthetic hourly passenger counts."""
from pathlib import Path
import numpy as np
import pandas as pd

OUTPUT = Path("data/processed/passengers.csv")

def generate_data(days: int = 56, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2026-09-01", periods=24 * days, freq="h")
    rows = []
    for timestamp in dates:
        hour = timestamp.hour
        weekend = timestamp.dayofweek >= 5
        peak = 100 if hour in (7, 8, 9, 17, 18, 19) and not weekend else 0
        daytime = 45 if 6 <= hour <= 22 else 6
        baseline = daytime + peak + (15 if weekend and 11 <= hour <= 19 else 0)
        passengers = max(0, round(baseline + rng.normal(0, 10)))
        rows.append({"timestamp": timestamp, "passengers": passengers})
    return pd.DataFrame(rows)

if __name__ == "__main__":
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    data = generate_data()
    data.to_csv(OUTPUT, index=False)
    print(f"Saved {len(data)} rows to {OUTPUT}")
