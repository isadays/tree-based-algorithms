"""
Generate a synthetic client-level dataset matching this project's expected
schema, for exercising the pipeline end-to-end before real data is wired up.

Usage:
    python -m scripts.generate_synthetic_data
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd

OUTPUT_PATH = Path(__file__).resolve().parent.parent / "data.parquet"
N_CLIENTS = 300
YEARS = [2021, 2022, 2023, 2024]


def generate_synthetic_data(n_clients: int = N_CLIENTS, years: list[int] = YEARS, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for client_id in range(n_clients):
        base_1 = rng.normal(50, 10)
        base_2 = rng.normal(0, 1)
        risk = rng.normal(0, 1)
        for year in years:
            for month in range(1, 13):
                date = pd.Timestamp(year=year, month=month, day=1)
                feature_1 = base_1 + rng.normal(0, 5) + 0.5 * risk * (month / 12)
                feature_2 = base_2 + rng.normal(0, 1)
                feature_3 = rng.choice(["A", "B", "C"])
                logit = -2 + 0.03 * (feature_1 - 50) + 0.4 * feature_2 + 0.8 * risk
                prob = 1 / (1 + np.exp(-logit))
                target = rng.binomial(1, prob)
                rows.append({
                    "client_id": client_id,
                    "date": date,
                    "feature_1": feature_1,
                    "feature_2": feature_2,
                    "feature_3": feature_3,
                    "target": target,
                })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = generate_synthetic_data()
    df.to_parquet(OUTPUT_PATH, index=False)
    print(f"Wrote {len(df)} rows to {OUTPUT_PATH}")
