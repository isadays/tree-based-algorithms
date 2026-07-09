"""
Convert the raw "Give Me Some Credit" training CSV into this project's
expected schema (client_id, date, features, target) and write it to
data.parquet.

This source dataset is cross-sectional: one row per borrower, no repeated
observations over time. This pipeline's lag/rolling/trend features and
OOT/PSI-by-year analysis assume panel data (multiple dates per client_id).
To keep the pipeline mechanically runnable against this dataset, each row is
assigned a synthetic date spread across a few years. This date carries no
real chronological meaning for these borrowers -- it exists only so the
OOT split and calendar features have something to work with. Consequently:
  - the lag_1/diff_1 engineered features will be NaN for every row (each
    client_id has exactly one observation), and XGBoost will simply learn
    to ignore them (native missing-value handling), so they're harmless.
  - the PSI-across-years output does not reflect real temporal drift, only
    drift in an arbitrary random date assignment.

Usage:
    python -m scripts.prepare_give_me_some_credit_data
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd

RAW_PATH = Path(__file__).resolve().parent.parent / "raw_data" / "cs-training.csv"
OUTPUT_PATH = Path(__file__).resolve().parent.parent / "data.parquet"

FEATURE_COLUMNS = [
    "RevolvingUtilizationOfUnsecuredLines",
    "age",
    "NumberOfTime30-59DaysPastDueNotWorse",
    "DebtRatio",
    "MonthlyIncome",
    "NumberOfOpenCreditLinesAndLoans",
    "NumberOfTimes90DaysLate",
    "NumberRealEstateLoansOrLines",
    "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfDependents",
]


def prepare_data(raw_path: Path = RAW_PATH, seed: int = 42) -> pd.DataFrame:
    raw = pd.read_csv(raw_path, index_col=0)
    df = raw.rename(columns={"SeriousDlqin2yrs": "target"})
    df.insert(0, "client_id", range(1, len(df) + 1))

    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2018-01-01")
    random_days = rng.integers(0, 3 * 365, size=len(df))
    df["date"] = start + pd.to_timedelta(random_days, unit="D")

    return df[["client_id", "date", *FEATURE_COLUMNS, "target"]]


if __name__ == "__main__":
    df = prepare_data()
    df.to_parquet(OUTPUT_PATH, index=False)
    print(f"Wrote {len(df)} rows to {OUTPUT_PATH}")
    print(f"target rate: {df['target'].mean():.4f}")
