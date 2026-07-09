from __future__ import annotations
import numpy as np
import pandas as pd
from typing import Any

def calculate_psi(expected: pd.Series, actual: pd.Series, epsilon: float=1e-6) -> float:
    """
    Calculate the Population Stability Index (PSI) between two distributions.

    Args:
        expected (pd.Series): Expected distribution (baseline).
        actual (pd.Series): Actual distribution (current).
        epsilon (float): Small value to avoid division by zero.

    Returns:
        float: Calculated PSI value.
    """
    expected_pct: Any = (expected/ expected.sum()).clip(lower=epsilon)
    actual_pct: Any = (actual / actual.sum()).clip(lower=epsilon)
    psi: Any = (expected_pct - actual_pct) * np.log(expected_pct / actual_pct)
    return psi.sum()

def calculate_group_psi_over_time(
    df: pd.DataFrame,
    year_column: str = "reference_year",
    group_column: str = "homogeneous_group",
    baseline_year: int|None = None
    ) -> pd.DataFrame:
    """
    Calculate PSI for each group over time.

    Args:
        df (pd.DataFrame): Input DataFrame containing the data.
        year_column (str): Column name indicating the years.
        group_column (str): Column name indicating the homogeneous groups.
        baseline_year (int | None): Year to use as the baseline distribution.

    Returns:
        pd.DataFrame: DataFrame containing PSI values for each group over time.
    """
    working: Any = df.copy()
    if baseline_year is None:
        baseline_year = df[year_column].min()
    baseline_distribution: Any = (
        working.loc[working[year_column] == baseline_year, group_column].value_counts(normalize=False).sort_index()
    )
    rows: list[Any] = []
    for year in sorted(working[year_column].dropna().unique()):
        current_distribution: Any = (
            working.loc[working[year_column] == year, group_column].value_counts(normalize=False).sort_index()
        ).reindex(baseline_distribution.index, fill_value=0)
        psi_value: Any = calculate_psi(baseline_distribution, current_distribution)
        rows.append({"baseline_year": baseline_year, "year": year, "psi": psi_value})
    return pd.DataFrame(rows)