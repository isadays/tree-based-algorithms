from __future__ import annotations
from typing import Any
import pandas as pd

def assign_homogeneous_groups(
    df: pd.DataFrame,
    score_column: str = "score",
    n_groups: int = 10,
    labels: list[str] | None = None) -> pd.DataFrame:
    """
    Assign homogeneous groups based on the specified threshold.

    Args:
        df (pd.DataFrame): Input DataFrame containing the data.
        score_column (str): Column name containing the scores.
        n_groups (int): Number of groups to create.
        labels (list[str] | None): List of labels for the groups.

    Returns:
        pd.DataFrame: DataFrame with an additional column indicating homogeneous groups.
    """
    segmented: Any = df.copy()
    if labels is None:
        labels = [f"group_{i+1}" for i in range(n_groups)]
    segmented["homogeneous_group"] = pd.qcut(segmented[score_column], q=n_groups, labels=labels, duplicates="drop")
    return segmented

def summarize_groups(
    df: pd.DataFrame,
    target_column: str = "target",
    group_column: str = "homogeneous_group",
    score_column: str = "score") -> pd.DataFrame:
    """
    Summarize the homogeneous groups by calculating the mean score for each group.

    Args:
        df (pd.DataFrame): Input DataFrame containing the data.
        group_column (str): Column name indicating the homogeneous groups.
        score_column (str): Column name containing the scores.
        target_column (str): Column name containing the target variable.

    Returns:
        pd.DataFrame: DataFrame summarizing the mean score for each homogeneous group.
    """
    summary: Any = df.groupby(group_column, observed=False).agg(
        observations=(group_column, "size"),
        avg_score=(score_column, "mean"),
        bad_rate=(target_column, "mean")
    ).reset_index().sort_values(by="avg_score").reset_index(drop=True)
    return summary
