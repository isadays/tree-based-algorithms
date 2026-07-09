from __future__ import annotations
from typing import Any
import pandas as pd

def compute_group_feature_profiles(
    df: pd.DataFrame,
    group_column: str = "homogeneous_group",
    feature_columns: list[str] | None = None
    ) -> pd.DataFrame:
    """
    Compute average feature values for each homogeneous group.

    Args:
        df (pd.DataFrame): Input DataFrame containing the data.
        group_column (str): Column name indicating the homogeneous groups.
        feature_columns (list[str] | None): List of feature column names.

    Returns:
        pd.DataFrame: DataFrame containing feature profiles for each homogeneous group.
    """
    numeric_features: list[str] = [
        col for col in (feature_columns or []) if pd.api.types.is_numeric_dtype(df[col])
    ]
    profiles: Any = (
        df.groupby(group_column, observed=False)[numeric_features]
        .mean()
        .reset_index()
    )
    return profiles

def compute_group_feature_importance_from_shap(
    shap_frame: pd.DataFrame,
    grouped_df: pd.DataFrame,
    feature_columns: list[str],
    group_column: str = "homogeneous_group"
    ) -> pd.DataFrame:
    """
    Compute feature importance for each homogeneous group based on mean absolute
    SHAP values (raw signed means would let positive and negative contributions
    cancel out within a group).

    Args:
        shap_frame (pd.DataFrame): DataFrame containing SHAP values, aligned by
            position with grouped_df.
        grouped_df (pd.DataFrame): DataFrame with homogeneous groups.
        feature_columns (list[str]): List of feature column names.
        group_column (str): Column name indicating the homogeneous groups.

    Returns:
        pd.DataFrame: DataFrame containing mean absolute SHAP importance for each
            homogeneous group.
    """
    merged: Any = pd.concat(
        [
            grouped_df[[group_column]].reset_index(drop=True),
            shap_frame[feature_columns].abs().reset_index(drop=True),
        ],
        axis=1,
    )
    importance: Any = (
        merged.groupby(group_column, observed=False)[feature_columns]
        .mean()
        .reset_index()
    )
    return importance

def rank_feature_importance_by_group(
    group_importance: pd.DataFrame,
    group_column: str = "homogeneous_group",
    top_n: int = 10
    ) -> pd.DataFrame:
    """
    Rank features by importance within each homogeneous group, to compare the
    main drivers of the model's predictions across groups.

    Args:
        group_importance (pd.DataFrame): Output of compute_group_feature_importance_from_shap,
            one row per group and one column per feature.
        group_column (str): Column name indicating the homogeneous groups.
        top_n (int): Number of top features to keep per group.

    Returns:
        pd.DataFrame: Long-format DataFrame with columns [group_column, "feature",
            "importance", "rank"], sorted by group and rank.
    """
    feature_columns: list[str] = [col for col in group_importance.columns if col != group_column]
    long_importance: Any = group_importance.melt(
        id_vars=group_column, value_vars=feature_columns, var_name="feature", value_name="importance"
    )
    long_importance["rank"] = (
        long_importance.groupby(group_column, observed=False)["importance"]
        .rank(method="first", ascending=False)
        .astype(int)
    )
    ranked: Any = long_importance[long_importance["rank"] <= top_n]
    return ranked.sort_values(by=[group_column, "rank"]).reset_index(drop=True)
