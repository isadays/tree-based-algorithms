from __future__ import annotations
from typing import Dict, List, Tuple, Any
from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import ProjectConfig

@dataclass
class DatasetSplit:
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame
    oot: pd.DataFrame

def load_data(config: ProjectConfig) -> pd.DataFrame:
    """
   Load the dataset from the specified path in the configuration.

    Args:
        config (ProjectConfig): Configuration for the project.

    Returns:
        pd.DataFrame: DataFrame containing the loaded data.
    """
    df: Any = pd.read_parquet(config.data_path)
    df[config.date_column] = pd.to_datetime(df[config.date_column])
    return df

def add_calendar_features(df: pd.DataFrame, date_column: str) -> pd.DataFrame:
    """
    Add calendar features to the DataFrame.

    Args:
        df (pd.DataFrame): Input DataFrame.
        date_column (str): Name of the date column.

    Returns:
        pd.DataFrame: DataFrame with added calendar features.
    """
    enriched: Any = df.copy()
    enriched['reference_year'] = enriched[date_column].dt.year
    enriched['reference_month'] = enriched[date_column].dt.month
    enriched['reference_quarter'] = enriched[date_column].dt.quarter
    return enriched

def add_trend_features(df: pd.DataFrame, config: ProjectConfig) -> pd.DataFrame:
    """
    Add trend features to the DataFrame based on specified windows.

    Args:
        df (pd.DataFrame): Input DataFrame.
        config (ProjectConfig): Configuration for the project.

    Returns:
        pd.DataFrame: DataFrame with added trend features.
    """
    enriched: Any = df.sort_values([config.id_column, config.date_column]).copy()
    numerical_features: list[str] = [col for col in config.numerical_features if col not in {config.target_column} and col in enriched.columns]
    for column in numerical_features:
        grouped: Any = enriched.groupby(config.id_column)[column]
        shifted: Any = grouped.shift(1)
        enriched[f"{column}_lag_1"] = shifted
        enriched[f"{column}_diff_1"] = enriched[column] - enriched[f"{column}_lag_1"]
        for window in config.trend_windows:
            # Roll within each client's shifted series so windows never mix
            # observations across different client_ids.
            rolling: Any = shifted.groupby(enriched[config.id_column]).rolling(window=window, min_periods=1)
            enriched[f"{column}_rolling_mean_{window}"] = rolling.mean().reset_index(level=0, drop=True)
            enriched[f"{column}_rolling_std_{window}"] = rolling.std().reset_index(level=0, drop=True)
            enriched[f"{column}_trend_ratio_{window}"] = np.where(
                enriched[f"{column}_rolling_mean_{window}"].abs() > 1e-9,
                enriched[column] / enriched[f"{column}_rolling_mean_{window}"],
                np.nan
            )
    return enriched

def prepare_modeling_dataset(df: pd.DataFrame, config: ProjectConfig) -> pd.DataFrame:
    """
    Prepare the dataset for modeling by adding features and dropping unnecessary columns.
    """
    prepared: Any = add_calendar_features(df, config.date_column)
    prepared = add_trend_features(prepared, config)
    prepared: Any = prepared.drop(columns=config.drop_features, errors='ignore')
    return prepared

def split_dataset(df: pd.DataFrame, config: ProjectConfig) -> DatasetSplit:
    """
    Split the dataset into training, validation, test, and out-of-time (OOT) sets.

    Args:
        df (pd.DataFrame): Input DataFrame.
        config (ProjectConfig): Configuration for the project.

    Returns:
        DatasetSplit: Dataclass containing the split datasets.
    """
    working_df: Any = df.copy()
    working_df["reference_year"] = working_df[config.date_column].dt.year
    if config.oot_year is not None:
        oot_year: int = config.oot_year
    else:
        oot_year: int = int(working_df["reference_year"].max())
    oot: Any = working_df[working_df["reference_year"] == oot_year].copy()
    dev: Any = working_df[working_df["reference_year"] < oot_year].copy()
    train_df, temp_df = train_test_split(
        dev,
        test_size=config.validation_size + config.test_size,
        random_state=config.random_seed,
        stratify=dev[config.target_column]
    )
    relative_test_size: float = config.test_size / (config.validation_size + config.test_size)
    validation_df, test_df = train_test_split(
        temp_df,
        test_size=relative_test_size,
        stratify=temp_df[config.target_column],
        random_state=config.random_seed
    )
    return DatasetSplit(
        train=train_df.reset_index(drop=True),
        validation=validation_df.reset_index(drop=True),
        test=test_df.reset_index(drop=True),
        oot=oot.reset_index(drop=True)
    )

def build_feature_matrix(df: pd.DataFrame, config: ProjectConfig) -> Tuple[pd.DataFrame, pd.Series, List[str]]:
    """
    Build the feature matrix (X) and target vector (y) for modeling.

    Args:
        df (pd.DataFrame): Input DataFrame.
        config (ProjectConfig): Configuration for the project.

    Returns:
        Tuple[pd.DataFrame, pd.Series, List[str]]: Feature matrix (X), target vector (y), and list of feature names.
    """
    exclude: set[str] = {
        config.id_column,
        config.date_column,
        config.target_column
    }
    feature_columns: List[str] = [col for col in df.columns if col not in exclude]
    X: Any = pd.get_dummies(df[feature_columns], columns=config.categorical_features, dummy_na=True)
    y: Any = df[config.target_column].astype(int)
    return X, y, X.columns.tolist()

def align_feature_matrices(matrices: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
    """
    Align feature matrices to have the same columns.

    Args:
        matrices (Dict[str, pd.DataFrame]): Dictionary of feature matrices.

    Returns:
        Dict[str, pd.DataFrame]: Dictionary of aligned feature matrices.
    """
    all_columns: list[Any] = sorted({column for matrix in matrices.values() for column in matrix.columns})

    return {
        name: matrix.reindex(columns=all_columns, fill_value=0)
        for name, matrix in matrices.items()
    }
