from __future__ import annotations
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
import mlflow
import mlflow.xgboost
import pandas as pd
from xgboost import XGBClassifier

from src.config import ProjectConfig


def configure_mlflow(config: ProjectConfig) -> None:
    """
    Point MLflow at the project's tracking store and experiment. The
    MLFLOW_TRACKING_URI environment variable, if set, takes precedence over
    config.mlflow_tracking_uri (matching MLflow's own convention).
    """
    tracking_uri: str = os.environ.get("MLFLOW_TRACKING_URI", config.mlflow_tracking_uri)
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(config.mlflow_experiment_name)

def log_dataframe_artifact(df: pd.DataFrame, filename: str, artifact_path: str | None = None) -> None:
    """
    Log a DataFrame as a CSV artifact under the current MLflow run.

    Args:
        df (pd.DataFrame): DataFrame to log.
        filename (str): File name (with extension) to give the artifact.
        artifact_path (str | None): Sub-directory within the run's artifact store.
    """
    with TemporaryDirectory() as tmp_dir:
        tmp_file: Path = Path(tmp_dir) / filename
        df.to_csv(tmp_file, index=False)
        mlflow.log_artifact(str(tmp_file), artifact_path=artifact_path)

def log_metrics_by_split(metrics_df: pd.DataFrame, split_column: str = "split") -> None:
    """
    Log each numeric metric in a per-split metrics table to MLflow, prefixed by
    split name (e.g. "test_ks", "validation_roc_auc").

    Args:
        metrics_df (pd.DataFrame): Output of performance_metrics.calculate_metrics_by_split.
        split_column (str): Column identifying the split name.
    """
    for _, row in metrics_df.iterrows():
        split_name: Any = row[split_column]
        for column, value in row.items():
            if column == split_column or not isinstance(value, (int, float)):
                continue
            mlflow.log_metric(f"{split_name}_{column}", float(value))

def log_xgboost_model(model: XGBClassifier, artifact_path: str = "model") -> None:
    """
    Log a trained XGBoost sklearn-API model to the current MLflow run.
    """
    mlflow.xgboost.log_model(model, artifact_path=artifact_path)
