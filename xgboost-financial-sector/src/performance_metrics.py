from __future__ import annotations
from typing import Dict
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from xgboost import XGBClassifier

from src.modeling import score_dataset


def calculate_ks(y_true: pd.Series, y_score: pd.Series) -> float:
    """
    Calculate the Kolmogorov-Smirnov (KS) statistic: the maximum separation
    between the cumulative score distributions of the positive and negative
    classes.

    Args:
        y_true (pd.Series): True binary target values.
        y_score (pd.Series): Predicted scores (probabilities of class 1).

    Returns:
        float: KS statistic in [0, 1].
    """
    y_true_arr: np.ndarray = np.asarray(y_true)
    y_score_arr: np.ndarray = np.asarray(y_score)
    score_positive: np.ndarray = y_score_arr[y_true_arr == 1]
    score_negative: np.ndarray = y_score_arr[y_true_arr == 0]
    return float(ks_2samp(score_positive, score_negative).statistic)

def calculate_classification_metrics(
    y_true: pd.Series,
    y_score: pd.Series,
    y_pred: pd.Series
) -> Dict[str, float]:
    """
    Calculate classification performance metrics for a single split.

    Args:
        y_true (pd.Series): True binary target values.
        y_score (pd.Series): Predicted scores (probabilities of class 1).
        y_pred (pd.Series): Predicted class labels.

    Returns:
        Dict[str, float]: Accuracy, precision, recall, F1-score, AUC-ROC, and KS.
    """
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_score),
        "ks": calculate_ks(y_true, y_score),
    }

def calculate_metrics_by_split(
    model: XGBClassifier,
    datasets: Dict[str, pd.DataFrame],
    targets: Dict[str, pd.Series]
) -> pd.DataFrame:
    """
    Calculate performance metrics for the model on each dataset split.

    Args:
        model (XGBClassifier): Trained XGBoost model.
        datasets (Dict[str, pd.DataFrame]): Dictionary of feature matrices by split name.
        targets (Dict[str, pd.Series]): Dictionary of true target variables by split name.

    Returns:
        pd.DataFrame: Metrics table with one row per split.
    """
    rows: list = []
    for split_name, X in datasets.items():
        y: pd.Series = targets[split_name]
        scores: pd.DataFrame = score_dataset(model, X)
        metrics: Dict[str, float] = calculate_classification_metrics(y, scores["score"], scores["prediction"])
        rows.append({
            "split": split_name,
            **metrics,
            "observations": len(X),
            "target_mean": float(y.mean()),
        })
    return pd.DataFrame(rows).sort_values(by="split").reset_index(drop=True)
