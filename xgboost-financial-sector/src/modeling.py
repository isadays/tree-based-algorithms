from __future__ import annotations
from typing import Dict, Any
import pandas as pd
from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score, f1

from xgboost import XGBClassifier
from src.config import ProjectConfig


def train_xgboost_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_validation: pd.DataFrame,
    y_validation: pd.Series,
    config: ProjectConfig
) -> XGBClassifier:
    """
    Train an XGBoost model using the provided training data and configuration.

    Args:
        X_train (pd.DataFrame): Training features.
        y_train (pd.Series): Training target variable.
        X_validation (pd.DataFrame): Validation features.
        y_validation (pd.Series): Validation target variable.
        config (ProjectConfig): Configuration for the project.

    Returns:
        XGBClassifier: Trained XGBoost model.
    """
    model : Any = XGBClassifier(**config.model_params)
    model.fit(X_train, y_train, eval_set=[(X_train, y_train),(X_validation, y_validation)], verbose=False)
    return model

def score_dataset(model: XGBClassifier, X: pd.DataFrame, y: pd.Series) -> Dict[str, float]:
    """
    Score the dataset using the provided model and return evaluation metrics.

    Args:
        model (XGBClassifier): Trained XGBoost model.
        X (pd.DataFrame): Features to score.
        y (pd.Series): True target variable.

    Returns:
        Dict[str, float]: Dictionary containing evaluation metrics.
    """
    y_pred_proba : Any = model.predict_proba(X)[:, 1]
    y_pred : Any = model.predict(X)
    return pd.Series({y_pred_proba, y_pred}, index=['y_pred_proba', 'y_pred'], name=["score", "prediction"])

def evaluate_model(model:XGBClassifier, datasets:Dict[str,pd.DataFrame], targets:Dict[str,pd.Series]) -> pd.DataFrame:
    """
    Evaluate the model on multiple datasets and return evaluation metrics.

    Args:
        model (XGBClassifier): Trained XGBoost model.
        datasets (Dict[str, pd.DataFrame]): Dictionary of datasets to evaluate.
        targets (Dict[str, pd.Series]): Dictionary of true target variables corresponding to the datasets.

    Returns:
        pd.DataFrame: DataFrame containing evaluation metrics for each dataset.
    """
    rows: list[Any] = []
    for split_name, X in datasets.items():
        y : Any = targets[split_name]
        scores : Any = score_dataset(model, X, y)
        metrics : Any = {
            "roc_auc": roc_auc_score(y, scores["y_pred_proba"]),
            "accuracy": accuracy_score(y, scores["y_pred"]),
            "precision": precision_score(y, scores["y_pred"]),
            "recall": recall_score(y, scores["y_pred"]),
            "f1": f1(y, scores["y_pred"]),
            "observations": len(X),
            "target_mean": float(y.mean())
        }
        rows.append({**{"split": split_name}, **metrics})
    return pd.DataFrame(rows).sort_values(by="split").reset_index(drop=True)

def get_global_importance(model:XGBClassifier, feature_names:list[str]) -> pd.DataFrame:
    """
    Get the global feature importance from the trained model.

    Args:
        model (XGBClassifier): Trained XGBoost model.
        feature_names (list[str]): List of feature names.

    Returns:
        pd.DataFrame: DataFrame containing feature names and their corresponding importance scores.
    """
    importance : Any =pd.DataFrame({
        "feature": feature_names,
        "importance_gain": model.feature_importances_,
        "importance_weight": model.get_booster().get_score(importance_type='weight').values(),
        "importance_cover": model.get_booster().get_score(importance_type='cover').values()
    })
    return importance.sort_values(by="importance_gain", ascending=False).reset_index(drop=True)