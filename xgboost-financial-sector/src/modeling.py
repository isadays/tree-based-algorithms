from __future__ import annotations
from typing import Any, List
import pandas as pd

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
    model: Any = XGBClassifier(**config.model_params)
    model.fit(X_train, y_train, eval_set=[(X_train, y_train), (X_validation, y_validation)], verbose=False)
    return model

def score_dataset(model: XGBClassifier, X: pd.DataFrame) -> pd.DataFrame:
    """
    Score the dataset using the provided model and return predicted scores and labels.

    Args:
        model (XGBClassifier): Trained XGBoost model.
        X (pd.DataFrame): Features to score.

    Returns:
        pd.DataFrame: DataFrame with 'score' (predicted probability of class 1) and
            'prediction' (predicted class label) columns, aligned to X's index.
    """
    y_pred_proba: Any = model.predict_proba(X)[:, 1]
    y_pred: Any = model.predict(X)
    return pd.DataFrame({"score": y_pred_proba, "prediction": y_pred}, index=X.index)

def get_global_feature_importance(model: XGBClassifier, feature_names: List[str]) -> pd.DataFrame:
    """
    Get the global feature importance from the trained model.

    Args:
        model (XGBClassifier): Trained XGBoost model.
        feature_names (list[str]): List of feature names.

    Returns:
        pd.DataFrame: DataFrame containing feature names and their corresponding importance scores.
    """
    booster: Any = model.get_booster()
    gain_scores: dict = booster.get_score(importance_type='gain')
    weight_scores: dict = booster.get_score(importance_type='weight')
    cover_scores: dict = booster.get_score(importance_type='cover')
    # get_score omits features that were never split on, so look them up by
    # name individually rather than relying on dict ordering/length.
    importance: Any = pd.DataFrame({
        "feature": feature_names,
        "importance_gain": [gain_scores.get(name, 0.0) for name in feature_names],
        "importance_weight": [weight_scores.get(name, 0.0) for name in feature_names],
        "importance_cover": [cover_scores.get(name, 0.0) for name in feature_names],
    })
    return importance.sort_values(by="importance_gain", ascending=False).reset_index(drop=True)
