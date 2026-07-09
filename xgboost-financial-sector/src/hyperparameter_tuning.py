from __future__ import annotations
from typing import Any, Dict
import optuna
import pandas as pd
from xgboost import XGBClassifier

from src.config import ProjectConfig
from src.modeling import score_dataset
from src.performance_metrics import calculate_ks


def build_trial_params(trial: optuna.Trial, config: ProjectConfig) -> Dict[str, Any]:
    """
    Sample an XGBoost hyperparameter set for a single Optuna trial, keeping the
    objective/eval_metric/random_state fixed from the base config.
    """
    return {
        "objective": config.model_params.get("objective", "binary:logistic"),
        "eval_metric": config.model_params.get("eval_metric", "auc"),
        "random_state": config.random_seed,
        "n_estimators": trial.suggest_int("n_estimators", 100, 800, step=50),
        "max_depth": trial.suggest_int("max_depth", 2, 10),
        "learning_rate": trial.suggest_float("learning_rate", 0.005, 0.3, log=True),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 20),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
        "gamma": trial.suggest_float("gamma", 1e-8, 5.0, log=True),
    }

def run_optuna_search(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_validation: pd.DataFrame,
    y_validation: pd.Series,
    config: ProjectConfig,
) -> optuna.Study:
    """
    Run an Optuna study that searches XGBoost hyperparameters to maximize the
    validation-set KS statistic.

    Args:
        X_train, y_train: Training feature matrix and target.
        X_validation, y_validation: Validation feature matrix and target, used
            as the objective's evaluation split.
        config (ProjectConfig): Configuration for the project (search budget,
            fixed model params, random seed).

    Returns:
        optuna.Study: The completed study, with study.best_params and
            study.best_value (validation KS) available.
    """
    def objective(trial: optuna.Trial) -> float:
        params: Dict[str, Any] = build_trial_params(trial, config)
        model: XGBClassifier = XGBClassifier(**params)
        model.fit(X_train, y_train, eval_set=[(X_validation, y_validation)], verbose=False)
        scores: pd.DataFrame = score_dataset(model, X_validation)
        return calculate_ks(y_validation, scores["score"])

    study: optuna.Study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=config.random_seed),
    )
    study.optimize(objective, n_trials=config.optuna_n_trials, timeout=config.optuna_timeout)
    return study

def best_model_params(study: optuna.Study, config: ProjectConfig) -> Dict[str, Any]:
    """
    Merge the best trial's hyperparameters with the fixed objective/eval_metric/
    random_state, ready to pass into train_xgboost_model's config.model_params.
    """
    return {
        "objective": config.model_params.get("objective", "binary:logistic"),
        "eval_metric": config.model_params.get("eval_metric", "auc"),
        "random_state": config.random_seed,
        **study.best_params,
    }
