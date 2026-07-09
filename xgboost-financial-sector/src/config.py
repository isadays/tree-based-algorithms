from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional


@dataclass
class ProjectConfig:
    """
    Project configuration for the evaluation framework.
    """
    data_path: Path = Path("data.parquet")
    output_dir: Path = Path("output")
    id_column: str = "client_id"
    date_column: str = "date"
    target_column: str = "target"
    oot_year: Optional[int] = None
    validation_size: float = 0.2
    test_size: float = 0.2
    random_seed: int = 42
    score_bins: int = 10
    psi_bins: int = 10
    # Defaults match scripts/generate_synthetic_data.py's schema; replace with
    # your real feature columns.
    categorical_features: List[str] = field(default_factory=lambda: ["feature_3"])
    numerical_features: List[str] = field(default_factory=lambda: ["feature_1", "feature_2"])
    trend_windows: List[int] = field(default_factory=lambda: [3, 6, 12])
    drop_features: List[str] = field(default_factory=list)
    model_params: dict = field(default_factory=lambda: {
        "objective": "binary:logistic",
        "eval_metric": "auc",
        "learning_rate": 0.1,
        "max_depth": 6,
        "n_estimators": 100,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "random_state": 42,
    })

    # MLflow tracking
    mlflow_tracking_uri: str = "mlruns"
    mlflow_experiment_name: str = "xgboost-financial-sector"

    # Optuna hyperparameter search (objective: maximize validation KS)
    optuna_n_trials: int = 50
    optuna_timeout: Optional[int] = None
