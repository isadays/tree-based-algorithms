from __future__ import annotations
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict
import mlflow
import pandas as pd

from src.config import ProjectConfig
from src.data_processing import (
    DatasetSplit, align_feature_matrices, build_feature_matrix, load_data,
    prepare_modeling_dataset, split_dataset
)
from src.explainability import compute_shap_values, save_shap_summary_plot
from src.feature_importance import (
    compute_group_feature_importance_from_shap, compute_group_feature_profiles,
    rank_feature_importance_by_group
)
from src.hyperparameter_tuning import best_model_params, run_optuna_search
from src.modeling import get_global_feature_importance, prune_dominant_features, score_dataset, train_xgboost_model
from src.performance_metrics import calculate_metrics_by_split
from src.segmentation import assign_homogeneous_groups, summarize_groups
from src.stability import calculate_group_psi_over_time
from src.tracking import configure_mlflow, log_dataframe_artifact, log_metrics_by_split, log_xgboost_model


def run_pipeline(config: ProjectConfig) -> None:
    config.output_dir.mkdir(parents=True, exist_ok=True)

    raw_df: pd.DataFrame = load_data(config)
    modeling_df: pd.DataFrame = prepare_modeling_dataset(raw_df, config)
    splits: DatasetSplit = split_dataset(modeling_df, config)

    X_train, y_train, feature_names = build_feature_matrix(splits.train, config)
    X_validation, y_validation, _ = build_feature_matrix(splits.validation, config)
    X_test, y_test, _ = build_feature_matrix(splits.test, config)
    X_oot, y_oot, _ = build_feature_matrix(splits.oot, config)
    aligned_matrices: Dict[str, pd.DataFrame] = align_feature_matrices({
        "train": X_train,
        "validation": X_validation,
        "test": X_test,
        "oot": X_oot,
    })
    targets: Dict[str, pd.Series] = {
        "train": y_train,
        "validation": y_validation,
        "test": y_test,
        "oot": y_oot,
    }

    configure_mlflow(config)
    with mlflow.start_run(run_name="xgboost_financial_sector"):
        mlflow.log_params({
            "train_observations": len(X_train),
            "validation_observations": len(X_validation),
            "test_observations": len(X_test),
            "oot_observations": len(X_oot),
            "n_features_before_pruning": len(aligned_matrices["train"].columns),
            "optuna_n_trials": config.optuna_n_trials,
        })

        # 1. Optuna search for the hyperparameters that maximize validation KS.
        study = run_optuna_search(
            aligned_matrices["train"], y_train,
            aligned_matrices["validation"], y_validation,
            config,
        )
        mlflow.log_metric("optuna_best_validation_ks", study.best_value)
        final_params: Dict[str, Any] = best_model_params(study, config)
        mlflow.log_params({f"model_{key}": value for key, value in final_params.items()})
        final_config: ProjectConfig = replace(config, model_params=final_params)

        # 2. Train the final model with the tuned hyperparameters, dropping any
        # feature whose gain-importance share exceeds the configured threshold
        # (retrained until no single feature dominates, or the iteration cap
        # is hit).
        if config.max_feature_importance_share is not None:
            model, final_feature_names, dropped_features = prune_dominant_features(
                aligned_matrices["train"], y_train,
                aligned_matrices["validation"], y_validation,
                final_config,
                max_importance_share=config.max_feature_importance_share,
                max_iterations=config.max_feature_pruning_iterations,
            )
        else:
            model = train_xgboost_model(
                aligned_matrices["train"], y_train,
                aligned_matrices["validation"], y_validation,
                final_config,
            )
            final_feature_names = aligned_matrices["train"].columns.tolist()
            dropped_features = []

        aligned_matrices = {name: matrix[final_feature_names] for name, matrix in aligned_matrices.items()}
        mlflow.log_param("dropped_dominant_features", ", ".join(dropped_features) or "none")
        mlflow.log_param("n_features_after_pruning", len(final_feature_names))
        log_xgboost_model(model)

        # 3. Performance metrics by split (accuracy, precision, recall, f1, roc_auc, ks).
        metrics_df: pd.DataFrame = calculate_metrics_by_split(model, aligned_matrices, targets)
        metrics_df.to_parquet(config.output_dir / "model_metrics.parquet.gzip", index=False)
        log_metrics_by_split(metrics_df)
        log_dataframe_artifact(metrics_df, "model_metrics.csv")

        # 4. Global feature importance.
        feature_importance_df: pd.DataFrame = get_global_feature_importance(
            model, feature_names=final_feature_names
        )
        feature_importance_df.to_parquet(config.output_dir / "global_feature_importance.parquet.gzip", index=False)
        log_dataframe_artifact(feature_importance_df, "global_feature_importance.csv")

        # 5. Score the OOT set and segment it into homogeneous groups.
        oot_scored: pd.DataFrame = splits.oot.copy()
        oot_scores: pd.DataFrame = score_dataset(model, aligned_matrices["oot"])
        oot_scored["score"] = oot_scores["score"].values
        oot_scored["prediction"] = oot_scores["prediction"].values
        oot_grouped: pd.DataFrame = assign_homogeneous_groups(
            df=oot_scored, score_column="score", n_groups=config.score_bins
        )

        group_summary: pd.DataFrame = summarize_groups(
            df=oot_grouped, target_column=config.target_column, score_column="score"
        )
        group_summary.to_parquet(config.output_dir / "group_summary.parquet.gzip", index=False)
        log_dataframe_artifact(group_summary, "group_summary.csv")

        # 6. SHAP explainability on the OOT set.
        shap_values, shap_importance = compute_shap_values(model, aligned_matrices["oot"])
        shap_importance_df: pd.DataFrame = shap_importance.rename("mean_abs_shap").rename_axis("feature").reset_index()
        shap_importance_df.to_parquet(config.output_dir / "shap_feature_importance.parquet.gzip", index=False)
        log_dataframe_artifact(shap_importance_df, "shap_feature_importance.csv")

        shap_summary_path: Path = config.output_dir / "shap_summary.png"
        save_shap_summary_plot(shap_values, X=aligned_matrices["oot"], output_path=shap_summary_path)
        mlflow.log_artifact(str(shap_summary_path))

        # 7. Feature importance evaluation by group.
        shap_frame: pd.DataFrame = pd.DataFrame(shap_values.values, columns=aligned_matrices["oot"].columns)
        group_feature_importance: pd.DataFrame = compute_group_feature_importance_from_shap(
            shap_frame=shap_frame,
            grouped_df=oot_grouped,
            feature_columns=aligned_matrices["oot"].columns.tolist(),
        )
        group_feature_importance.to_parquet(config.output_dir / "group_feature_importance.parquet.gzip", index=False)
        log_dataframe_artifact(group_feature_importance, "group_feature_importance.csv")

        top_drivers_by_group: pd.DataFrame = rank_feature_importance_by_group(group_feature_importance)
        top_drivers_by_group.to_parquet(config.output_dir / "top_drivers_by_group.parquet.gzip", index=False)
        log_dataframe_artifact(top_drivers_by_group, "top_drivers_by_group.csv")

        excluded_columns = {config.id_column, config.date_column, config.target_column, "score", "prediction", "homogeneous_group"}
        group_profiles: pd.DataFrame = compute_group_feature_profiles(
            df=oot_grouped,
            feature_columns=[col for col in oot_grouped.columns if col not in excluded_columns],
        )
        group_profiles.to_parquet(config.output_dir / "group_feature_profiles.parquet.gzip", index=False)
        log_dataframe_artifact(group_profiles, "group_feature_profiles.csv")

        # 8. PSI analysis across years on the full (train+validation+test+oot) population.
        full_scored: pd.DataFrame = modeling_df.copy()
        full_X, _, _ = build_feature_matrix(df=full_scored, config=config)
        full_X = full_X.reindex(columns=aligned_matrices["train"].columns, fill_value=0)
        full_scored["score"] = score_dataset(model, full_X)["score"].values
        full_scored = assign_homogeneous_groups(df=full_scored, score_column="score", n_groups=config.score_bins)

        psi_df: pd.DataFrame = calculate_group_psi_over_time(df=full_scored)
        psi_df.to_parquet(config.output_dir / "group_psi_over_time.parquet.gzip", index=False)
        log_dataframe_artifact(psi_df, "group_psi_over_time.csv")


if __name__ == "__main__":
    run_pipeline(config=ProjectConfig())
