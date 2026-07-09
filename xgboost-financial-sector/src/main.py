from __future__ import annotations
from pathlib import Path
from typing import Dict, Any 
import pandas as pd

from src.config import ProjectConfig
from src.data_processing import (DatasetSplit, align_feature_matrices, build_feature_matrix, load_data, prepare_modeling_datasets, split_dataset)
from src.explainability import compute_shap_values, save_shap_summary_plot
from src.modeling import evaluate_model, get_global_feature_importance, score_dataset, train_xgboost_model
from src. segmentation import (
    assign_homogeneous_groups, 
    compute_group_feature_importance_from_shap,
    compute_group_feature_profiles,
    summarize_groups
)
from src.stability import calculate_group_psi_over_time

def run_pipeline(config: ProjectConfig) -> None:
    config.output_dir.mkdir(parents=True, exist_ok=True)
    raw_df: Any = load_data(config)
    modeling_df: Any = prepare_modeling_datasets(raw_df, config)
    splits: DatasetSplit = split_dataset(modeling_df, config)
    X_train, y_train, feature_names = build_feature_matrix(splits.train, config)
    X_validation, y_validation, _ = build_feature_matrix(splits.validation, config)
    X_test, y_test, _ = build_feature_matrix(splits.test, config)
    X_oot, y_oot, _ = build_feature_matrix(splits.oot, config)
    aligned_matrices: Dict[str, pd.DataFrame] = align_feature_matrices({
        "train": X_train,
        "validation": X_validation,
        "test": X_test,
        "oot": X_oot
    })
    model: Any = train_xgboost_model(
        aligned_matrices["train"],
        y_train,
        aligned_matrices["validation"],
        y_validation,
        config
    )
    metrics: Any = evaluate_model(
        model,
        datasets=aligned_matrices,
        targets = {
            "train": y_train,
            "validation": y_validation,
            "test": y_test,
            "oot": y_oot,
        })
    metrics.to_parquet(config.output_dir / "model_metrics.parquet.gzip", index=False)
    
    feature_importance: Any = get_global_feature_importance(model, feature_names=align_feature_matrices["train"].columns.to_list())
    feature_importance.to_parquet(config.output_dir / "global_feature_importance.parquet.gzip", index=False)

    oot_scored : Any = splits.oot.copy()
    oot_scored["score"] = score_dataset(model, X= aligned_matrices["oot"]).values
    oot_grouped: Any = assign_homogeneous_groups(df=oot_grouped, target_column= config.target_column)
    
    group_summary: Any = summarize_groups(df=oot_grouped, target_column=config.target_column)
    group_summary.to_parquet(config.output_dir/ "group_summary.parquet.gzip", index=False)

    shap_values, shap_importance = compute_shap_values(model, X= aligned_matrices["oot"])
    shap_importance.to_parquet(config.output_dir/ "shap_feature_importance", index= False)
    save_shap_summary_plot(shap_values, X=aligned_matrices["oot"], output_path= Path(config.output_dir)/ "shap_summary.png")

    shap_frame: Any = pd.DataFrame(shap_values.values, columns= aligned_matrices["oot"].columns)
    group_feature_importance: Any = compute_group_feature_importance_from_shap(
        shap_frame=shap_frame,
        grouped_df = oot_grouped,
        feature_columns= aligned_matrices["oot"].columns.tolist(),
    )
    group_profiles: Any = compute_group_feature_profiles(
        df = oot_grouped,
        feature_columns=[col for col in oot_grouped.columns if col not in {config.target_column, "Score"}],
    )
    group_profiles.to_parquet(config.output_dir/ "group_feature_profiles.parquet.gzip", index=False)

    full_scored: Any = modeling_df.copy()
    full_X, _, _ = build_feature_matrix(df= full_scored, config=ProjectConfig)
    full_X: Any = full_X.reindex(columns=aligned_matrices["train"].columns, fill_value=0)
    full_scored["score"] = score_dataset(model, X=full_X).values
    full_scored: Any = assign_homogeneous_groups(df= full_scored, n_groups=config.score_bins)

    psi_df: Any = calculate_group_psi_over_time(df=full_scored)
    psi_df.to_parquet(config.output_dir/"group_psi_over_time.parquet.gzip", index=False)

    if __name__ == "__main__":
        run_pipeline(config=ProjectConfig())


