# xgboost-financial-sector

Project scaffold for a financial-sector classification workflow with:

1. Feature engineering on client data to capture trends
2. XGBoost classification (v1) with train/validation/test/out-of-time splits
3. Optuna hyperparameter tuning to maximize validation-set KS
4. SHAP explainability analysis
5. Homogeneous group segmentation based on model score
6. Performance metrics
7. Feature importance evaluation by group
8. PSI analysis across years to monitor temporal stability of groups
9. MLflow experiment tracking of the model, metrics, and all artifacts

## Project structure

- `src/config.py` - configuration file for project parameters
- `src/data_processing.py` - feature engineering and dataset splitting
- `src/modeling.py` - XGBoost model training, scoring, and global feature importance
- `src/hyperparameter_tuning.py` - Optuna search for XGBoost hyperparameters that maximize validation KS
- `src/performance_metrics.py` - performance metrics calculation (accuracy, precision, recall, F1, AUC-ROC, KS)
- `src/explainability.py` - SHAP explainability analysis
- `src/segmentation.py` - homogeneous group segmentation based on model score
- `src/feature_importance.py` - feature importance evaluation by group
- `src/stability.py` - PSI analysis across years to monitor temporal stability of groups
- `src/tracking.py` - MLflow logging helpers (metrics, artifacts, model)
- `src/main.py` - main script to run the entire workflow
- `requirements.txt` - list of required Python packages

## Expected input data format

- The input data should be in **parquet** format with the following columns:
  - `client_id`: Unique identifier for each client
  - `feature_1`, `feature_2`, ..., `feature_n`: Numerical or categorical features for each client
  - `target`: Binary target variable indicating the class label (0 or 1)
  - `date`: Date of the observation (for out-of-time splits and PSI analysis)

## Main workflow

### 1. Feature Engineering
The pipeline creates:
- calendar variables from the date column (year, month, quarter)
- lagged features (lag 1) per client to capture trends over time
- first differences to capture changes in features over time
- rolling statistics (mean, std) per client over the configured windows, computed strictly on past values (shifted by 1) to avoid leakage
- a trend ratio (current value divided by the rolling mean) per window to capture the direction of change

### 2. Data Splitting
The dataset is split into train, validation, test, and out-of-time sets based on the date column to ensure temporal integrity. The splits are as follows:
- Train set: Used for model training
- Validation set: Used for hyperparameter tuning and model selection
- Test set: Used for final model evaluation
- Out-of-time set: Used for monitoring model performance on future data

### 3. XGBoost Classification
The pipeline trains an XGBoost classifier on the training set and evaluates its performance on the validation, test, and OOT sets:
- model metrics by split
- global feature importance (gain, weight, cover)

### 4. Hyperparameter Tuning (Optuna)
Before training the final model, the pipeline runs an Optuna study that samples XGBoost hyperparameters (`n_estimators`, `max_depth`, `learning_rate`, `subsample`, `colsample_bytree`, `min_child_weight`, `reg_alpha`, `reg_lambda`, `gamma`) and maximizes the **KS statistic on the validation set**. The best trial's parameters are then used to train the final model. The number of trials is controlled by `config.optuna_n_trials`.

### 5. Performance Metrics
The pipeline calculates performance metrics for each split, including:
- Accuracy
- Precision
- Recall
- F1-score
- AUC-ROC
- KS

### 6. SHAP Explainability Analysis
The pipeline performs SHAP explainability analysis on the OOT set to understand the contribution of each feature to the model's predictions. This includes:
- a SHAP summary plot
- global SHAP feature importance ranking (mean absolute SHAP value per feature)

> SHAP dependence and force plots are not implemented yet — only the summary plot and importance ranking are currently generated.

### 7. Homogeneous Group Segmentation
The pipeline segments clients into homogeneous groups based on their model scores. This includes:
- Binning clients into `config.score_bins` score-based quantile groups
- Summarizing each group's average score and bad rate

### 8. Feature Importance Evaluation by Group
The pipeline evaluates feature importance for each homogeneous group to understand the drivers of model predictions within each segment. This includes:
- Feature profiles (average feature values) per group
- Mean absolute SHAP importance per feature, per group
- A ranked comparison of the top drivers for each group

### 9. PSI Analysis
The pipeline performs Population Stability Index (PSI) analysis across years to monitor the temporal stability of the homogeneous groups' distributions. This includes:
- Calculating PSI for the group distribution in each year relative to the earliest (baseline) year

### 10. MLflow Experiment Tracking
Every pipeline run logs to MLflow under the experiment configured in `config.mlflow_experiment_name`, using the tracking store at `config.mlflow_tracking_uri` (a local `mlruns/` folder by default). Each run logs:
- dataset split sizes and feature count
- the best validation KS found by Optuna, and the final model's hyperparameters
- performance metrics for every split (prefixed by split name, e.g. `test_ks`, `oot_roc_auc`)
- the trained XGBoost model
- all output tables (metrics, feature importance, group summary, group feature importance/profiles, PSI) as CSV artifacts
- the SHAP summary plot image

The `MLFLOW_TRACKING_URI` environment variable, if set, takes precedence over `config.mlflow_tracking_uri` — use it to point runs at a tracking server instead of the local folder:
```bash
mlflow server --port 5000               # in one terminal
MLFLOW_TRACKING_URI=http://127.0.0.1:5000 python -m src.main   # in another
```

To inspect a local file-based store instead:
```bash
mlflow ui --backend-store-uri <config.mlflow_tracking_uri>
```

## Installation
```bash
pip install -r requirements.txt
```

## Execution
To run the entire workflow, execute the following command:
```bash
python -m src.main
```

## Output files
The output files are generated in the `output/` directory (and mirrored as MLflow run artifacts):
- `model_metrics.parquet.gzip`: Performance metrics for each split
- `global_feature_importance.parquet.gzip`: Global feature importance ranking (gain/weight/cover)
- `shap_feature_importance.parquet.gzip`: Global mean absolute SHAP importance ranking
- `shap_summary.png`: SHAP summary plot
- `group_summary.parquet.gzip`: Homogeneous group sizes, average score, and bad rate (OOT set)
- `group_feature_importance.parquet.gzip`: Mean absolute SHAP importance per feature, per homogeneous group
- `top_drivers_by_group.parquet.gzip`: Top-ranked feature drivers per homogeneous group
- `group_feature_profiles.parquet.gzip`: Average feature values per homogeneous group
- `group_psi_over_time.parquet.gzip`: PSI of the group distribution across years, relative to the baseline year

## Configuration

The configuration file `src/config.py` contains parameters for the project, including:
- input data path (`data_path`, parquet) and output directory (`output_dir`)
- id/date/target column names
- feature engineering parameters (trend windows for lag/rolling/trend-ratio features)
- categorical and numerical feature lists
- out-of-time split year (`oot_year`; defaults to the most recent year in the data if not set)
- validation/test split sizes and random seed
- base XGBoost parameters (`model_params`; `objective`/`eval_metric` are kept fixed, the rest are tuned by Optuna)
- number of homogeneous score groups (`score_bins`)
- Optuna search budget (`optuna_n_trials`, `optuna_timeout`)
- MLflow tracking store and experiment name (`mlflow_tracking_uri`, `mlflow_experiment_name`)
