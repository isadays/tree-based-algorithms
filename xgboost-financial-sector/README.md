# xgboost-financial-sector

Project scaffold for a financial-sector classification workflow with:

1. Feature engineering on client data to capture trends
2. XGBoost classification (v1) with train/validation/test/ out-of-time splits 
3. SHAP explainability analysis
4. Homogeneous group segmentation based on model score
5. Performance metrics 
6. Feature importance evaluation by group 
7. Psi analysis across years to monitor temporal stability of groups

## Project structure 

- `src/config.py` - configuration file for project parameters
- `src/data_processing.py` - feature engineering and dataset splitting
- `src/modeling.py` - XGBoost model training and evaluation
- `src/explainability.py` - SHAP explainability analysis
- `src/segmentation.py` - homogeneous group segmentation based on model score
- `src/performance_metrics.py` - performance metrics calculation
- `src/feature_importance.py` - feature importance evaluation by group
- `src/psi_analysis.py` - PSI analysis across years to monitor temporal stability of groups
- `src/main.py` - main script to run the entire workflow
- `requirements.txt` - list of required Python packages

## Expected input data format

- The input data should be in CSV format with the following columns:
  - `client_id`: Unique identifier for each client
  - `feature_1`, `feature_2`, ..., `feature_n`: Numerical or categorical features for each client
  - `target`: Binary target variable indicating the class label (0 or 1)
  - `date`: Date of the observation (for out-of-time splits and PSI analysis)

  ## Main workflow

### 1. Feature Engineering
The pipeline creates:
- calendar variables from the date column (e.g., month, quarter, year)
- lagged features to capture trends over time
- first differences to capture changes in features over time
- rolling statistics (mean, std, min, max) over specified windows to capture trends and volatility
- trend features using linear regression on rolling windows to capture the direction of change
- interaction features between selected variables to capture non-linear relationships

### 2. Data Splitting
The dataset is split into train, validation, test, and out-of-time sets based on the date column to ensure temporal integrity. The splits are as follows:
- Train set: Used for model training
- Validation set: Used for hyperparameter tuning and model selection
- Test set: Used for final model evaluation
- Out-of-time set: Used for monitoring model performance on future data

### 3. XGBoost Classification
The pipeline trains an XGBoost classifier on the training set and evaluates its performance on the validation and test sets:
- model metrics by split
- global feature importance

### 4. Performance Metrics
The pipeline calculates performance metrics for each split, including:
- Accuracy
- Precision
- Recall
- F1-score  
- AUC-ROC
- KS

### 5. SHAP Explainability Analysis
The pipeline performs SHAP explainability analysis to understand the contribution of each feature to the model's predictions. This includes:
- SHAP summary plots
- SHAP dependence plots
- SHAP force plots for individual predictions
- SHAP feature importance ranking

### 6. Homogeneous Group Segmentation
The pipeline segments clients into homogeneous groups based on their model scores. This includes:
- Defining score thresholds for segmentation
- Assigning clients to groups based on their scores

### 7. Feature Importance Evaluation by Group
The pipeline evaluates feature importance for each homogeneous group to understand the drivers of model predictions within each segment. This includes:
- Calculating feature importance for each group
- Comparing feature importance across groups to identify differences in drivers

### 8. PSI Analysis
The pipeline performs Population Stability Index (PSI) analysis across years to monitor the temporal stability of the homogeneous groups. This includes:
- Calculating PSI for each group across different time periods
- Identifying groups with significant changes in distribution over time 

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
The output files will be generated in the `output/` directory and include:
- model_metrics.parquet: Performance metrics for each split
- global_feature_importance.parquet: Global feature importance ranking
- shap_summary_plots/: Directory containing SHAP summary plots
- shap_dependence_plots/: Directory containing SHAP dependence plots
- shap_force_plots/: Directory containing SHAP force plots for individual predictions
- homogeneous_groups.parquet: Client segmentation based on model scores
- group_feature_importance.parquet: Feature importance evaluation by group
- group_feature_profiles/: Directory containing feature profiles for each homogeneous group
- psi_analysis.parquet: PSI analysis results across years for each homogeneous group

## Configuration

The configuration file `src/config.py` contains parameters for the project, including:
- input data file path
- id/date/target column names
- feature engineering parameters (e.g., lag windows, rolling windows)
- categorical and numerical columns
- trend windows
- out-of-time split date
- XGBoost hyperparameters
- number of homogeneous groups