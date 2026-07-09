from __future__ import annotations
from pathlib import Path
import pandas as pd
import shap
from xgboost import XGBClassifier
import matplotlib.pyplot as plt

def compute_shap_values(model: XGBClassifier, X: pd.DataFrame) -> tuple[shap.Explanation, pd.Series]:
    """
    Compute SHAP values for the given model and input data.

    Args:
        model (XGBClassifier): Trained XGBoost model.
        X (pd.DataFrame): Input features for which to compute SHAP values.

    Returns:
        Tuple[shap.Explanation, pd.Series]: Explanation object containing SHAP values and
            Series of mean absolute SHAP values per feature, sorted descending.
    """
    explainer = shap.TreeExplainer(model)
    shap_values = explainer(X)
    mean_shap_values = pd.DataFrame(shap_values.values, columns=X.columns).abs().mean().sort_values(ascending=False)
    return shap_values, mean_shap_values

def save_shap_summary_plot(shap_values: shap.Explanation, X: pd.DataFrame, output_path: Path) -> None:
    """
    Render a SHAP summary plot and save it to the specified output path.

    Args:
        shap_values (shap.Explanation): Explanation object containing SHAP values.
        X (pd.DataFrame): Feature matrix the SHAP values were computed on.
        output_path (Path): File path where the plot image will be saved.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    shap.summary_plot(shap_values.values, X, show=False)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches='tight')
    plt.close()
