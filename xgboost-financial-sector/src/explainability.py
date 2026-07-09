from __future__ import annotations
from pathlib import Path
import pandas as pd
import shap 
from xgboost import XGBClassifier
import matplotlib.pyplot as plt

def comput_shap_values(model: XGBClassifier, X: pd.DataFrame) -> tuple[shap.Explanation, pd.DataFrame]:
    """
    Compute SHAP values for the given model and input data.

    Args:
        model (XGBClassifier): Trained XGBoost model.
        X (pd.DataFrame): Input features for which to compute SHAP values.

    Returns:
        Tuple[shap.Explanation, pd.DataFrame]: Explanation object containing SHAP values and DataFrame containing mean SHAP values.
    """
    explainer = shap.TreeExplainer(model)
    shap_values = explainer(X)
    mean_shap_values = pd.DataFrame(shap_values.values, columns=X.columns).mean().sort_values(ascending=False)
    return shap_values,mean_shap_values

def save_shap_values(shap_values: shap.Explanation, mean_shap_values: pd.DataFrame, output_dir: Path) -> None:
    """
    Save SHAP values and mean SHAP values to the specified output directory.

    Args:
        shap_values (shap.Explanation): Explanation object containing SHAP values.
        mean_shap_values (pd.DataFrame): DataFrame containing mean SHAP values.
        output_dir (Path): Directory where the SHAP values will be saved.
    """
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    shap.summary_plot(shap_values, show=False)
    plt.tight_layout()
    plt.savefig(output_dir, dpi=200, bbox_inches='tight')
    plt.close()

