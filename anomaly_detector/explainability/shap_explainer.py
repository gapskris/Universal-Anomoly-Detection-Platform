import numpy as np
import pandas as pd

class SHAPExplainer:
    """
    Computes SHAP values for anomaly scores from Isolation Forest.
    Produces per-feature attributions explaining *why* each data point
    was flagged as an anomaly.
    """
    def __init__(self, model, feature_names: list = None):
        self.model = model
        self.feature_names = feature_names
        self._explainer = None

    def fit(self, X_background: np.ndarray):
        """Fit SHAP explainer using a background dataset sample."""
        import shap
        # Use a small sample for the background (TreeExplainer is fast)
        n_bg = min(100, len(X_background))
        idx = np.random.choice(len(X_background), n_bg, replace=False)
        background = X_background[idx]
        self._explainer = shap.TreeExplainer(self.model)
        return self

    def explain(self, X: np.ndarray) -> np.ndarray:
        """Compute SHAP values for input X. Returns array (n_samples, n_features)."""
        if self._explainer is None:
            raise ValueError("SHAPExplainer must be fitted before calling explain().")
        shap_values = self._explainer.shap_values(X)
        return shap_values

    def top_features(self, shap_values: np.ndarray, idx: int, top_n: int = 5) -> pd.DataFrame:
        """Return a DataFrame of the top contributing features for a specific sample."""
        vals = shap_values[idx]
        names = self.feature_names if self.feature_names else [f"feature_{i}" for i in range(len(vals))]
        df = pd.DataFrame({'feature': names, 'shap_value': vals})
        df['abs_shap'] = df['shap_value'].abs()
        df = df.sort_values('abs_shap', ascending=False).head(top_n)
        df['direction'] = df['shap_value'].apply(lambda v: '⬆ ANOMALY' if v > 0 else '⬇ NORMAL')
        return df[['feature', 'shap_value', 'direction']].reset_index(drop=True)

    def summary_report(self, shap_values: np.ndarray) -> pd.DataFrame:
        """Global feature importance: mean absolute SHAP value per feature."""
        mean_abs = np.abs(shap_values).mean(axis=0)
        names = self.feature_names if self.feature_names else [f"feature_{i}" for i in range(len(mean_abs))]
        df = pd.DataFrame({'feature': names, 'mean_abs_shap': mean_abs})
        return df.sort_values('mean_abs_shap', ascending=False).reset_index(drop=True)
