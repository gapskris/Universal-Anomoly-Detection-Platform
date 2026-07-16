import numpy as np
from scipy import stats

class DriftDetector:
    """
    Monitors data distributions across time windows using the
    Kolmogorov-Smirnov (KS) test. Raises a drift warning when
    the current window's distribution diverges significantly from
    the reference (training) window.
    """
    def __init__(self, alpha: float = 0.05, window_size: int = 100):
        self.alpha = alpha
        self.window_size = window_size
        self.reference_data = None
        self.drift_history = []

    def fit(self, X: np.ndarray):
        """Store training data as the reference distribution."""
        self.reference_data = X
        return self

    def detect(self, X_new: np.ndarray) -> dict:
        """
        Compare new data window against the reference using KS test.
        Returns a dict with per-feature drift status and p-values.
        """
        if self.reference_data is None:
            raise ValueError("DriftDetector must be fitted first.")

        results = {
            'drift_detected': False,
            'features_drifted': [],
            'p_values': [],
            'ks_statistics': []
        }

        n_features = X_new.shape[1] if X_new.ndim > 1 else 1
        X_ref_2d = self.reference_data if self.reference_data.ndim > 1 else self.reference_data.reshape(-1, 1)
        X_new_2d = X_new if X_new.ndim > 1 else X_new.reshape(-1, 1)

        n_features_checked = min(n_features, X_ref_2d.shape[1])
        corrected_alpha = self.alpha / max(1, n_features_checked)  # Bonferroni correction

        for j in range(n_features_checked):
            ks_stat, p_value = stats.ks_2samp(X_ref_2d[:, j], X_new_2d[:, j])
            results['p_values'].append(round(p_value, 4))
            results['ks_statistics'].append(round(ks_stat, 4))
            if p_value < corrected_alpha:
                results['drift_detected'] = True
                results['features_drifted'].append(j)

        self.drift_history.append(results)
        return results

    def report(self, feature_names: list = None) -> str:
        """Generate a human-readable drift report."""
        if not self.drift_history:
            return "No drift checks have been performed."

        latest = self.drift_history[-1]
        lines = ["\n=== Concept Drift Report ==="]
        if latest['drift_detected']:
            lines.append("STATUS: ⚠ DRIFT DETECTED")
        else:
            lines.append("STATUS: ✓ No drift detected")

        for i, (ks, p) in enumerate(zip(latest['ks_statistics'], latest['p_values'])):
            name = feature_names[i] if feature_names and i < len(feature_names) else f"Feature {i}"
            drifted = "⚠ DRIFTED" if i in latest['features_drifted'] else "OK"
            lines.append(f"  {name:30s} | KS={ks:.4f} | p={p:.4f} | {drifted}")
        return "\n".join(lines)
