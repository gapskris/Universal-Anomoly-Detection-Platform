"""
UADP Autoencoder Explainability Module
=======================================
Provides reconstruction-loss decomposition for the PyTorch Autoencoder,
attributing the total anomaly score to individual input features/sensors.

This enables operators to answer the critical question:
  "Which sensor caused this anomaly alert?"

Key approach:
  - Per-feature squared reconstruction error: L_i = (x_i - x̂_i)²
  - Percentage contribution per feature: pct_i = L_i / sum(L_j)
  - Ranked attribution table with direction (over/under normal range)
"""

import numpy as np
import pandas as pd
import torch


class AutoencoderExplainer:
    """
    Explains PyTorch Autoencoder anomalies by decomposing reconstruction loss
    into individual feature contributions using squared residuals.

    Usage
    -----
    >>> explainer = AutoencoderExplainer(detector, feature_names=cols)
    >>> attrs = explainer.explain(X_windows)          # shape (n_windows, n_features_per_window)
    >>> report = explainer.top_features(attrs, sample_idx=0, top_n=5)
    >>> summary = explainer.global_summary(attrs)
    """

    def __init__(self, detector, feature_names: list = None):
        """
        Parameters
        ----------
        detector : AutoencoderDetector
            A fitted AutoencoderDetector instance (from anomaly_detector.models.seq_models).
        feature_names : list, optional
            Human-readable names for each input feature.
            If None, uses feature_0, feature_1, ...
        """
        self.detector = detector
        self.feature_names = feature_names

    def _get_reconstructions(self, X_windows: np.ndarray) -> tuple:
        """
        Forward-pass through the trained autoencoder and return both the
        original flattened input and the reconstructed output.

        Parameters
        ----------
        X_windows : np.ndarray, shape (n_windows, window_size, n_features)

        Returns
        -------
        x_orig : np.ndarray, shape (n_windows, input_dim)
        x_recon : np.ndarray, shape (n_windows, input_dim)
        """
        if self.detector.model is None:
            raise ValueError("AutoencoderDetector must be fitted before explaining.")

        n_windows, window_size, n_features = X_windows.shape
        X_flat = X_windows.reshape(n_windows, -1)
        X_tensor = torch.tensor(X_flat, dtype=torch.float32).to(self.detector.device)

        self.detector.model.eval()
        with torch.no_grad():
            recon = self.detector.model(X_tensor)

        return X_flat, recon.cpu().numpy()

    def explain(self, X_windows: np.ndarray) -> np.ndarray:
        """
        Compute per-feature reconstruction loss for every window.

        The loss for feature i in window j is:
            L_{j,i} = (x_{j,i} - x̂_{j,i})²

        This is then normalised to percentage contribution across the window.

        Parameters
        ----------
        X_windows : np.ndarray, shape (n_windows, window_size, n_features)

        Returns
        -------
        attributions : np.ndarray, shape (n_windows, n_features)
            Percentage contribution of each *original feature* to the total
            reconstruction error for that window. Values sum to 100 per row.
        """
        n_windows, window_size, n_features = X_windows.shape
        x_orig, x_recon = self._get_reconstructions(X_windows)

        # Per-flattened-dimension squared error: shape (n_windows, input_dim)
        squared_errors = (x_orig - x_recon) ** 2

        # Aggregate across the time dimension (window) to get per-feature total
        # Reshape to (n_windows, window_size, n_features) then sum over window axis
        squared_errors_3d = squared_errors.reshape(n_windows, window_size, n_features)
        per_feature_loss = squared_errors_3d.sum(axis=1)   # (n_windows, n_features)

        # Percentage attribution (add tiny epsilon to avoid div-by-zero)
        row_sums = per_feature_loss.sum(axis=1, keepdims=True) + 1e-12
        attributions = (per_feature_loss / row_sums) * 100.0
        return attributions

    def top_features(self, attributions: np.ndarray,
                     X_windows: np.ndarray,
                     sample_idx: int = 0,
                     top_n: int = 5) -> pd.DataFrame:
        """
        Return a ranked attribution table for a single anomalous window.

        Parameters
        ----------
        attributions : np.ndarray, shape (n_windows, n_features)
            Output of self.explain().
        X_windows : np.ndarray, shape (n_windows, window_size, n_features)
            Original windows (used to determine direction of deviation).
        sample_idx : int
            Index of the window to explain.
        top_n : int
            Number of top contributing features to return.

        Returns
        -------
        pd.DataFrame with columns:
            feature, contribution_pct, direction, mean_value
        """
        n_features = attributions.shape[1]
        names = self.feature_names if self.feature_names else \
                [f"feature_{i}" for i in range(n_features)]

        contributions = attributions[sample_idx]

        # Direction: compare this window's mean against overall training mean
        window_means = X_windows[sample_idx].mean(axis=0)       # (n_features,)
        overall_means = X_windows.mean(axis=(0, 1))             # (n_features,)
        directions = ["⬆ HIGH" if w > o else "⬇ LOW"
                      for w, o in zip(window_means, overall_means)]

        df = pd.DataFrame({
            "feature":           names,
            "contribution_%":    contributions,
            "direction":         directions,
            "window_mean":       window_means,
            "overall_mean":      overall_means
        })
        df = df.sort_values("contribution_%", ascending=False).head(top_n)
        df["contribution_%"] = df["contribution_%"].round(2)
        df["window_mean"]    = df["window_mean"].round(4)
        df["overall_mean"]   = df["overall_mean"].round(4)
        return df.reset_index(drop=True)

    def global_summary(self, attributions: np.ndarray) -> pd.DataFrame:
        """
        Compute a global feature importance summary across all windows.

        Uses the mean contribution percentage of each feature over all
        detected anomalous windows — highlights the most persistently
        problematic sensors/features.

        Parameters
        ----------
        attributions : np.ndarray, shape (n_windows, n_features)

        Returns
        -------
        pd.DataFrame with columns: feature, mean_contribution_%, std_contribution_%
        """
        n_features = attributions.shape[1]
        names = self.feature_names if self.feature_names else \
                [f"feature_{i}" for i in range(n_features)]

        df = pd.DataFrame({
            "feature":              names,
            "mean_contribution_%":  attributions.mean(axis=0).round(2),
            "std_contribution_%":   attributions.std(axis=0).round(2),
            "max_contribution_%":   attributions.max(axis=0).round(2),
        })
        return df.sort_values("mean_contribution_%", ascending=False).reset_index(drop=True)

    def text_report(self, attributions: np.ndarray,
                    X_windows: np.ndarray,
                    anomaly_indices: np.ndarray,
                    top_n: int = 5) -> str:
        """
        Generate a concise human-readable text report for all detected anomalies.

        Parameters
        ----------
        attributions : np.ndarray  — output of explain()
        X_windows    : np.ndarray  — original 3D windows
        anomaly_indices : np.ndarray — boolean or integer array of anomalous window indices
        top_n        : int

        Returns
        -------
        str : Formatted multi-line report
        """
        lines = ["\n=== Autoencoder Anomaly Explanation Report ==="]

        if isinstance(anomaly_indices[0], (bool, np.bool_)):
            indices = np.where(anomaly_indices)[0]
        else:
            indices = anomaly_indices

        if len(indices) == 0:
            lines.append("No anomalies detected — nothing to explain.")
            return "\n".join(lines)

        for i, idx in enumerate(indices[:10]):   # cap at first 10 for readability
            lines.append(f"\n--- Anomaly #{i+1} (Window Index {idx}) ---")
            df_top = self.top_features(attributions, X_windows,
                                       sample_idx=idx, top_n=top_n)
            for _, row in df_top.iterrows():
                lines.append(
                    f"  {row['feature']:30s} | {row['contribution_%']:6.2f}% | "
                    f"{row['direction']:8s} | "
                    f"val={row['window_mean']:.4f} (norm={row['overall_mean']:.4f})"
                )

        lines.append("\n--- Global Feature Importance (across all windows) ---")
        df_global = self.global_summary(attributions)
        for _, row in df_global.iterrows():
            lines.append(
                f"  {row['feature']:30s} | avg {row['mean_contribution_%']:5.2f}% ± "
                f"{row['std_contribution_%']:5.2f}%  |  peak {row['max_contribution_%']:5.2f}%"
            )

        return "\n".join(lines)
