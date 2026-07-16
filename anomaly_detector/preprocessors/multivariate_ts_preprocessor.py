"""
UADP Multivariate Time-Series Preprocessor
============================================
Enables correlation-aware anomaly detection across multiple co-dependent
time-series metrics (e.g., CPU + Memory + Latency + Error Rate in SRE).

The Problem with Univariate Analysis
--------------------------------------
Standard time-series detectors (Seasonal ESD) analyse ONE metric at a time.
But in real SRE environments:
  - CPU spike is NORMAL if request volume is high
  - CPU spike is ANOMALOUS if request volume is zero
  
These conditional dependencies are invisible to univariate models.

Solution: Rolling Correlation Matrix Features
----------------------------------------------
For each time window W, compute:
  1. Windowed z-scores for each metric (removes trend/seasonality)
  2. Pairwise Pearson correlations across features in the window
  3. Correlation deviation from a reference (training) correlation baseline
  
The feature vector for each window combines:
  - Statistical moments: [mean, std, min, max] per metric
  - Correlation deviation: Frobenius norm of (C_window - C_reference)
  
This turns multivariate correlation breakdown into a detectable scalar signal.

Usage
-----
>>> prep = MultivariateTimeSeriesPreprocessor(window_size=30)
>>> X = prep.fit_transform(df, exclude_cols=['timestamp'])
>>> # X shape: (n_windows, n_features_per_window)
>>> # Pass X to any tabular detector (IsolationForest recommended)
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


class MultivariateTimeSeriesPreprocessor:
    """
    Sliding-window feature extractor for multivariate time-series data.

    Extracts correlation-aware features that capture cross-metric dependencies
    (e.g., CPU vs memory co-movement), enabling detection of anomalies that
    are invisible to univariate methods.

    Parameters
    ----------
    window_size : int
        Number of time steps in each window (default 30).
    step_size : int
        Step between consecutive windows (default 1 for maximum sensitivity;
        increase for speed on large datasets).
    include_correlation : bool
        If True, appends pairwise correlation deviation features. Default True.
    include_moments : bool
        If True, appends [mean, std, min, max] per feature per window. Default True.
    """

    def __init__(self, window_size: int = 30, step_size: int = 1,
                 include_correlation: bool = True,
                 include_moments: bool = True):
        self.window_size = window_size
        self.step_size = step_size
        self.include_correlation = include_correlation
        self.include_moments = include_moments

        self._scaler = StandardScaler()
        self._reference_corr = None   # fitted from training data
        self._feature_cols = None
        self._fitted = False

    def _select_features(self, df: pd.DataFrame, exclude_cols: list) -> list:
        """Select numeric columns, excluding requested columns."""
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        return [c for c in numeric_cols if c not in exclude_cols]

    def _build_windows(self, data: np.ndarray) -> np.ndarray:
        """
        Build overlapping sliding windows from a 2D data array.

        Parameters
        ----------
        data : np.ndarray, shape (T, n_features)

        Returns
        -------
        windows : np.ndarray, shape (n_windows, window_size, n_features)
        """
        T, n_feat = data.shape
        n_windows = max(0, (T - self.window_size) // self.step_size + 1)
        windows = np.empty((n_windows, self.window_size, n_feat), dtype=data.dtype)
        for i in range(n_windows):
            start = i * self.step_size
            windows[i] = data[start:start + self.window_size]
        return windows

    def _extract_window_features(self, windows: np.ndarray) -> np.ndarray:
        """
        Extract features from each window.

        For each window W of shape (window_size, n_features):

        Moment features (if include_moments):
          - mean per feature        → n_features values
          - std per feature         → n_features values
          - min per feature         → n_features values
          - max per feature         → n_features values

        Correlation features (if include_correlation):
          - Frobenius norm of (C_window - C_reference)  → 1 scalar
          - Upper triangle of correlation deviation matrix → n_feat*(n_feat-1)/2 values

        Parameters
        ----------
        windows : np.ndarray, shape (n_windows, window_size, n_features)

        Returns
        -------
        X : np.ndarray, shape (n_windows, n_feature_total)
        """
        n_windows, ws, n_feat = windows.shape
        feature_parts = []

        if self.include_moments:
            w_mean = windows.mean(axis=1)       # (n_windows, n_features)
            w_std  = windows.std(axis=1) + 1e-8
            w_min  = windows.min(axis=1)
            w_max  = windows.max(axis=1)
            feature_parts.extend([w_mean, w_std, w_min, w_max])

        if self.include_correlation and n_feat > 1:
            corr_devs = []
            frob_norms = []

            # Upper triangle indices (excluding diagonal)
            tri_idx = np.triu_indices(n_feat, k=1)

            for i in range(n_windows):
                W = windows[i]   # (window_size, n_features)

                # Compute correlation matrix for this window
                # Use numpy corrcoef on transposed data (features as rows)
                with np.errstate(invalid='ignore'):
                    C = np.corrcoef(W.T)
                    C = np.nan_to_num(C, nan=0.0)

                if self._reference_corr is not None:
                    diff = C - self._reference_corr
                    frob = np.linalg.norm(diff, 'fro')
                    upper_diff = diff[tri_idx]
                else:
                    frob = 0.0
                    upper_diff = np.zeros(len(tri_idx[0]))

                frob_norms.append(frob)
                corr_devs.append(upper_diff)

            feature_parts.append(np.array(frob_norms).reshape(-1, 1))
            feature_parts.append(np.array(corr_devs))   # (n_windows, n_pairs)

        return np.hstack(feature_parts)

    def fit_transform(self, df: pd.DataFrame, exclude_cols: list = None) -> np.ndarray:
        """
        Fit on df and return the feature matrix for training.

        Parameters
        ----------
        df : pd.DataFrame
        exclude_cols : list, optional

        Returns
        -------
        X : np.ndarray, shape (n_windows, n_features_total)
        """
        if exclude_cols is None:
            exclude_cols = []

        self._feature_cols = self._select_features(df, exclude_cols)
        if len(self._feature_cols) == 0:
            raise ValueError("No numeric feature columns found.")

        data = df[self._feature_cols].values.astype(float)

        # Scale the raw time-series
        data_scaled = self._scaler.fit_transform(data)

        # Compute reference correlation from the full training period
        with np.errstate(invalid='ignore'):
            self._reference_corr = np.corrcoef(data_scaled.T)
            self._reference_corr = np.nan_to_num(self._reference_corr, nan=0.0)

        # Build windows
        windows = self._build_windows(data_scaled)

        if len(windows) == 0:
            raise ValueError(
                f"Dataset too short (T={len(df)}) for window_size={self.window_size}."
            )

        X = self._extract_window_features(windows)
        self._fitted = True
        self._n_windows = len(windows)
        return X

    def transform(self, df: pd.DataFrame, exclude_cols: list = None) -> np.ndarray:
        """
        Transform new data using the fitted scaler and reference correlation.

        Parameters
        ----------
        df : pd.DataFrame
        exclude_cols : list, optional

        Returns
        -------
        X : np.ndarray
        """
        if not self._fitted:
            raise ValueError("MultivariateTimeSeriesPreprocessor must be fitted first.")

        if exclude_cols is None:
            exclude_cols = []

        data = df[self._feature_cols].values.astype(float)
        data_scaled = self._scaler.transform(data)
        windows = self._build_windows(data_scaled)
        return self._extract_window_features(windows)

    @property
    def feature_names(self) -> list:
        """Return names of extracted features."""
        if not self._fitted or not self._feature_cols:
            return []

        n_feat = len(self._feature_cols)
        names = []

        if self.include_moments:
            for stat in ["mean", "std", "min", "max"]:
                names.extend([f"{c}_{stat}" for c in self._feature_cols])

        if self.include_correlation and n_feat > 1:
            names.append("corr_frobenius_norm")
            for i in range(n_feat):
                for j in range(i + 1, n_feat):
                    names.append(f"corr_dev_{self._feature_cols[i]}_{self._feature_cols[j]}")

        return names

    def correlation_report(self) -> str:
        """Return a human-readable summary of the reference correlation matrix."""
        if self._reference_corr is None:
            return "Not yet fitted."

        lines = ["\n=== Reference Correlation Matrix ==="]
        n = len(self._feature_cols)
        header = f"{'':25s}" + "".join(f"{c:>12s}" for c in self._feature_cols)
        lines.append(header)
        for i in range(n):
            row = f"{self._feature_cols[i]:25s}" + \
                  "".join(f"{self._reference_corr[i,j]:>12.3f}" for j in range(n))
            lines.append(row)
        return "\n".join(lines)
