"""
UADP Online Streaming Anomaly Detector
=======================================
Real-time streaming anomaly detector using exponential time-decay weighting.

Key upgrades over the v1 implementation
-----------------------------------------
1. Exponential Time-Decay Window
   - Instead of a hard sliding window that treats all past records equally,
     each observation receives a weight w_t = α^(n - t), where α ∈ (0, 1).
   - This means recent records dominate the mean/variance estimates, while
     old records fade away naturally — exactly how fraud patterns shift.

2. Drift-Aware Adaptive Threshold
   - The alert threshold adapts dynamically from the rolling score distribution
     rather than a fixed percentile of the full history.

3. Warm-Up Period
   - Scores during the first `warm_up` steps are emitted as 0 (no data yet).

Usage
-----
>>> detector = OnlineAnomalyDetector(decay_factor=0.97)
>>> result_df = detector.process_stream(df, exclude_cols=['timestamp'])
"""

import numpy as np
import pandas as pd


class OnlineAnomalyDetector:
    """
    Real-time streaming anomaly detector with exponential time-decay weighting.

    Processes one record at a time, maintaining exponentially-weighted statistics
    (EWM mean and variance). No batch processing needed — ideal for live fraud,
    network, or metric streams.

    Parameters
    ----------
    window_size : int
        Hard sliding window size kept for fallback and threshold adaptation.
    n_trees : int
        Reserved for future Half-Space Tree integration.
    depth : int
        Reserved for future Half-Space Tree integration.
    decay_factor : float
        Exponential decay factor α ∈ (0, 1). Higher = slower to forget old data.
        Recommended: 0.95–0.99 for financial streams, 0.90–0.95 for IoT.
    warm_up : int
        Number of records to collect before scoring (no alerts during warm-up).
    seed : int
        Random seed for reproducibility.
    """

    def __init__(self, window_size: int = 250, n_trees: int = 25,
                 depth: int = 15, decay_factor: float = 0.97,
                 warm_up: int = 20, seed: int = 42):
        self.window_size = window_size
        self.n_trees = n_trees
        self.depth = depth
        self.decay_factor = decay_factor
        self.warm_up = warm_up
        self.rng = np.random.default_rng(seed)

        # Exponentially-weighted running statistics
        self._ewm_mean = None    # EWM mean vector
        self._ewm_var = None     # EWM variance vector
        self._ewm_count = 0.0   # Effective sample count (sum of weights)

        # Hard window for threshold adaptation
        self._window = []
        self._scores = []
        self._step = 0

    def _update_ewm(self, x: np.ndarray):
        """
        Update exponentially-weighted mean and variance with a new observation x.

        Uses Welford-style online algorithm adapted for exponential weights:
            weight = 1  (current observation has weight 1 in the update)
            α = decay_factor

            ewm_count ← α * ewm_count + 1
            delta     ← x - ewm_mean
            ewm_mean  ← ewm_mean + delta / ewm_count
            ewm_var   ← α * (ewm_var + (1 - 1/ewm_count) * delta²)
        """
        alpha = self.decay_factor

        if self._ewm_mean is None:
            self._ewm_mean = x.copy().astype(float)
            self._ewm_var = np.zeros_like(x, dtype=float)
            self._ewm_count = 1.0
        else:
            self._ewm_count = alpha * self._ewm_count + 1.0
            delta = x - self._ewm_mean
            self._ewm_mean += delta / self._ewm_count
            self._ewm_var = alpha * (
                self._ewm_var + (1.0 - 1.0 / self._ewm_count) * delta ** 2
            )

    def _ewm_score(self, x: np.ndarray) -> float:
        """
        Compute decay-weighted z-score anomaly score for a new observation.

        Score = max over features of |z_i|, where:
            z_i = (x_i - ewm_mean_i) / (sqrt(ewm_var_i) + ε)
        """
        if self._ewm_mean is None or self._step < self.warm_up:
            return 0.0

        sigma = np.sqrt(self._ewm_var + 1e-8)
        z_scores = np.abs((x - self._ewm_mean) / sigma)
        return float(z_scores.max())

    def score_one(self, x: np.ndarray) -> float:
        """
        Score one record. Returns anomaly score (higher = more anomalous).
        The EWM statistics are updated AFTER scoring (causal, no look-ahead).
        """
        score = self._ewm_score(x)
        self._scores.append(score)
        return score

    def learn_one(self, x: np.ndarray):
        """
        Update the model with one new record (EWM update + hard window).
        Call this AFTER score_one() to maintain causal ordering.
        """
        self._update_ewm(x)
        self._window.append(x)
        if len(self._window) > self.window_size:
            self._window.pop(0)
        self._step += 1

    def process_stream(self, df: pd.DataFrame, exclude_cols: list = None,
                       threshold_percentile: float = 95.0) -> pd.DataFrame:
        """
        Process a DataFrame as a simulated stream, row by row.

        Applies exponential time-decay weighting to build a continuously
        adapting baseline. The alert threshold is determined from the
        rolling score distribution at the given percentile.

        Parameters
        ----------
        df : pd.DataFrame
        exclude_cols : list
            Columns to exclude from feature calculation.
        threshold_percentile : float
            Percentile of the score distribution used as the alert threshold.

        Returns
        -------
        pd.DataFrame with appended columns:
            - stream_anomaly_score : float
            - stream_is_anomaly    : bool
            - stream_z_threshold   : float (the adaptive threshold at each step)
        """
        if exclude_cols is None:
            exclude_cols = []

        feature_cols = [c for c in df.columns if c not in exclude_cols]
        numeric_cols = df[feature_cols].select_dtypes(include=[np.number]).columns.tolist()

        scores = []
        thresholds = []

        for _, row in df.iterrows():
            x = row[numeric_cols].values.astype(float)

            # 1. Score (causal: using stats from BEFORE this record)
            score = self.score_one(x)

            # 2. Adaptive threshold from rolling score history
            if len(self._scores) > self.warm_up:
                recent = np.array(self._scores[-self.window_size:])
                threshold = np.percentile(recent, threshold_percentile)
            else:
                threshold = 3.0   # z-score > 3 during warm-up

            # 3. Learn (update stats with this record)
            self.learn_one(x)

            scores.append(score)
            thresholds.append(threshold)

        scores = np.array(scores)
        thresholds = np.array(thresholds)

        result = df.copy()
        result['stream_anomaly_score'] = scores
        result['stream_is_anomaly']    = scores > thresholds
        result['stream_z_threshold']   = thresholds
        return result

    def reset(self):
        """Reset all state — use when starting a new data stream."""
        self._ewm_mean = None
        self._ewm_var = None
        self._ewm_count = 0.0
        self._window = []
        self._scores = []
        self._step = 0

    def get_state(self) -> dict:
        """Return the current EWM state for persistence/checkpointing."""
        return {
            "ewm_mean":  self._ewm_mean.tolist() if self._ewm_mean is not None else None,
            "ewm_var":   self._ewm_var.tolist() if self._ewm_var is not None else None,
            "ewm_count": self._ewm_count,
            "step":      self._step,
            "decay_factor": self.decay_factor
        }
