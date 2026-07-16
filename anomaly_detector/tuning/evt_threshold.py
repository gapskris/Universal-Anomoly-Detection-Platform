"""
UADP Extreme Value Theory (EVT) Threshold Module
=================================================
Implements Peak-Over-Threshold (POT) from Extreme Value Theory to
auto-calibrate anomaly detection boundaries without requiring a fixed
contamination rate assumption.

Background
----------
Standard detectors use a fixed percentile threshold (e.g., top 5% = anomaly).
This breaks when:
  - The true anomaly rate is unknown (always the case in production)
  - Data is non-stationary (fraud rates spike during campaigns)
  - You need a statistically-justified false-alarm rate guarantee

EVT Solution: Peaks-Over-Threshold (POT)
-----------------------------------------
1. Fit the bulk (normal) distribution
2. Identify scores exceeding an initial "pot_quantile" as the tail
3. Fit a Generalized Pareto Distribution (GPD) to the tail using MLE
4. Compute the threshold corresponding to a desired p-value (false alarm rate)

The GPD CDF is:
    P(X > x | X > t) = (1 + ξ·(x-t)/σ)^(-1/ξ)

Where:
  - t = initial tail threshold (pot_quantile)
  - ξ = shape parameter (tail heaviness)
  - σ = scale parameter

Reference: Siffer et al. (2017) "Anomaly Detection in Streams with Extreme
           Value Theory" (KDD 2017)
"""

import numpy as np
from scipy import stats
from scipy.optimize import minimize
import warnings


class EVTThreshold:
    """
    Peak-Over-Threshold (POT) dynamic anomaly threshold calibration.

    Fits a Generalized Pareto Distribution to the tail of anomaly scores
    observed during training, then computes a statistically-justified
    threshold at a given false-alarm probability level.

    Parameters
    ----------
    pot_quantile : float
        Initial percentile to identify the tail (default 0.90 = top 10%
        of scores are used to fit GPD).
    false_alarm_rate : float
        Desired probability of false alarm (p-value). Lower = more strict.
        Default 0.01 means 1% false alarm rate.
    min_tail_samples : int
        Minimum number of tail samples required to fit GPD reliably.
        Falls back to percentile method if not enough tail data.
    """

    def __init__(self, pot_quantile: float = 0.90,
                 false_alarm_rate: float = 0.01,
                 min_tail_samples: int = 30):
        self.pot_quantile = pot_quantile
        self.false_alarm_rate = false_alarm_rate
        self.min_tail_samples = min_tail_samples

        # Fitted parameters
        self.tail_threshold = None    # t: the POT initial cutoff
        self.gpd_shape = None         # ξ (xi): tail heaviness
        self.gpd_scale = None         # σ (sigma): scale of exceedances
        self.dynamic_threshold = None # final computed alert threshold
        self.n_total = None
        self.n_tail = None
        self._fallback_used = False

    def fit(self, scores: np.ndarray) -> "EVTThreshold":
        """
        Fit the GPD to the tail of training anomaly scores.

        Parameters
        ----------
        scores : np.ndarray, shape (n_samples,)
            Anomaly scores from the detector on training/reference data.

        Returns
        -------
        self
        """
        scores = np.asarray(scores, dtype=float)
        self.n_total = len(scores)

        # Step 1: identify initial tail threshold
        self.tail_threshold = np.quantile(scores, self.pot_quantile)

        # Step 2: extract exceedances (values above tail_threshold)
        exceedances = scores[scores > self.tail_threshold] - self.tail_threshold
        self.n_tail = len(exceedances)

        if self.n_tail < self.min_tail_samples:
            # Not enough tail data: fall back to simple percentile
            warnings.warn(
                f"EVTThreshold: Only {self.n_tail} tail samples found "
                f"(need {self.min_tail_samples}). Falling back to "
                f"{(1 - self.false_alarm_rate)*100:.1f}th percentile threshold.",
                RuntimeWarning
            )
            self._fallback_used = True
            self.dynamic_threshold = np.quantile(scores, 1.0 - self.false_alarm_rate)
            return self

        # Step 3: MLE fit of Generalized Pareto Distribution
        try:
            # scipy's genpareto: shape c, loc=0, scale
            c, loc, scale = stats.genpareto.fit(exceedances, floc=0)
            self.gpd_shape = c
            self.gpd_scale = scale
            self._fallback_used = False

            # Step 4: Compute dynamic threshold at desired false-alarm rate
            # P(score > T) = (n_tail/n_total) * P(X > T - t | X > t)
            # = (n_tail/n_total) * (1 + ξ*(T-t)/σ)^(-1/ξ)   for ξ ≠ 0
            # Solving for T:
            # (1 + ξ*(T-t)/σ) = (FAR * n_total / n_tail)^(-ξ)
            ratio = self.false_alarm_rate * self.n_total / self.n_tail

            if abs(self.gpd_shape) < 1e-8:
                # ξ ≈ 0: exponential tail
                exceedance_threshold = -self.gpd_scale * np.log(ratio)
            else:
                exceedance_threshold = (self.gpd_scale / self.gpd_shape) * \
                                       (ratio ** (-self.gpd_shape) - 1)

            exceedance_threshold = max(exceedance_threshold, 0)
            self.dynamic_threshold = self.tail_threshold + exceedance_threshold

        except Exception as e:
            warnings.warn(
                f"EVTThreshold: GPD fitting failed ({e}). Falling back to percentile.",
                RuntimeWarning
            )
            self._fallback_used = True
            self.dynamic_threshold = np.quantile(scores, 1.0 - self.false_alarm_rate)

        return self

    def predict(self, scores: np.ndarray) -> np.ndarray:
        """
        Apply the dynamic EVT threshold to flag anomalies.

        Parameters
        ----------
        scores : np.ndarray, shape (n_samples,)

        Returns
        -------
        is_anomaly : np.ndarray[bool], shape (n_samples,)
        """
        if self.dynamic_threshold is None:
            raise ValueError("EVTThreshold must be fitted before calling predict().")
        return np.asarray(scores) > self.dynamic_threshold

    def survival_probability(self, score: float) -> float:
        """
        Compute P(anomaly score > score) — the statistical significance
        of a single observation being an anomaly.

        Parameters
        ----------
        score : float

        Returns
        -------
        float: probability in [0, 1]. Values < false_alarm_rate are flagged.
        """
        if self._fallback_used or self.gpd_shape is None:
            # Approximate with empirical quantile
            return 1.0 - self.pot_quantile

        exceedance = score - self.tail_threshold
        if exceedance <= 0:
            return 1.0   # in the bulk — definitely not extreme

        ratio = self.n_tail / self.n_total
        if abs(self.gpd_shape) < 1e-8:
            p_exceed_given_tail = np.exp(-exceedance / self.gpd_scale)
        else:
            inner = 1 + self.gpd_shape * exceedance / self.gpd_scale
            inner = max(inner, 0)
            p_exceed_given_tail = inner ** (-1.0 / self.gpd_shape)

        return ratio * p_exceed_given_tail

    def report(self) -> str:
        """Return a human-readable calibration summary."""
        if self.dynamic_threshold is None:
            return "EVTThreshold has not been fitted yet."

        lines = ["\n=== EVT Peak-Over-Threshold Calibration Report ==="]
        lines.append(f"  Training samples      : {self.n_total:,}")
        lines.append(f"  POT quantile          : {self.pot_quantile:.0%}")
        lines.append(f"  Tail samples (n > t)  : {self.n_tail}")
        lines.append(f"  Tail threshold (t)    : {self.tail_threshold:.6f}")

        if not self._fallback_used:
            lines.append(f"  GPD shape (ξ)         : {self.gpd_shape:.6f}")
            lines.append(f"  GPD scale (σ)         : {self.gpd_scale:.6f}")
            tail_type = ("Heavy" if self.gpd_shape > 0.1 else
                         "Light" if self.gpd_shape < -0.1 else "Exponential")
            lines.append(f"  Tail type             : {tail_type}")
        else:
            lines.append("  Method                : Fallback percentile (insufficient tail data)")

        lines.append(f"  Target false-alarm    : {self.false_alarm_rate:.2%}")
        lines.append(f"  ★ Dynamic Threshold   : {self.dynamic_threshold:.6f}")
        return "\n".join(lines)
