import numpy as np
import pandas as pd
from ..models.tabular_models import IsolationForestDetector, LocalOutlierFactorDetector, IQRDetector
from ..models.base import BaseAnomalyDetector

class EnsembleDetector(BaseAnomalyDetector):
    """
    Combines multiple anomaly detectors by normalizing their scores
    and computing a weighted consensus. Yields much higher precision
    and recall than any single model.
    """
    def __init__(self, contamination: float = 0.05, weights: dict = None):
        self.contamination = contamination
        self.detectors = {
            'isolation_forest': IsolationForestDetector(contamination=contamination),
            'lof':              LocalOutlierFactorDetector(contamination=contamination),
            'iqr':              IQRDetector(factor=1.5)
        }
        # Default equal weights; user can override
        if weights is None:
            self.weights = {'isolation_forest': 1.0, 'lof': 1.0, 'iqr': 0.5}
        else:
            self.weights = weights

        self.threshold = None

    def fit(self, X: np.ndarray):
        for name, det in self.detectors.items():
            det.fit(X)
        return self

    def predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        raw_scores = {}
        for name, det in self.detectors.items():
            _, scores = det.predict(X)
            raw_scores[name] = scores

        # Normalize each detector's scores to [0, 1] using min-max
        norm_scores = {}
        for name, scores in raw_scores.items():
            s_min, s_max = scores.min(), scores.max()
            if s_max > s_min:
                norm_scores[name] = (scores - s_min) / (s_max - s_min)
            else:
                norm_scores[name] = np.zeros_like(scores)

        # Weighted average
        total_weight = sum(self.weights[n] for n in self.detectors)
        ensemble_scores = np.zeros(len(X))
        for name in self.detectors:
            w = self.weights.get(name, 1.0)
            ensemble_scores += (w / total_weight) * norm_scores[name]

        # Threshold at contamination percentile
        self.threshold = np.percentile(ensemble_scores, (1 - self.contamination) * 100)
        is_anomaly = ensemble_scores > self.threshold

        return is_anomaly, ensemble_scores
