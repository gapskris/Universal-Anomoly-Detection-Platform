import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from .base import BaseAnomalyDetector

class IsolationForestDetector(BaseAnomalyDetector):
    """
    Isolation Forest anomaly detector.
    Isolates anomalies by randomly partitioning the feature space.
    Anomalies require fewer splits to isolate, yielding lower average path lengths.
    Ideal for high-dimensional tabular data (banking, e-commerce, healthcare).
    """
    def __init__(self, contamination=0.05, random_state=42, n_estimators=100):
        self.contamination = contamination
        self.random_state = random_state
        self.n_estimators = n_estimators
        self.model = None

    def fit(self, X: np.ndarray):
        self.model = IsolationForest(
            contamination=self.contamination,
            random_state=self.random_state,
            n_estimators=self.n_estimators,
            n_jobs=-1
        )
        self.model.fit(X)
        return self

    def predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.model is None:
            raise ValueError("Model is not fitted yet.")
        preds = self.model.predict(X)
        is_anomaly = (preds == -1)
        scores = -self.model.decision_function(X)
        return is_anomaly, scores


class LocalOutlierFactorDetector(BaseAnomalyDetector):
    """
    Local Outlier Factor (LOF) anomaly detector.
    Computes the local density deviation of each point relative to its k nearest
    neighbours. Points with substantially lower density than their neighbours
    are flagged as anomalies.
    Best for: banking fraud, network intrusion, spatially clustered data.
    """
    def __init__(self, contamination=0.05, n_neighbors=20):
        self.contamination = contamination
        self.n_neighbors = n_neighbors
        self.model = None

    def fit(self, X: np.ndarray):
        self.model = LocalOutlierFactor(
            contamination=self.contamination,
            n_neighbors=self.n_neighbors,
            novelty=True,
            n_jobs=-1
        )
        self.model.fit(X)
        return self

    def predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.model is None:
            raise ValueError("Model is not fitted yet.")
        preds = self.model.predict(X)
        is_anomaly = (preds == -1)
        scores = -self.model.decision_function(X)
        return is_anomaly, scores


class IQRDetector(BaseAnomalyDetector):
    """
    Interquartile Range (IQR) anomaly detector.
    Flags samples where any feature exceeds the bounds [Q1 - k*IQR, Q3 + k*IQR].
    Simple, interpretable, and parameter-free beyond the fence factor.
    Best for: univariate outlier detection, quick baseline checks, supply chain.
    """
    def __init__(self, factor=1.5):
        self.factor = factor
        self.lower_bounds = None
        self.upper_bounds = None
        self.iqrs = None

    def fit(self, X: np.ndarray):
        q1 = np.percentile(X, 25, axis=0)
        q3 = np.percentile(X, 75, axis=0)
        self.iqrs = q3 - q1
        self.lower_bounds = q1 - self.factor * self.iqrs
        self.upper_bounds = q3 + self.factor * self.iqrs
        return self

    def predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.lower_bounds is None:
            raise ValueError("Model is not fitted yet.")
        
        out_lower = X < self.lower_bounds
        out_upper = X > self.upper_bounds
        outliers_per_col = out_lower | out_upper
        is_anomaly = np.any(outliers_per_col, axis=1)
        
        scores = []
        for i in range(X.shape[0]):
            row = X[i]
            col_scores = []
            for j in range(X.shape[1]):
                val = row[j]
                iqr = self.iqrs[j] if self.iqrs[j] > 0 else 1e-5
                if val < self.lower_bounds[j]:
                    score = (self.lower_bounds[j] - val) / iqr
                elif val > self.upper_bounds[j]:
                    score = (val - self.upper_bounds[j]) / iqr
                else:
                    dist_to_upper = (self.upper_bounds[j] - val) / iqr
                    dist_to_lower = (val - self.lower_bounds[j]) / iqr
                    score = -min(dist_to_upper, dist_to_lower)
                col_scores.append(score)
            scores.append(max(col_scores))
            
        return is_anomaly, np.array(scores)
