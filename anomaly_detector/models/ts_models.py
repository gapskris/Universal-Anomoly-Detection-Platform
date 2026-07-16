import numpy as np
from scipy import stats
from .base import BaseAnomalyDetector

class SeasonalESDDetector(BaseAnomalyDetector):
    """
    Generalized Extreme Studentized Deviate (GESD) detector.
    Used for finding outliers in time-series residuals.
    """
    def __init__(self, contamination=0.05, alpha=0.05):
        self.contamination = contamination
        self.alpha = alpha
        self.mean = None
        self.std = None
        self.outlier_indices = None
        self.threshold_score = 3.0  # default critical value fallback

    def fit(self, X: np.ndarray):
        # X is expected to be residuals (shape: N x 1)
        x_flat = X.flatten()
        self.mean = np.mean(x_flat)
        self.std = np.std(x_flat)
        if self.std == 0:
            self.std = 1e-5
            
        N = len(x_flat)
        # Set max number of outliers to search for
        max_outliers = max(1, int(N * self.contamination))
        
        # Run Generalized ESD test
        self.outlier_indices, self.threshold_score = self._generalized_esd(x_flat, max_outliers)
        return self

    def predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x_flat = X.flatten()
        N = len(x_flat)
        
        # Calculate anomaly scores as normalized distance from mean (Z-Score of residuals)
        scores = np.abs(x_flat - self.mean) / self.std
        
        # Create boolean anomaly array using the dynamic threshold score
        is_anomaly = scores > self.threshold_score
            
        return is_anomaly, scores

    def _generalized_esd(self, x, r):
        """
        Generalized ESD test for outliers.
        Returns indices of outliers.
        """
        n = len(x)
        x_temp = x.copy()
        indices = np.arange(n)
        
        # Keep track of removed elements, test statistics, and original indices
        removed_indices = []
        R = []
        L = []
        
        for i in range(1, r + 1):
            if len(x_temp) <= 2:
                break
                
            mean_i = np.mean(x_temp)
            std_i = np.std(x_temp)
            if std_i == 0:
                std_i = 1e-5
                
            # Compute test statistic
            abs_diff = np.abs(x_temp - mean_i)
            max_idx = np.argmax(abs_diff)
            
            # Record R_i
            R_i = abs_diff[max_idx] / std_i
            R.append(R_i)
            
            # Record index mapping back to original array
            orig_idx = indices[max_idx]
            removed_indices.append(orig_idx)
            
            # Compute critical value lambda_i
            df = n - i - 1
            p = 1.0 - self.alpha / (2.0 * (n - i + 1))
            # student-t distribution percentile
            try:
                t_val = stats.t.ppf(p, df)
                lambda_i = (df * t_val) / np.sqrt((df + t_val**2) * (df + 1))
            except Exception:
                # Fallback simple threshold if stats fails
                lambda_i = 3.0
                
            L.append(lambda_i)
            
            # Remove the element
            x_temp = np.delete(x_temp, max_idx)
            indices = np.delete(indices, max_idx)
            
        # Determine number of outliers
        num_outliers = 0
        for k in range(len(R) - 1, -1, -1):
            if R[k] > L[k]:
                num_outliers = k + 1
                break
                
        threshold_val = L[num_outliers - 1] if num_outliers > 0 else (L[0] if len(L) > 0 else 3.0)
        return (removed_indices[:num_outliers] if num_outliers > 0 else []), threshold_val
