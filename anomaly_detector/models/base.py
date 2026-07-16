import numpy as np
from abc import ABC, abstractmethod

class BaseAnomalyDetector(ABC):
    """
    Abstract base class for all UADP anomaly detection models.
    """
    @abstractmethod
    def fit(self, X: np.ndarray):
        pass

    @abstractmethod
    def predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Returns:
            is_anomaly: boolean array where True indicates an anomaly.
            scores: float array where higher values indicate higher anomalousness.
        """
        pass
