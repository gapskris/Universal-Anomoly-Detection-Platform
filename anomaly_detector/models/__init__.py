from .base import BaseAnomalyDetector
from .tabular_models import IsolationForestDetector, LocalOutlierFactorDetector, IQRDetector
from .ts_models import SeasonalESDDetector
from .seq_models import AutoencoderDetector
from .ensemble import EnsembleDetector

def get_detector(algorithm_name: str, contamination: float = 0.05, **kwargs) -> BaseAnomalyDetector:
    """
    Unified model factory for tabular, time-series, and sequential models.
    """
    name = algorithm_name.lower().replace("-", "_").replace(" ", "_")
    
    # Tabular
    if name in ["isolation_forest", "iforest", "if"]:
        random_state = kwargs.get("random_state", 42)
        n_estimators = kwargs.get("n_estimators", 100)
        return IsolationForestDetector(contamination=contamination, random_state=random_state, n_estimators=n_estimators)
    elif name in ["local_outlier_factor", "lof"]:
        n_neighbors = kwargs.get("n_neighbors", 20)
        return LocalOutlierFactorDetector(contamination=contamination, n_neighbors=n_neighbors)
    elif name in ["iqr", "interquartile_range"]:
        factor = kwargs.get("factor", 1.5)
        return IQRDetector(factor=factor)
    
    # Time Series
    elif name in ["seasonal_esd", "sesd", "esd"]:
        alpha = kwargs.get("alpha", 0.05)
        return SeasonalESDDetector(contamination=contamination, alpha=alpha)
        
    # Sequential (Autoencoder)
    elif name in ["autoencoder", "ae"]:
        bottleneck_dim = kwargs.get("bottleneck_dim", 8)
        epochs = kwargs.get("epochs", 30)
        batch_size = kwargs.get("batch_size", 32)
        lr = kwargs.get("lr", 0.001)
        random_state = kwargs.get("random_state", 42)
        return AutoencoderDetector(
            contamination=contamination,
            bottleneck_dim=bottleneck_dim,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            random_state=random_state
        )
    # Ensemble
    elif name in ["ensemble"]:
        weights = kwargs.get("weights", None)
        return EnsembleDetector(contamination=contamination, weights=weights)
    else:
        raise ValueError(f"Unknown algorithm: {algorithm_name}. Supported algorithms: "
                         f"['isolation_forest', 'local_outlier_factor', 'iqr', 'seasonal_esd', 'autoencoder', 'ensemble']")

__all__ = [
    'BaseAnomalyDetector',
    'IsolationForestDetector',
    'LocalOutlierFactorDetector',
    'IQRDetector',
    'SeasonalESDDetector',
    'AutoencoderDetector',
    'EnsembleDetector',
    'get_detector'
]
