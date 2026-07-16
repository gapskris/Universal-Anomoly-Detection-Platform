import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler

class SequentialPreprocessor:
    """
    Preprocesses multivariate sensor data into scaled rolling window arrays 
    suitable for Autoencoder reconstruction models.
    """
    def __init__(self, window_size: int = 10, scale_data: bool = True):
        self.window_size = window_size
        self.scale_data = scale_data
        self.scaler = RobustScaler()
        self.is_fitted = False

    def fit(self, df: pd.DataFrame, exclude_cols=None):
        if exclude_cols is None:
            exclude_cols = []
        
        feature_cols = [col for col in df.columns if col not in exclude_cols]
        numeric_df = df[feature_cols].select_dtypes(include=[np.number])
        
        if self.scale_data:
            self.scaler.fit(numeric_df)
        self.is_fitted = True
        return self

    def transform(self, df: pd.DataFrame, exclude_cols=None) -> np.ndarray:
        if not self.is_fitted:
            raise ValueError("Preprocessor must be fitted first.")
            
        if exclude_cols is None:
            exclude_cols = []
            
        feature_cols = [col for col in df.columns if col not in exclude_cols]
        numeric_df = df[feature_cols].select_dtypes(include=[np.number])
        
        # Scale
        if self.scale_data:
            scaled_data = self.scaler.transform(numeric_df)
        else:
            scaled_data = numeric_df.values
            
        # Create rolling windows
        n_samples, n_features = scaled_data.shape
        if n_samples < self.window_size:
            raise ValueError(f"Dataset has {n_samples} samples, which is fewer than window_size {self.window_size}")
            
        windows = []
        for i in range(n_samples - self.window_size + 1):
            window = scaled_data[i : i + self.window_size]
            windows.append(window)
            
        return np.array(windows)  # shape: (n_windows, window_size, n_features)

    def fit_transform(self, df: pd.DataFrame, exclude_cols=None) -> np.ndarray:
        self.fit(df, exclude_cols)
        return self.transform(df, exclude_cols)
