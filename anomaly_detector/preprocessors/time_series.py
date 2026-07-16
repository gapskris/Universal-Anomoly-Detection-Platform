import pandas as pd
import numpy as np
from statsmodels.tsa.seasonal import seasonal_decompose

class TimeSeriesPreprocessor:
    """
    Decomposes a time-series column into trend, seasonal, and residual components.
    Anomaly detection is run on the residual component.
    """
    def __init__(self, target_col: str, datetime_col: str = None, period: int = 24, model: str = 'additive'):
        self.target_col = target_col
        self.datetime_col = datetime_col
        self.period = period
        self.model = model
        self.decomposition = None
        self.residuals = None

    def fit_transform(self, df: pd.DataFrame, exclude_cols=None) -> np.ndarray:
        df_copy = df.copy()
        
        # Sort and handle datetime col
        if self.datetime_col:
            df_copy[self.datetime_col] = pd.to_datetime(df_copy[self.datetime_col])
            df_copy = df_copy.sort_values(by=self.datetime_col)
            df_copy.set_index(self.datetime_col, inplace=True)
            
        series = df_copy[self.target_col].interpolate(method='linear')
        
        # Perform decomposition
        self.decomposition = seasonal_decompose(
            series, 
            model=self.model, 
            period=self.period,
            extrapolate_trend='freq'
        )
        
        # Extract residuals. Any NaN values (though extrapolate_trend helps) will be imputed.
        self.residuals = self.decomposition.resid.fillna(0).values
        
        # Reshape to 2D array for the models (shape: N x 1)
        return self.residuals.reshape(-1, 1)
