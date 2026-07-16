import pandas as pd
import numpy as np
import os
from .preprocessors import TabularPreprocessor, TimeSeriesPreprocessor, SequentialPreprocessor
from .models import get_detector
from .visualizers import plot_scatter, plot_time_series

class AnomalyDetectionPipeline:
    """
    Unified entry point for the Universal Anomaly Detection Platform (UADP).
    Automatically routes data through the correct preprocessor, model, and visualizer.
    """
    def __init__(self, algorithm_name: str, pipeline_type: str = 'auto', 
                 contamination: float = 0.05, exclude_cols: list = None,
                 datetime_col: str = None, target_col: str = None, 
                 window_size: int = 10, period: int = 24, **algo_kwargs):
        self.algorithm_name = algorithm_name
        self.pipeline_type = pipeline_type.lower()
        self.contamination = contamination
        self.exclude_cols = exclude_cols or []
        self.datetime_col = datetime_col
        self.target_col = target_col
        self.window_size = window_size
        self.period = period
        self.algo_kwargs = algo_kwargs

        self.preprocessor = None
        self.detector = None
        
        # State placeholders
        self.df_data = None
        self.X_processed = None
        self.is_anomaly = None
        self.scores = None

    def _determine_pipeline(self, df: pd.DataFrame) -> str:
        """
        Auto-detects the best pipeline type based on chosen algorithm and dataset columns.
        """
        if self.pipeline_type != 'auto':
            return self.pipeline_type
            
        # If user explicitly chooses Autoencoder, run Sequential
        if self.algorithm_name in ['autoencoder', 'ae']:
            return 'sequential'
            
        # If user chooses Seasonal ESD or there is a datetime col and a single target, run Time Series
        if self.algorithm_name in ['seasonal_esd', 'sesd', 'esd']:
            return 'time_series'
            
        # Fallback to Tabular
        return 'tabular'

    def run(self, input_path: str, output_path: str = None, 
            visualize_path: str = None) -> pd.DataFrame:
        """
        Runs the UADP pipeline on the input CSV file.
        """
        print(f"\n=== Running UADP Pipeline ===")
        print(f"Loading dataset from: {input_path}")
        if not os.path.exists(input_path):
            raise FileNotFoundError(f"Input file not found: {input_path}")
            
        self.df_data = pd.read_csv(input_path)
        print(f"Loaded dataset with shape: {self.df_data.shape}")

        # Determine pipeline type
        pipe = self._determine_pipeline(self.df_data)
        print(f"Selected pipeline: {pipe.upper()}")

        # 1. Pipeline Execution: Time Series
        if pipe == 'time_series':
            if not self.target_col:
                # Guess target column: first numeric column that isn't excluded or datetime
                guess_cols = [c for c in self.df_data.columns if c not in self.exclude_cols and c != self.datetime_col]
                num_cols = self.df_data[guess_cols].select_dtypes(include=[np.number]).columns
                if len(num_cols) == 0:
                    raise ValueError("No numeric columns found for time-series target.")
                self.target_col = num_cols[0]
                print(f"  [Auto-Detect] Time-Series Target Column: {self.target_col}")

            self.preprocessor = TimeSeriesPreprocessor(
                target_col=self.target_col,
                datetime_col=self.datetime_col,
                period=self.period
            )
            self.X_processed = self.preprocessor.fit_transform(self.df_data)
            
            # Instantiate model
            self.detector = get_detector(self.algorithm_name, self.contamination, **self.algo_kwargs)
            self.detector.fit(self.X_processed)
            self.is_anomaly, self.scores = self.detector.predict(self.X_processed)
            
            # Map predictions to original DataFrame
            result_df = self.df_data.copy()
            result_df['is_anomaly'] = self.is_anomaly
            result_df['anomaly_score'] = self.scores
            
        # 2. Pipeline Execution: Sequential
        elif pipe == 'sequential':
            self.preprocessor = SequentialPreprocessor(
                window_size=self.window_size
            )
            self.X_processed = self.preprocessor.fit_transform(self.df_data, self.exclude_cols)
            
            # Instantiate model (e.g., Autoencoder)
            self.detector = get_detector(self.algorithm_name, self.contamination, **self.algo_kwargs)
            self.detector.fit(self.X_processed)
            is_anomaly_windows, window_scores = self.detector.predict(self.X_processed)
            
            # For sequential anomaly maps back to original rows:
            # We map window anomaly states causally to the *last* element index of the window
            n_samples = len(self.df_data)
            self.is_anomaly = np.zeros(n_samples, dtype=bool)
            self.scores = np.zeros(n_samples)
            
            # Fill pre-window elements with nominal values (first window_size-1 elements)
            self.is_anomaly[self.window_size - 1:] = is_anomaly_windows
            self.scores[self.window_size - 1:] = window_scores
            
            result_df = self.df_data.copy()
            result_df['is_anomaly'] = self.is_anomaly
            result_df['anomaly_score'] = self.scores

        # 3. Pipeline Execution: Tabular
        else:
            self.preprocessor = TabularPreprocessor()
            self.X_processed = self.preprocessor.fit_transform(self.df_data, self.exclude_cols)
            
            # Instantiate model
            self.detector = get_detector(self.algorithm_name, self.contamination, **self.algo_kwargs)
            self.detector.fit(self.X_processed)
            self.is_anomaly, self.scores = self.detector.predict(self.X_processed)
            
            result_df = self.df_data.copy()
            result_df['is_anomaly'] = self.is_anomaly
            result_df['anomaly_score'] = self.scores

        # Logging anomaly counts
        anomaly_count = np.sum(self.is_anomaly)
        anomaly_pct = (anomaly_count / len(result_df)) * 100
        print(f"Detected {anomaly_count} anomalies out of {len(result_df)} samples ({anomaly_pct:.2f}%)")

        # Save results
        if output_path:
            result_df.to_csv(output_path, index=False)
            print(f"Results saved to: {output_path}")

        # Visualization Routing
        if visualize_path:
            print(f"Generating visualization plot...")
            title = f"Anomalies via {self.algorithm_name.upper()} ({pipe.upper()} Pipeline)"
            
            if pipe == 'time_series':
                plot_time_series(
                    df=self.df_data,
                    target_col=self.target_col,
                    is_anomaly=self.is_anomaly,
                    datetime_col=self.datetime_col,
                    output_path=visualize_path,
                    title=title
                )
            elif pipe == 'sequential':
                # For sequential, we can plot reconstruction error over time
                # as a time-series line plot!
                temp_df = self.df_data.copy()
                temp_df['Reconstruction Error'] = self.scores
                
                # Check if there is a datetime col
                dt_col = self.datetime_col if self.datetime_col in temp_df.columns else None
                plot_time_series(
                    df=temp_df,
                    target_col='Reconstruction Error',
                    is_anomaly=self.is_anomaly,
                    datetime_col=dt_col,
                    output_path=visualize_path,
                    title=f"Autoencoder Reconstruction Error Over Time"
                )
            else:
                # Tabular
                plot_scatter(
                    df=self.df_data,
                    X_scaled=self.X_processed,
                    is_anomaly=self.is_anomaly,
                    scores=self.scores,
                    output_path=visualize_path,
                    title=title
                )

        return result_df
