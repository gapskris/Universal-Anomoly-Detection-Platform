import pandas as pd
import numpy as np
from sklearn.metrics import precision_recall_fscore_support, accuracy_score
from ..preprocessors.tabular import TabularPreprocessor
from ..models import get_detector
from ..models.ensemble import EnsembleDetector


ALGORITHMS = {
    'isolation_forest':     {'label': 'Isolation Forest'},
    'local_outlier_factor': {'label': 'Local Outlier Factor'},
    'iqr':                  {'label': 'IQR'},
    'ensemble':             {'label': 'Ensemble (IF+LOF+IQR)'},
}


class BenchmarkSuite:
    """
    Runs all supported tabular algorithms on a dataset and reports
    Precision, Recall, F1 and Accuracy side-by-side.
    Recommends the best model automatically.
    """
    def __init__(self, contamination: float = 0.05):
        self.contamination = contamination
        self.results = []

    def run(self, df: pd.DataFrame, exclude_cols: list = None,
            label_col: str = None) -> pd.DataFrame:
        """
        Run all algorithms. If label_col is provided (ground truth),
        compute supervised metrics. Otherwise score with anomaly count only.
        """
        if exclude_cols is None:
            exclude_cols = []

        # Pre-process once
        all_excl = exclude_cols + ([label_col] if label_col else [])
        preprocessor = TabularPreprocessor()
        X = preprocessor.fit_transform(df, all_excl)
        feature_names = preprocessor.feature_names

        y_true = None
        if label_col and label_col in df.columns:
            y_true = df[label_col].astype(bool).values

        self.results = []

        # Run each model
        for algo_key, meta in ALGORITHMS.items():
            try:
                if algo_key == 'ensemble':
                    det = EnsembleDetector(contamination=self.contamination)
                else:
                    det = get_detector(algo_key, contamination=self.contamination)

                det.fit(X)
                is_anomaly, scores = det.predict(X)

                row = {
                    'Algorithm':        meta['label'],
                    'Anomalies Found':  int(is_anomaly.sum()),
                    'Anomaly %':        f"{100 * is_anomaly.mean():.2f}%",
                }

                if y_true is not None:
                    p, r, f1, _ = precision_recall_fscore_support(y_true, is_anomaly,
                                                                   average='binary',
                                                                   zero_division=0)
                    acc = accuracy_score(y_true, is_anomaly)
                    row['Precision'] = round(p, 4)
                    row['Recall']    = round(r, 4)
                    row['F1-Score']  = round(f1, 4)
                    row['Accuracy']  = round(acc, 4)
                else:
                    row['Precision'] = 'N/A'
                    row['Recall']    = 'N/A'
                    row['F1-Score']  = 'N/A'
                    row['Accuracy']  = 'N/A'

                self.results.append(row)

            except Exception as e:
                self.results.append({'Algorithm': meta['label'], 'Error': str(e)})

        result_df = pd.DataFrame(self.results)
        return result_df

    def print_report(self, result_df: pd.DataFrame):
        """Print a formatted benchmark report with the recommended model."""
        print("\n" + "="*75)
        print(" UADP Benchmark Suite — Algorithm Comparison")
        print("="*75)
        print(result_df.to_string(index=False))
        print("="*75)

        # Auto-recommend
        scored = result_df[result_df.get('F1-Score', 'N/A') != 'N/A'].copy()
        if not scored.empty and 'F1-Score' in scored.columns:
            scored['F1-Score'] = pd.to_numeric(scored['F1-Score'], errors='coerce')
            best_row = scored.loc[scored['F1-Score'].idxmax()]
            print(f"\n✅ RECOMMENDED: {best_row['Algorithm']} "
                  f"(F1={best_row['F1-Score']:.4f}, "
                  f"Precision={best_row['Precision']:.4f}, "
                  f"Recall={best_row['Recall']:.4f})")
        print("="*75 + "\n")
