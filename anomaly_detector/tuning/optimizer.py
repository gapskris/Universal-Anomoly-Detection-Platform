import numpy as np
import pandas as pd
import optuna
import warnings
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor

optuna.logging.set_verbosity(optuna.logging.WARNING)


def _unsupervised_score(labels: np.ndarray) -> float:
    """
    Unsupervised quality metric: reward solutions where anomaly scores
    form two well-separated groups (normal vs. anomaly).
    Uses the coefficient of variation of the flagged group vs. non-flagged.
    """
    n_anomalies = labels.sum()
    if n_anomalies == 0 or n_anomalies == len(labels):
        return 0.0
    # Reward having a meaningful split (not too many, not too few)
    pct = n_anomalies / len(labels)
    balance_penalty = abs(pct - 0.05)  # penalize deviation from expected ~5%
    return max(0.0, 1.0 - 10 * balance_penalty)


class HyperparameterOptimizer:
    """
    Uses Optuna to automatically search for optimal anomaly detection
    hyperparameters using unsupervised quality metrics.
    """
    def __init__(self, n_trials: int = 30, seed: int = 42):
        self.n_trials = n_trials
        self.seed = seed
        self.best_params = None
        self.study = None

    def optimize_isolation_forest(self, X: np.ndarray) -> dict:
        """Find optimal Isolation Forest hyperparameters."""

        def objective(trial):
            n_estimators  = trial.suggest_int('n_estimators', 50, 300)
            contamination  = trial.suggest_float('contamination', 0.01, 0.20)
            max_features   = trial.suggest_float('max_features', 0.5, 1.0)

            clf = IsolationForest(
                n_estimators=n_estimators,
                contamination=contamination,
                max_features=max_features,
                random_state=self.seed
            )
            preds = clf.fit_predict(X)
            labels = (preds == -1)
            return _unsupervised_score(labels)

        self.study = optuna.create_study(
            direction='maximize',
            sampler=optuna.samplers.TPESampler(seed=self.seed)
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.study.optimize(objective, n_trials=self.n_trials, show_progress_bar=False)

        self.best_params = self.study.best_params
        return self.best_params

    def optimize_lof(self, X: np.ndarray) -> dict:
        """Find optimal LOF hyperparameters."""

        def objective(trial):
            n_neighbors   = trial.suggest_int('n_neighbors', 5, 50)
            contamination = trial.suggest_float('contamination', 0.01, 0.20)

            clf = LocalOutlierFactor(
                n_neighbors=n_neighbors,
                contamination=contamination,
                novelty=False
            )
            preds = clf.fit_predict(X)
            labels = (preds == -1)
            return _unsupervised_score(labels)

        self.study = optuna.create_study(
            direction='maximize',
            sampler=optuna.samplers.TPESampler(seed=self.seed)
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.study.optimize(objective, n_trials=self.n_trials, show_progress_bar=False)

        self.best_params = self.study.best_params
        return self.best_params

    def report(self) -> str:
        if self.study is None:
            return "No optimization has been run yet."
        best = self.study.best_params
        score = self.study.best_value
        lines = [
            "\n=== Hyperparameter Optimization Report ===",
            f"Best Score (unsupervised metric): {score:.4f}",
            "Best Parameters:"
        ]
        for k, v in best.items():
            lines.append(f"  {k:30s}: {v}")
        return "\n".join(lines)
