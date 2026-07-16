import numpy as np
import pandas as pd

class ActiveLearningFeedback:
    """
    Active Learning Feedback Loop for anomaly detection.
    Accepts analyst confirm/reject decisions on flagged anomalies and
    builds a labeled dataset. Uses a simple LightGBM/XGBoost-style
    binary classifier overlay to refine scores with human knowledge.
    """
    def __init__(self):
        self.confirmed_anomalies = []  # list of feature vectors confirmed as anomalies
        self.rejected_anomalies  = []  # list of feature vectors rejected (false positives)
        self.classifier = None

    def record_feedback(self, x: np.ndarray, is_true_anomaly: bool):
        """Record analyst feedback for a single flagged sample."""
        if is_true_anomaly:
            self.confirmed_anomalies.append(x)
        else:
            self.rejected_anomalies.append(x)

    def record_batch_feedback(self, X: np.ndarray, labels: np.ndarray):
        """Record analyst feedback for a batch (labels: 1=anomaly, 0=normal)."""
        for x, lab in zip(X, labels):
            self.record_feedback(x, bool(lab))

    def n_labeled(self) -> int:
        return len(self.confirmed_anomalies) + len(self.rejected_anomalies)

    def train_classifier(self) -> bool:
        """
        Train a binary classifier overlay using confirmed and rejected anomalies.
        Requires at least 5 confirmed and 5 rejected samples.
        Returns True if training succeeded.
        """
        from sklearn.ensemble import GradientBoostingClassifier
        from sklearn.preprocessing import StandardScaler

        n_pos = len(self.confirmed_anomalies)
        n_neg = len(self.rejected_anomalies)

        if n_pos < 3 or n_neg < 3:
            print(f"Need at least 3 confirmed and 3 rejected samples. "
                  f"Have: {n_pos} confirmed, {n_neg} rejected.")
            return False

        X_pos = np.array(self.confirmed_anomalies)
        X_neg = np.array(self.rejected_anomalies)
        X_all = np.vstack([X_pos, X_neg])
        y_all = np.array([1] * n_pos + [0] * n_neg)

        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X_all)

        self.classifier = GradientBoostingClassifier(n_estimators=100, random_state=42)
        self.classifier.fit(X_scaled, y_all)
        print(f"Active Learning classifier trained on {n_pos} anomalies + {n_neg} normal samples.")
        return True

    def refine_scores(self, X: np.ndarray, base_scores: np.ndarray,
                      alpha: float = 0.5) -> np.ndarray:
        """
        Blend the original anomaly scores with classifier probabilities.
        alpha controls how much weight is given to the classifier (0=base only, 1=classifier only).
        """
        if self.classifier is None:
            return base_scores

        X_scaled = self.scaler.transform(X)
        clf_proba = self.classifier.predict_proba(X_scaled)[:, 1]

        # Normalize base scores to [0,1]
        s_min, s_max = base_scores.min(), base_scores.max()
        if s_max > s_min:
            norm_base = (base_scores - s_min) / (s_max - s_min)
        else:
            norm_base = base_scores

        refined = (1 - alpha) * norm_base + alpha * clf_proba
        return refined

    def report(self) -> str:
        lines = [
            "\n=== Active Learning Feedback Status ===",
            f"Confirmed anomalies  : {len(self.confirmed_anomalies)}",
            f"Rejected (FP) labels : {len(self.rejected_anomalies)}",
            f"Total labeled samples: {self.n_labeled()}",
            f"Classifier trained   : {'Yes' if self.classifier else 'No (need ≥3 each)'}"
        ]
        return "\n".join(lines)
