"""
test_improvements.py
Validates all 8 UADP improvements end-to-end.
Run with: .\\anomoly-kernel\\Scripts\\python.exe test_improvements.py
"""

import sys, os
import io
import numpy as np
import pandas as pd

# Force UTF-8 output to avoid Windows console encoding errors
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

PASS = "  [PASS]"
FAIL = "  [FAIL]"

def header(title):
    print(f"\n{'='*60}")
    print(f"  TEST: {title}")
    print('='*60)

# ─── Load Data ────────────────────────────────────────────────────────────────
df = pd.read_csv("synthetic_data.csv")
exclude = ['transaction_id', 'is_true_anomaly']

from anomaly_detector.preprocessors.tabular import TabularPreprocessor
prep = TabularPreprocessor()
X = prep.fit_transform(df, exclude)
feature_names = prep.feature_names
y_true = df['is_true_anomaly'].astype(bool).values

# ══════════════════════════════════════════════════
# 1. ENSEMBLE SCORING
# ══════════════════════════════════════════════════
header("1. Ensemble Anomaly Scoring")
try:
    from anomaly_detector.models.ensemble import EnsembleDetector
    ens = EnsembleDetector(contamination=0.05)
    ens.fit(X)
    is_anomaly, scores = ens.predict(X)
    assert len(is_anomaly) == len(X), "Wrong output length"
    n = is_anomaly.sum()
    print(f"  Anomalies detected: {n} / {len(X)}")
    print(f"  Score range: [{scores.min():.4f}, {scores.max():.4f}]")

    from sklearn.metrics import f1_score
    f1 = f1_score(y_true, is_anomaly, zero_division=0)
    print(f"  F1-Score vs ground truth: {f1:.4f}")
    print(PASS)
except Exception as e:
    print(f"{FAIL}: {e}")

# ══════════════════════════════════════════════════
# 2. CONCEPT DRIFT DETECTION
# ══════════════════════════════════════════════════
header("2. Concept Drift Detection")
try:
    from anomaly_detector.drift.detector import DriftDetector
    drift = DriftDetector(alpha=0.05)
    drift.fit(X)

    # Simulate a drifted window (uniform random noise — very different)
    X_drifted = np.random.uniform(-5, 5, X.shape)
    result = drift.detect(X_drifted)
    assert result['drift_detected'] == True, "Should detect drift on random data"

    # Same distribution — should NOT drift
    X_same = X + np.random.normal(0, 0.01, X.shape)
    result2 = drift.detect(X_same)
    print(f"  Drift on random noise:  {result['drift_detected']} (expected True)")
    print(f"  Drift on same distrib:  {result2['drift_detected']} (expected False)")
    print(drift.report(feature_names))
    print(PASS)
except Exception as e:
    print(f"{FAIL}: {e}")

# ══════════════════════════════════════════════════
# 3. SHAP EXPLAINABILITY
# ══════════════════════════════════════════════════
header("3. SHAP Explainability")
try:
    import shap
    from sklearn.ensemble import IsolationForest
    from anomaly_detector.explainability.shap_explainer import SHAPExplainer

    iforest_model = IsolationForest(contamination=0.05, random_state=42, n_estimators=100)
    iforest_model.fit(X)

    explainer = SHAPExplainer(model=iforest_model, feature_names=feature_names)
    explainer.fit(X)
    shap_values = explainer.explain(X[:50])  # explain first 50 samples

    print(f"  SHAP values shape: {shap_values.shape}")
    summary = explainer.summary_report(shap_values)
    print("  Global Feature Importance (SHAP):")
    print(summary.to_string(index=False))

    # Top features for first anomaly
    preds = iforest_model.predict(X)
    anomaly_idx_list = np.where(preds == -1)[0]
    if len(anomaly_idx_list) > 0:
        idx = anomaly_idx_list[0]
        if idx < 50:
            print(f"\n  Top features for anomaly at index {idx}:")
            print(explainer.top_features(shap_values, idx).to_string(index=False))
    print(PASS)
except Exception as e:
    print(f"{FAIL}: {e}")

# ══════════════════════════════════════════════════
# 4. REAL-TIME STREAMING DETECTION
# ══════════════════════════════════════════════════
header("4. Real-Time Streaming Detection")
try:
    from anomaly_detector.streaming.online_detector import OnlineAnomalyDetector
    stream_det = OnlineAnomalyDetector(window_size=100)
    result_stream = stream_det.process_stream(df, exclude_cols=exclude)

    n_flagged = result_stream['stream_is_anomaly'].sum()
    print(f"  Records processed: {len(result_stream)}")
    print(f"  Anomalies flagged (streaming): {n_flagged}")
    assert 'stream_anomaly_score' in result_stream.columns
    assert 'stream_is_anomaly'    in result_stream.columns
    print(PASS)
except Exception as e:
    print(f"{FAIL}: {e}")

# ══════════════════════════════════════════════════
# 5. HYPERPARAMETER OPTIMIZATION
# ══════════════════════════════════════════════════
header("5. Hyperparameter Auto-Tuning (Optuna)")
try:
    from anomaly_detector.tuning.optimizer import HyperparameterOptimizer
    opt = HyperparameterOptimizer(n_trials=15, seed=42)
    best = opt.optimize_isolation_forest(X)
    print(opt.report())
    assert 'n_estimators'  in best
    assert 'contamination' in best
    print(PASS)
except Exception as e:
    print(f"{FAIL}: {e}")

# ══════════════════════════════════════════════════
# 6. WEB DASHBOARD (Syntax check)
# ══════════════════════════════════════════════════
header("6. Web Dashboard (Streamlit — Syntax Check)")
try:
    import ast
    with open("dashboard.py", "r", encoding="utf-8") as f:
        source = f.read()
    ast.parse(source)
    print("  dashboard.py parses without syntax errors.")
    print(f"  To launch: .\\anomoly-kernel\\Scripts\\streamlit.exe run dashboard.py")
    print(PASS)
except Exception as e:
    print(f"{FAIL}: {e}")

# ══════════════════════════════════════════════════
# 7. ACTIVE LEARNING FEEDBACK LOOP
# ══════════════════════════════════════════════════
header("7. Active Learning Feedback Loop")
try:
    from anomaly_detector.active_learning.feedback import ActiveLearningFeedback
    from anomaly_detector.models import get_detector

    det = get_detector('isolation_forest', contamination=0.05)
    det.fit(X)
    is_anomaly, scores = det.predict(X)

    al = ActiveLearningFeedback()
    anomaly_indices = np.where(is_anomaly)[0][:10]
    normal_indices  = np.where(~is_anomaly)[0][:10]

    for idx in anomaly_indices:
        al.record_feedback(X[idx], is_true_anomaly=True)
    for idx in normal_indices:
        al.record_feedback(X[idx], is_true_anomaly=False)

    print(al.report())
    trained = al.train_classifier()
    assert trained, "Classifier should train with 10 samples each"

    refined_scores = al.refine_scores(X, scores, alpha=0.5)
    print(f"  Original score range:  [{scores.min():.4f}, {scores.max():.4f}]")
    print(f"  Refined  score range:  [{refined_scores.min():.4f}, {refined_scores.max():.4f}]")
    print(PASS)
except Exception as e:
    print(f"{FAIL}: {e}")

# ══════════════════════════════════════════════════
# 8. BENCHMARK SUITE
# ══════════════════════════════════════════════════
header("8. Benchmark Suite & Model Zoo")
try:
    from anomaly_detector.benchmark.suite import BenchmarkSuite
    suite = BenchmarkSuite(contamination=0.05)
    result = suite.run(df, exclude_cols=exclude, label_col='is_true_anomaly')
    suite.print_report(result)
    assert 'Algorithm'  in result.columns
    assert 'F1-Score'   in result.columns
    print(PASS)
except Exception as e:
    print(f"{FAIL}: {e}")

# ─── Final Summary ─────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("  ALL IMPROVEMENT TESTS COMPLETE")
print("="*60 + "\n")
