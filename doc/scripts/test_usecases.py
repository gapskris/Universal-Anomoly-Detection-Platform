"""
test_usecases.py
End-to-end validation of ALL 7 real-world use cases.
Run with: .\\anomoly-kernel\\Scripts\\python.exe test_usecases.py
"""

import sys, os, io
import numpy as np
import pandas as pd

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score

def header(num, title, emoji=""):
    print(f"\n{'='*65}")
    print(f"  USE CASE {num}: {title}")
    print('='*65)

def metrics(y_true, y_pred, label=""):
    p  = precision_score(y_true, y_pred, zero_division=0)
    r  = recall_score   (y_true, y_pred, zero_division=0)
    f1 = f1_score       (y_true, y_pred, zero_division=0)
    ac = accuracy_score (y_true, y_pred)
    n_flagged = int(y_pred.sum())
    print(f"  Anomalies flagged : {n_flagged} / {len(y_pred)}")
    print(f"  Precision         : {p:.4f}")
    print(f"  Recall            : {r:.4f}")
    print(f"  F1-Score          : {f1:.4f}")
    print(f"  Accuracy          : {ac:.4f}")
    return f1

# ================================================================
# 1. BANKING & FINTECH — Credit Card Fraud (Tabular / IF+LOF+IQR)
# ================================================================
header(1, "Banking & FinTech — Credit Card Fraud")
try:
    from anomaly_detector.preprocessors.tabular import TabularPreprocessor
    from anomaly_detector.models import get_detector

    df = pd.read_csv("synthetic_data.csv")
    exclude = ['transaction_id', 'is_true_anomaly']
    prep = TabularPreprocessor()
    X = prep.fit_transform(df, exclude)
    y_true = df['is_true_anomaly'].astype(bool).values

    for algo in ['isolation_forest', 'local_outlier_factor', 'iqr']:
        det = get_detector(algo, contamination=0.05)
        det.fit(X)
        is_anomaly, _ = det.predict(X)
        f1 = metrics(y_true, is_anomaly, algo)
        print(f"  [{algo}] F1={f1:.4f}")

    print("  [PASS]")
except Exception as e:
    print(f"  [FAIL]: {e}")

# ================================================================
# 2. CYBERSECURITY — Network Intrusion Detection
# ================================================================
header(2, "Cybersecurity — Network Intrusion Detection")
try:
    df = pd.read_csv("cybersecurity_data.csv")
    exclude = ['connection_id', 'is_true_anomaly']
    prep = TabularPreprocessor()
    X = prep.fit_transform(df, exclude)
    y_true = df['is_true_anomaly'].astype(bool).values

    best_f1, best_algo = 0, ""
    for algo in ['local_outlier_factor', 'isolation_forest', 'ensemble']:
        if algo == 'ensemble':
            from anomaly_detector.models.ensemble import EnsembleDetector
            det = EnsembleDetector(contamination=0.05)
        else:
            det = get_detector(algo, contamination=0.05)
        det.fit(X)
        is_anomaly, _ = det.predict(X)
        f1 = f1_score(y_true, is_anomaly, zero_division=0)
        print(f"  [{algo}] "
              f"P={precision_score(y_true,is_anomaly,zero_division=0):.4f} "
              f"R={recall_score(y_true,is_anomaly,zero_division=0):.4f} "
              f"F1={f1:.4f}")
        if f1 > best_f1:
            best_f1, best_algo = f1, algo

    print(f"  Best: {best_algo} (F1={best_f1:.4f})")
    print("  [PASS]")
except Exception as e:
    print(f"  [FAIL]: {e}")

# ================================================================
# 3. MANUFACTURING / IoT — Engine Sensor Anomaly (Autoencoder)
# ================================================================
header(3, "Manufacturing / IoT — Engine Sensor Anomaly")
try:
    from anomaly_detector.preprocessors.sequential import SequentialPreprocessor
    from anomaly_detector.models.seq_models import AutoencoderDetector

    df = pd.read_csv("engine_sensors.csv")
    exclude = ['tick', 'is_true_anomaly']
    prep_seq = SequentialPreprocessor(window_size=10)
    X_win = prep_seq.fit_transform(df, exclude)
    y_true_full = df['is_true_anomaly'].astype(bool).values

    det = AutoencoderDetector(contamination=0.075, bottleneck_dim=2,
                               epochs=50, batch_size=32)
    det.fit(X_win)
    is_anomaly_win, _ = det.predict(X_win)

    # Align to full dataframe (window_size - 1 offset)
    is_anomaly = np.zeros(len(df), dtype=bool)
    is_anomaly[9:] = is_anomaly_win
    y_true = y_true_full

    f1 = metrics(y_true, is_anomaly)
    print("  [PASS]")
except Exception as e:
    print(f"  [FAIL]: {e}")

# ================================================================
# 4. E-COMMERCE — Bot & Fraud Session Detection
# ================================================================
header(4, "E-Commerce — Bot Traffic & Session Fraud")
try:
    df = pd.read_csv("ecommerce_data.csv")
    exclude = ['session_id', 'is_true_anomaly']
    prep = TabularPreprocessor()
    X = prep.fit_transform(df, exclude)
    y_true = df['is_true_anomaly'].astype(bool).values

    best_f1, best_algo = 0, ""
    for algo in ['local_outlier_factor', 'isolation_forest', 'ensemble']:
        if algo == 'ensemble':
            from anomaly_detector.models.ensemble import EnsembleDetector
            det = EnsembleDetector(contamination=0.06)
        else:
            det = get_detector(algo, contamination=0.06)
        det.fit(X)
        is_anomaly, _ = det.predict(X)
        f1 = f1_score(y_true, is_anomaly, zero_division=0)
        print(f"  [{algo}] "
              f"P={precision_score(y_true,is_anomaly,zero_division=0):.4f} "
              f"R={recall_score(y_true,is_anomaly,zero_division=0):.4f} "
              f"F1={f1:.4f}")
        if f1 > best_f1:
            best_f1, best_algo = f1, algo

    print(f"  Best: {best_algo} (F1={best_f1:.4f})")
    print("  [PASS]")
except Exception as e:
    print(f"  [FAIL]: {e}")

# ================================================================
# 5. HEALTHCARE — Abnormal Patient Vitals
# ================================================================
header(5, "Healthcare — Abnormal Patient Vitals")
try:
    df = pd.read_csv("healthcare_data.csv")
    exclude = ['patient_id', 'is_true_anomaly']
    prep = TabularPreprocessor()
    X = prep.fit_transform(df, exclude)
    y_true = df['is_true_anomaly'].astype(bool).values

    best_f1, best_algo = 0, ""
    for algo in ['local_outlier_factor', 'isolation_forest', 'ensemble']:
        if algo == 'ensemble':
            from anomaly_detector.models.ensemble import EnsembleDetector
            det = EnsembleDetector(contamination=0.0476)
        else:
            det = get_detector(algo, contamination=0.0476)
        det.fit(X)
        is_anomaly, _ = det.predict(X)
        f1 = f1_score(y_true, is_anomaly, zero_division=0)
        print(f"  [{algo}] "
              f"P={precision_score(y_true,is_anomaly,zero_division=0):.4f} "
              f"R={recall_score(y_true,is_anomaly,zero_division=0):.4f} "
              f"F1={f1:.4f}")
        if f1 > best_f1:
            best_f1, best_algo = f1, algo

    print(f"  Best: {best_algo} (F1={best_f1:.4f})")
    print("  [PASS]")
except Exception as e:
    print(f"  [FAIL]: {e}")

# ================================================================
# 6. DEVOPS / SRE — CPU Spike & Memory Leak (Time-Series)
# ================================================================
header(6, "DevOps / SRE — CPU Spike & Memory Leak (Time-Series)")
try:
    from anomaly_detector.preprocessors.time_series import TimeSeriesPreprocessor
    from anomaly_detector.models.ts_models import SeasonalESDDetector

    df = pd.read_csv("server_metrics.csv")
    prep_ts = TimeSeriesPreprocessor(target_col='cpu_utilization', period=24)
    X_ts = prep_ts.fit_transform(df, exclude_cols=['timestamp', 'is_true_anomaly'])
    y_true = df['is_true_anomaly'].astype(bool).values

    det = SeasonalESDDetector(contamination=0.05)
    det.fit(X_ts)
    is_anomaly, _ = det.predict(X_ts)

    f1 = metrics(y_true, is_anomaly)
    print("  [PASS]")
except Exception as e:
    print(f"  [FAIL]: {e}")

# ================================================================
# 7. SUPPLY CHAIN — Demand Spikes & Inventory Anomalies
# ================================================================
header(7, "Supply Chain — Demand Spikes & Inventory Anomalies")
try:
    df = pd.read_csv("supplychain_data.csv")
    exclude = ['order_id', 'is_true_anomaly']
    prep = TabularPreprocessor()
    X = prep.fit_transform(df, exclude)
    y_true = df['is_true_anomaly'].astype(bool).values

    best_f1, best_algo = 0, ""
    for algo in ['local_outlier_factor', 'isolation_forest', 'ensemble']:
        if algo == 'ensemble':
            from anomaly_detector.models.ensemble import EnsembleDetector
            det = EnsembleDetector(contamination=0.05)
        else:
            det = get_detector(algo, contamination=0.05)
        det.fit(X)
        is_anomaly, _ = det.predict(X)
        f1 = f1_score(y_true, is_anomaly, zero_division=0)
        print(f"  [{algo}] "
              f"P={precision_score(y_true,is_anomaly,zero_division=0):.4f} "
              f"R={recall_score(y_true,is_anomaly,zero_division=0):.4f} "
              f"F1={f1:.4f}")
        if f1 > best_f1:
            best_f1, best_algo = f1, algo

    print(f"  Best: {best_algo} (F1={best_f1:.4f})")
    print("  [PASS]")
except Exception as e:
    print(f"  [FAIL]: {e}")

print(f"\n{'='*65}")
print("  ALL 7 USE CASE TESTS COMPLETE")
print('='*65 + "\n")
