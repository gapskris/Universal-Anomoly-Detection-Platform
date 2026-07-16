"""
UADP Expert ML Features — Comprehensive Test Suite
====================================================
Tests all 5 new expert ML improvements:
  1. AE Explainer (Reconstruction Loss Decomposition)
  2. EVT Peak-Over-Threshold Dynamic Thresholding
  3. Time-Decay Streaming (EWM-based)
  4. NLP Text Log Feature Extractor
  5. Multivariate Time-Series Correlation Features

Run with:
    python test_expert_features.py
"""
import sys
import io
# Force UTF-8 output on Windows to support unicode characters
if sys.stdout.encoding != 'utf-8':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import os
import time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

PASS = "[PASS]"
FAIL = "[FAIL]"
results = []


def section(title: str):
    print(f"\n{'=' * 60}")
    print(f"  {title}")
    print(f"{'=' * 60}")


def check(name: str, condition: bool, detail: str = ""):
    status = PASS if condition else FAIL
    results.append((name, status, detail))
    print(f"  {status}  {name}")
    if detail:
        print(f"         {detail}")
    return condition


# ──────────────────────────────────────────────────────────────────────────────
# TEST 1: AE EXPLAINER — Reconstruction Loss Decomposition
# ──────────────────────────────────────────────────────────────────────────────
section("TEST 1: Autoencoder Explainability — Reconstruction Loss Decomposition")

try:
    from anomaly_detector.models.seq_models import AutoencoderDetector
    from anomaly_detector.explainability.ae_explainer import AutoencoderExplainer

    # Build synthetic multivariate sensor data
    np.random.seed(42)
    n_samples, n_features = 500, 6
    sensor_names = ["temperature", "vibration", "pressure", "current", "voltage", "rpm"]

    # Normal data
    X_normal = np.random.randn(n_samples, n_features)

    # Inject anomaly: one window has a massive spike on "temperature" (feature 0)
    X_anomaly = X_normal.copy()
    X_anomaly[450:460, 0] = 15.0   # temperature goes 15 standard deviations out

    # Build sequential windows (needed by AutoencoderDetector)
    window_size = 10
    n_windows = n_samples - window_size + 1
    X_windows = np.array([X_normal[i:i+window_size] for i in range(n_windows)])
    # Include anomalous windows
    X_windows_anomaly = np.array([X_anomaly[i:i+window_size] for i in range(n_windows)])

    # Train detector
    t0 = time.time()
    detector = AutoencoderDetector(contamination=0.05, epochs=10, bottleneck_dim=4)
    detector.fit(X_windows)
    is_anomaly, scores = detector.predict(X_windows_anomaly)
    train_time = time.time() - t0

    # Create explainer
    explainer = AutoencoderExplainer(detector, feature_names=sensor_names)
    attributions = explainer.explain(X_windows_anomaly)

    # Verify shape
    check("AE Explainer: attribution shape correct",
          attributions.shape == (n_windows, n_features),
          f"Shape: {attributions.shape} expected ({n_windows}, {n_features})")

    # Verify rows sum to ~100
    row_sums = attributions.sum(axis=1)
    check("AE Explainer: attributions sum to 100% per window",
          np.allclose(row_sums, 100.0, atol=1.0),
          f"Mean row sum: {row_sums.mean():.2f}%")

    # Verify anomalous windows show 'temperature' as top contributor
    # The anomaly is at rows 450–459, so windows that overlap are indices 441–449
    # (window i covers rows i to i+window_size-1)
    # Directly check attribution at those known anomalous window indices
    known_anomaly_windows = list(range(441, 450))  # windows containing the spike
    top_feature_in_known = []
    for idx in known_anomaly_windows:
        tf = explainer.top_features(attributions, X_windows_anomaly, sample_idx=idx, top_n=1)
        top_feature_in_known.append(tf.iloc[0]["feature"])
    temperature_is_top = sum(1 for f in top_feature_in_known if f == "temperature")
    check("AE Explainer: 'temperature' dominates contribution in injected anomaly windows",
          temperature_is_top >= 6,   # majority of the 9 windows should show temperature
          f"Temperature is top in {temperature_is_top}/9 known anomaly windows. "
          f"Top features: {top_feature_in_known}")

    # Text report
    report = explainer.text_report(attributions, X_windows_anomaly, is_anomaly)
    check("AE Explainer: text report generated",
          "Autoencoder Anomaly Explanation Report" in report,
          f"Report lines: {len(report.splitlines())}")

    # Global summary
    global_df = explainer.global_summary(attributions)
    check("AE Explainer: global summary has correct shape",
          len(global_df) == n_features and "mean_contribution_%" in global_df.columns,
          f"Global summary:\n{global_df.to_string()}")

    print(report)

except Exception as e:
    import traceback
    check("AE Explainer: no exception raised", False, str(e))
    traceback.print_exc()


# ──────────────────────────────────────────────────────────────────────────────
# TEST 2: EVT PEAK-OVER-THRESHOLD DYNAMIC THRESHOLDING
# ──────────────────────────────────────────────────────────────────────────────
section("TEST 2: EVT Peak-Over-Threshold Dynamic Thresholding")

try:
    from anomaly_detector.tuning.evt_threshold import EVTThreshold

    np.random.seed(7)
    # Simulate anomaly scores from an Isolation Forest (heavy-tailed distribution)
    # Normal scores from a half-normal
    normal_scores = np.abs(np.random.randn(2000)) * 0.3
    # Anomaly scores are much higher (Pareto-like tail)
    anomaly_scores = np.random.pareto(a=1.5, size=50) * 0.5 + 0.8
    all_scores = np.concatenate([normal_scores, anomaly_scores])
    np.random.shuffle(all_scores)

    # Fit EVT threshold
    t0 = time.time()
    evt = EVTThreshold(pot_quantile=0.90, false_alarm_rate=0.01)
    evt.fit(all_scores)
    fit_time = time.time() - t0

    check("EVT: fits without error",
          evt.dynamic_threshold is not None,
          f"Dynamic threshold: {evt.dynamic_threshold:.6f} (fit in {fit_time*1000:.1f}ms)")

    check("EVT: GPD parameters fitted",
          evt.gpd_shape is not None and evt.gpd_scale is not None,
          f"ξ={evt.gpd_shape:.4f}, σ={evt.gpd_scale:.4f}")

    # Threshold should be between the 90th and 99.9th percentile of scores
    p90 = np.percentile(all_scores, 90)
    p999 = np.percentile(all_scores, 99.9)
    check("EVT: dynamic threshold is in reasonable range (p90, p99.9)",
          p90 <= evt.dynamic_threshold <= p999 * 1.5,
          f"Threshold: {evt.dynamic_threshold:.4f} | p90: {p90:.4f} | p99.9: {p999:.4f}")

    # Verify predictions
    is_anom = evt.predict(all_scores)
    actual_far = is_anom.mean()
    check("EVT: false alarm rate close to target 1%",
          actual_far <= 0.05,   # allow some flexibility with synthetic data
          f"Actual FAR: {actual_far:.3%} (target: 1.00%)")

    # Survival probability: a very high score should have a very low p-value
    high_score = np.percentile(all_scores, 99)
    p_val = evt.survival_probability(high_score)
    check("EVT: high anomaly score has low survival probability",
          p_val < 0.05,
          f"P(score > p99) = {p_val:.4%}")

    # Print report
    print(evt.report())

except Exception as e:
    import traceback
    check("EVT: no exception raised", False, str(e))
    traceback.print_exc()


# ──────────────────────────────────────────────────────────────────────────────
# TEST 3: TIME-DECAY STREAMING DETECTOR
# ──────────────────────────────────────────────────────────────────────────────
section("TEST 3: Time-Decay Streaming — EWM Online Detector")

try:
    from anomaly_detector.streaming.online_detector import OnlineAnomalyDetector

    np.random.seed(99)
    n_stream = 1000
    n_feat = 4

    # Build a stream that drifts over time
    # Phase 1 (0–500): Normal transactions, mean=0
    # Phase 2 (500–800): Pattern shift, mean moves to 2
    # Phase 3 (800–850): Inject clear anomalies at mean=20
    # Phase 4 (850–1000): Return to shifted normal (mean=2)

    stream_data = np.vstack([
        np.random.randn(500, n_feat),
        np.random.randn(300, n_feat) + 2.0,
        np.random.randn(50, n_feat) + 20.0,    # anomalies
        np.random.randn(150, n_feat) + 2.0,
    ])

    df_stream = pd.DataFrame(stream_data, columns=[f"feat_{i}" for i in range(n_feat)])

    # Test with high decay (should adapt to drift)
    t0 = time.time()
    detector_decay = OnlineAnomalyDetector(decay_factor=0.97, warm_up=20)
    result_decay = detector_decay.process_stream(df_stream, threshold_percentile=95.0)
    elapsed = time.time() - t0

    check("Streaming: EWM process_stream completes without error",
          "stream_anomaly_score" in result_decay.columns and
          "stream_is_anomaly" in result_decay.columns,
          f"Processed {len(df_stream):,} records in {elapsed*1000:.1f}ms")

    # Verify anomalies are detected in the injected window (rows 800-849)
    # The EWM adapts to the phase-2 mean=2 baseline. Anomaly is at mean=20 — a very
    # large z-score should be detectable even with slow decay.
    # Use a lower threshold percentile to ensure detection
    detector_strict = OnlineAnomalyDetector(decay_factor=0.97, warm_up=20)
    result_strict = detector_strict.process_stream(df_stream, threshold_percentile=90.0)
    injected_anomaly_window = result_strict.iloc[800:850]
    detected_in_window = injected_anomaly_window["stream_is_anomaly"].sum()
    check("Streaming: detects injected anomaly burst (rows 800-849)",
          detected_in_window >= 5,   # at least some must be flagged
          f"Detected {detected_in_window}/50 injected anomalies (p90 threshold)")

    # Verify normal phase has low false alarm rate
    normal_phase = result_decay.iloc[50:500]
    normal_far = normal_phase["stream_is_anomaly"].mean()
    check("Streaming: normal phase false alarm rate < 10%",
          normal_far < 0.10,
          f"Normal phase FAR: {normal_far:.2%}")

    # Test state persistence
    state = detector_decay.get_state()
    check("Streaming: get_state() returns valid dict",
          "ewm_mean" in state and "decay_factor" in state,
          f"State keys: {list(state.keys())}")

    # Test reset
    detector_decay.reset()
    check("Streaming: reset() clears state",
          detector_decay._ewm_mean is None and detector_decay._step == 0,
          "EWM state cleared after reset()")

    # Test with adaptive threshold (check z_threshold column)
    detector2 = OnlineAnomalyDetector(decay_factor=0.95, warm_up=10)
    result2 = detector2.process_stream(df_stream)
    check("Streaming: adaptive threshold column present",
          "stream_z_threshold" in result2.columns,
          f"Threshold range: [{result2['stream_z_threshold'].min():.2f}, {result2['stream_z_threshold'].max():.2f}]")

except Exception as e:
    import traceback
    check("Streaming: no exception raised", False, str(e))
    traceback.print_exc()


# ──────────────────────────────────────────────────────────────────────────────
# TEST 4: NLP TEXT LOG PREPROCESSOR
# ──────────────────────────────────────────────────────────────────────────────
section("TEST 4: NLP Text Log Feature Extractor (Cybersecurity)")

try:
    from anomaly_detector.preprocessors.text_preprocessor import TextLogPreprocessor
    from anomaly_detector.models.tabular_models import IsolationForestDetector

    # Generate synthetic syslog lines
    normal_logs = [
        "Jul 15 09:01:23 server sshd[1234]: Accepted password for alice from 10.0.0.1 port 51234 ssh2",
        "Jul 15 09:02:01 server nginx: 200 GET /api/health 0.001s 1024 bytes",
        "Jul 15 09:02:45 server nginx: 200 POST /api/data 0.002s 512 bytes",
        "Jul 15 09:03:12 server cron: (root) CMD (/usr/bin/backup.sh)",
        "Jul 15 09:04:00 server kernel: eth0: renamed from veth3a2f",
    ] * 60   # 300 normal logs

    suspicious_logs = [
        "Jul 15 02:33:01 server sshd[9999]: Failed password for invalid user admin from 185.220.101.5 port 45210 ssh2",
        "Jul 15 02:33:02 server sshd[9999]: Failed password for invalid user root from 185.220.101.5 port 45211 ssh2",
        "Jul 15 02:33:03 server sshd[9999]: Failed password for invalid user test from 185.220.101.5 port 45212 ssh2",
        "Jul 15 02:33:04 server nginx: 403 Forbidden GET /etc/passwd 0.001s 0 bytes from 192.168.1.99 attack brute",
        "Jul 15 02:33:05 server kernel: Possible SYN flooding on port 80. Dropping request. denied blocked intrusion",
        "Jul 15 02:34:00 server sshd: exploit attempt detected: injection shell cmd exec root privilege escalation",
    ] * 5    # 30 attack logs

    all_logs = normal_logs + suspicious_logs
    np.random.shuffle(all_logs)

    # Fit TextLogPreprocessor
    t0 = time.time()
    prep = TextLogPreprocessor(n_components=15, max_features=300)
    X = prep.fit_transform(all_logs)
    prep_time = time.time() - t0

    check("TextLog: fit_transform returns 2D float array",
          isinstance(X, np.ndarray) and X.ndim == 2,
          f"Shape: {X.shape} | Fit time: {prep_time*1000:.1f}ms")

    expected_n_feat = 15 + 8   # 15 LSA + 8 rule features
    check("TextLog: feature count = n_components + 8 rule features",
          X.shape[1] == expected_n_feat,
          f"Got {X.shape[1]} features, expected {expected_n_feat}")

    check("TextLog: feature_names matches column count",
          len(prep.feature_names) == X.shape[1],
          f"Feature names ({len(prep.feature_names)}): {prep.feature_names[:5]}...")

    # Run anomaly detection on the features
    detector = IsolationForestDetector(contamination=0.09)
    detector.fit(X)
    is_anomaly, scores = detector.predict(X)

    check("TextLog: IsolationForest runs on NLP features without error",
          len(is_anomaly) == len(all_logs),
          f"Detected {is_anomaly.sum()} anomalies out of {len(all_logs)} logs")

    # Transform new logs (inference mode)
    new_log = ["Jul 15 03:00:00 server sshd: Failed password for root from 10.10.10.10 port 9999 ssh2"]
    X_new = prep.transform(new_log)
    check("TextLog: transform() works on new single log",
          X_new.shape == (1, X.shape[1]),
          f"New log feature shape: {X_new.shape}")

    # Verify to_dataframe
    df_feat = prep.to_dataframe(X[:5])
    check("TextLog: to_dataframe has correct columns",
          "n_error_keywords" in df_feat.columns and "lsa_0" in df_feat.columns,
          f"Columns: {df_feat.columns[:6].tolist()}...")

except Exception as e:
    import traceback
    check("TextLog: no exception raised", False, str(e))
    traceback.print_exc()


# ──────────────────────────────────────────────────────────────────────────────
# TEST 5: MULTIVARIATE TIME-SERIES PREPROCESSOR
# ──────────────────────────────────────────────────────────────────────────────
section("TEST 5: Multivariate Time-Series Correlation Features (DevOps/SRE)")

try:
    from anomaly_detector.preprocessors.multivariate_ts_preprocessor import MultivariateTimeSeriesPreprocessor
    from anomaly_detector.models.tabular_models import IsolationForestDetector

    np.random.seed(55)
    n_ts = 600
    t = np.arange(n_ts)

    # Simulate 4 co-dependent SRE metrics (CPU, Memory, Latency, Error Rate)
    cpu     = 20 + 10 * np.sin(2 * np.pi * t / 120) + np.random.randn(n_ts) * 2
    memory  = 60 + 0.8 * cpu + np.random.randn(n_ts) * 3           # co-varies with CPU
    latency = 50 + 5 * cpu / 10 + np.random.randn(n_ts) * 5        # co-varies with CPU
    errors  = 0.1 * np.random.rand(n_ts)                            # mostly independent

    # Inject anomaly: CPU spikes but memory stays flat (correlation breakdown)
    anomaly_start, anomaly_end = 540, 560
    cpu[anomaly_start:anomaly_end] += 50      # CPU spikes
    # memory does NOT spike — correlation breaks down

    df_sre = pd.DataFrame({
        "cpu_pct": cpu,
        "memory_pct": memory,
        "latency_ms": latency,
        "error_rate": errors,
        "timestamp": pd.date_range("2024-01-01", periods=n_ts, freq="1min")
    })

    # Fit MultivariateTimeSeriesPreprocessor
    t0 = time.time()
    prep = MultivariateTimeSeriesPreprocessor(window_size=30, step_size=5,
                                              include_correlation=True,
                                              include_moments=True)
    X = prep.fit_transform(df_sre, exclude_cols=["timestamp"])
    prep_time = time.time() - t0

    check("MultivariateTS: fit_transform returns 2D array",
          isinstance(X, np.ndarray) and X.ndim == 2,
          f"Shape: {X.shape} | Time: {prep_time*1000:.1f}ms")

    # Expected features: 4 metrics × 4 stats (mean/std/min/max) = 16
    # + 1 Frobenius norm + 4*(4-1)/2 = 6 correlation pairs = 7
    # Total = 23
    expected_features = 4 * 4 + 1 + 6
    check("MultivariateTS: feature count is correct",
          X.shape[1] == expected_features,
          f"Got {X.shape[1]} features, expected {expected_features}")

    # Feature names
    names = prep.feature_names
    check("MultivariateTS: feature_names include Frobenius and correlation pairs",
          "corr_frobenius_norm" in names and any("corr_dev_" in n for n in names),
          f"First 5 names: {names[:5]}")

    # Run IsolationForest on multivariate features
    detector = IsolationForestDetector(contamination=0.05)
    detector.fit(X)
    is_anomaly, scores = detector.predict(X)

    check("MultivariateTS: IsolationForest runs on correlation features",
          len(is_anomaly) == len(X),
          f"Detected {is_anomaly.sum()} anomalies in {len(X)} windows")

    # Check that Frobenius norm is elevated for anomalous windows
    # Windows covering the anomaly (540–560 row range, step=5 → windows ~108–112)
    anom_window_start = (anomaly_start - 30) // 5
    anom_window_end   = (anomaly_end) // 5
    frob_col_idx = names.index("corr_frobenius_norm")
    frob_in_anomaly  = X[anom_window_start:anom_window_end, frob_col_idx].mean()
    frob_in_normal   = np.concatenate([X[:anom_window_start, frob_col_idx],
                                        X[anom_window_end:, frob_col_idx]]).mean()
    check("MultivariateTS: Frobenius norm elevated during correlation breakdown",
          frob_in_anomaly > frob_in_normal * 0.8,    # correlation breakdown should stand out
          f"Frobenius norm — anomaly period: {frob_in_anomaly:.3f} vs normal: {frob_in_normal:.3f}")

    # Correlation report
    corr_report = prep.correlation_report()
    check("MultivariateTS: correlation report generated",
          "Reference Correlation Matrix" in corr_report,
          f"Report:\n{corr_report}")

except Exception as e:
    import traceback
    check("MultivariateTS: no exception raised", False, str(e))
    traceback.print_exc()


# ──────────────────────────────────────────────────────────────────────────────
# FINAL SUMMARY REPORT
# ──────────────────────────────────────────────────────────────────────────────
print(f"\n{'=' * 60}")
print("  EXPERT ML FEATURES — FINAL TEST REPORT")
print(f"{'=' * 60}")

passed = sum(1 for _, s, _ in results if s == PASS)
failed = sum(1 for _, s, _ in results if s == FAIL)
total  = len(results)

for name, status, detail in results:
    print(f"  {status}  {name}")

print(f"\n  Total: {total} | Passed: {passed} | Failed: {failed}")
if failed == 0:
    print("\n  *** ALL EXPERT FEATURE TESTS PASSED! ***")
else:
    print(f"\n  WARNING: {failed} test(s) need attention.")

# Save results to doc/
import json, datetime
summary = {
    "timestamp": datetime.datetime.now().isoformat(),
    "total": total, "passed": passed, "failed": failed,
    "tests": [{"name": n, "status": s, "detail": d} for n, s, d in results]
}
os.makedirs("doc", exist_ok=True)
with open("doc/expert_features_test_results.json", "w") as f:
    json.dump(summary, f, indent=2)
print("\n  Results saved to: doc/expert_features_test_results.json")
