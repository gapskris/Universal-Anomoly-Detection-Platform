"""UADP Quick Run Check — all features, modules, pipelines, and doc files."""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

results = []

def chk(name, ok, note=''):
    status = 'PASS' if ok else 'FAIL'
    results.append((name, ok, note))
    line = f'  [{status}]  {name}'
    if note:
        line += f'  -- {note}'
    print(line)

print('=== UADP QUICK RUN CHECK ===')

# ── 1. Module Imports ────────────────────────────────────────────────
print('\n[1/5] Module Imports (23 modules)...')
mods = [
    'anomaly_detector', 'anomaly_detector.core', 'anomaly_detector.models',
    'anomaly_detector.models.tabular_models', 'anomaly_detector.models.seq_models',
    'anomaly_detector.models.ts_models', 'anomaly_detector.models.ensemble',
    'anomaly_detector.preprocessors', 'anomaly_detector.preprocessors.tabular',
    'anomaly_detector.preprocessors.sequential', 'anomaly_detector.preprocessors.time_series',
    'anomaly_detector.preprocessors.text_preprocessor',
    'anomaly_detector.preprocessors.multivariate_ts_preprocessor',
    'anomaly_detector.explainability', 'anomaly_detector.explainability.shap_explainer',
    'anomaly_detector.explainability.ae_explainer',
    'anomaly_detector.tuning', 'anomaly_detector.tuning.optimizer',
    'anomaly_detector.tuning.evt_threshold',
    'anomaly_detector.streaming', 'anomaly_detector.streaming.online_detector',
    'anomaly_detector.drift', 'anomaly_detector.drift.detector',
]
for m in mods:
    try:
        __import__(m)
        chk(m, True)
    except Exception as e:
        chk(m, False, str(e))

# ── 2. Core Pipeline Smoke Test ─────────────────────────────────────
print('\n[2/5] Core Pipeline Smoke Tests...')
import numpy as np
import pandas as pd

# Tabular - IF
try:
    from anomaly_detector.preprocessors import TabularPreprocessor
    from anomaly_detector.models.tabular_models import IsolationForestDetector
    np.random.seed(0)
    df = pd.DataFrame(np.random.randn(200, 4), columns=['a', 'b', 'c', 'd'])
    df.iloc[190:] *= 10
    X = TabularPreprocessor().fit_transform(df, [])
    det = IsolationForestDetector(contamination=0.05)
    det.fit(X)
    flags, scores = det.predict(X)
    chk('Tabular Isolation Forest pipeline', flags.sum() > 0, f'{flags.sum()} anomalies')
except Exception as e:
    chk('Tabular Isolation Forest pipeline', False, str(e))

# Tabular - LOF
try:
    from anomaly_detector.models.tabular_models import LocalOutlierFactorDetector
    det_lof = LocalOutlierFactorDetector(contamination=0.05)
    det_lof.fit(X)
    flags_l, _ = det_lof.predict(X)
    chk('Tabular LOF pipeline', flags_l.sum() > 0, f'{flags_l.sum()} anomalies')
except Exception as e:
    chk('Tabular LOF pipeline', False, str(e))

# Ensemble
try:
    from anomaly_detector.models.ensemble import EnsembleDetector
    ens = EnsembleDetector(contamination=0.05)
    ens.fit(X)
    flags_e, _ = ens.predict(X)
    chk('Ensemble detector pipeline', flags_e.sum() > 0, f'{flags_e.sum()} anomalies')
except Exception as e:
    chk('Ensemble detector pipeline', False, str(e))

# Sequential - Autoencoder
try:
    from anomaly_detector.preprocessors import SequentialPreprocessor
    from anomaly_detector.models.seq_models import AutoencoderDetector
    np.random.seed(1)
    df_seq = pd.DataFrame(np.random.randn(150, 3), columns=['s1', 's2', 's3'])
    X_w = SequentialPreprocessor(window_size=10).fit_transform(df_seq, [])
    ae = AutoencoderDetector(contamination=0.05, epochs=3, bottleneck_dim=4)
    ae.fit(X_w)
    flags_ae, sc_ae = ae.predict(X_w)
    chk('Sequential Autoencoder pipeline', len(flags_ae) > 0, f'{flags_ae.sum()} anomalies in {len(flags_ae)} windows')
except Exception as e:
    chk('Sequential Autoencoder pipeline', False, str(e))

# ── 3. Expert Feature Smoke Tests ──────────────────────────────────
print('\n[3/5] Expert Feature Smoke Tests...')

# AE Explainer
try:
    from anomaly_detector.explainability.ae_explainer import AutoencoderExplainer
    exp = AutoencoderExplainer(ae, feature_names=['s1', 's2', 's3'])
    attrs = exp.explain(X_w)
    row_ok = abs(attrs.sum(axis=1) - 100.0).max() < 1.0
    chk('AE Reconstruction Explainer', attrs.shape[1] == 3 and row_ok,
        f'shape={attrs.shape}, rows sum to 100%={row_ok}')
except Exception as e:
    chk('AE Reconstruction Explainer', False, str(e))

# EVT Threshold
try:
    from anomaly_detector.tuning.evt_threshold import EVTThreshold
    np.random.seed(2)
    sc_train = abs(np.random.randn(600)) * 0.5
    sc_train = np.append(sc_train, abs(np.random.pareto(1.5, 30)) + 1.0)
    evt = EVTThreshold(pot_quantile=0.88, false_alarm_rate=0.01)
    evt.fit(sc_train)
    preds = evt.predict(sc_train)
    chk('EVT Peak-Over-Threshold', evt.dynamic_threshold is not None,
        f'threshold={evt.dynamic_threshold:.4f}, GPD xi={evt.gpd_shape:.3f}')
except Exception as e:
    chk('EVT Peak-Over-Threshold', False, str(e))

# EWM Streaming
try:
    from anomaly_detector.streaming.online_detector import OnlineAnomalyDetector
    np.random.seed(3)
    df_s = pd.DataFrame(np.random.randn(300, 3), columns=['x', 'y', 'z'])
    # inject burst
    df_s.iloc[280:] += 15
    ods = OnlineAnomalyDetector(decay_factor=0.95, warm_up=10)
    res = ods.process_stream(df_s, threshold_percentile=90.0)
    burst_detected = res.iloc[280:]['stream_is_anomaly'].sum()
    state = ods.get_state()
    ods.reset()
    chk('EWM Time-Decay Streaming', burst_detected >= 3 and 'ewm_mean' in state,
        f'{burst_detected}/20 burst anomalies detected, state keys OK')
except Exception as e:
    chk('EWM Time-Decay Streaming', False, str(e))

# NLP Text Log Preprocessor
try:
    from anomaly_detector.preprocessors.text_preprocessor import TextLogPreprocessor
    logs = (
        ['Jul 15 sshd: Accepted password for alice from 10.0.0.1 port 22'] * 80 +
        ['attack failed brute force root denied intrusion exploit shell exec'] * 20
    )
    prep_t = TextLogPreprocessor(n_components=8, max_features=200)
    X_t = prep_t.fit_transform(logs)
    X_new = prep_t.transform(logs[:5])
    chk('NLP Text Log Preprocessor', X_t.ndim == 2 and X_new.shape[1] == X_t.shape[1],
        f'fit shape={X_t.shape}, transform shape={X_new.shape}')
except Exception as e:
    chk('NLP Text Log Preprocessor', False, str(e))

# Multivariate TS Preprocessor
try:
    from anomaly_detector.preprocessors.multivariate_ts_preprocessor import MultivariateTimeSeriesPreprocessor
    np.random.seed(4)
    t = np.arange(300)
    df_mv = pd.DataFrame({
        'cpu': 20 + 5*np.sin(2*np.pi*t/60) + np.random.randn(300)*2,
        'mem': 60 + np.random.randn(300)*3,
        'lat': 50 + np.random.randn(300)*5,
    })
    prep_mv = MultivariateTimeSeriesPreprocessor(window_size=20, step_size=5,
                                                  include_correlation=True)
    X_mv = prep_mv.fit_transform(df_mv)
    corr_report = prep_mv.correlation_report()
    chk('Multivariate TS Preprocessor', X_mv.ndim == 2 and 'corr_frobenius_norm' in prep_mv.feature_names,
        f'shape={X_mv.shape}, features={len(prep_mv.feature_names)}')
except Exception as e:
    chk('Multivariate TS Preprocessor', False, str(e))

# ── 4. Drift & Tuning Smoke Tests ───────────────────────────────────
print('\n[4/5] Drift Detection & Tuning...')

# Drift Detector
try:
    from anomaly_detector.drift.detector import DriftDetector
    np.random.seed(5)
    ref = np.random.randn(200, 3)
    shifted = np.random.randn(60, 3) + 4.0   # clearly drifted
    dd = DriftDetector(alpha=0.05)
    dd.fit(ref)
    dr = dd.detect(shifted)
    chk('Drift Detector (KS test)', dr['drift_detected'] is True,
        f'drifted features: {dr["features_drifted"]}')
except Exception as e:
    chk('Drift Detector (KS test)', False, str(e))

# Hyperparameter Optimizer (fast, 3 trials)
try:
    from anomaly_detector.tuning.optimizer import HyperparameterOptimizer
    np.random.seed(6)
    X_opt = np.random.randn(200, 3)
    opt = HyperparameterOptimizer(n_trials=3, seed=42)
    params = opt.optimize_isolation_forest(X_opt)
    chk('HyperparameterOptimizer (Optuna)', 'contamination' in params,
        f'best params: {params}')
except Exception as e:
    chk('HyperparameterOptimizer (Optuna)', False, str(e))

# ── 5. Documentation Files Check ────────────────────────────────────
print('\n[5/5] Documentation Files...')
doc_files = {
    'doc/UADP_Feature_Guide.md':           'Main feature guide',
    'doc/expert_improvements.md':           'Expert ML features (NEW)',
    'doc/audit_report.md':                  'Final code audit (NEW)',
    'doc/use_case_benchmarks.md':           'Industry F1 benchmarks',
    'doc/production_throughput_report.md':  'Production throughput report',
    'doc/test_statistics.md':               'Test statistics',
    'doc/expert_features_test_results.json':'Expert tests JSON (NEW)',
    'doc/walkthrough.md':                   'Walkthrough',
    'doc/algo_isolation_forest.md':         'IF algorithm deep-dive',
    'doc/algo_autoencoder.md':              'AE algorithm deep-dive',
    'doc/algo_seasonal_esd.md':             'SESD algorithm deep-dive',
    'doc/algo_local_outlier_factor.md':     'LOF algorithm deep-dive',
    'doc/algo_interquartile_range.md':      'IQR algorithm deep-dive',
    'doc/anomaly_detection_analysis.md':    'Algorithm-to-use-case mapping',
    'doc/industry_speed_report.md':         'Industry speed benchmarks',
    'doc/production_throughput_results.csv':'Throughput CSV data',
    'doc/scripts/dashboard.py':             'Dashboard script archive',
    'doc/scripts/test_expert_features.py':  'Expert tests archive (NEW)',
    'doc/scripts/test_usecases.py':         'Use case tests archive',
    'doc/scripts/test_production_throughput.py': 'Throughput tests archive',
    'doc/datasets/banking_and_fintech_sample.csv':   'Banking dataset',
    'doc/datasets/cybersecurity_sample.csv':          'Cybersecurity dataset',
    'doc/datasets/manufacturing___iot_sample.csv':    'Manufacturing dataset',
    'doc/datasets/healthcare_sample.csv':             'Healthcare dataset',
    'doc/automotive_analysis.md':                     'Automotive embedded analysis report (NEW)',
    'doc/scripts/test_automotive_feasibility.py':     'Automotive test script archive (NEW)',
    'doc/regulated_domains_analysis.md':              'Regulated domains feasibility analysis (NEW)',
}

for path, desc in doc_files.items():
    exists = os.path.exists(path)
    size = os.path.getsize(path) if exists else 0
    chk(desc, exists and size > 50, f'{path} ({size:,} bytes)')

# ── Final Summary ────────────────────────────────────────────────────
print('\n' + '='*55)
passed = sum(1 for _, ok, _ in results if ok)
failed = sum(1 for _, ok, _ in results if not ok)
total  = len(results)
print(f'  TOTAL: {total} | PASSED: {passed} | FAILED: {failed}')
if failed == 0:
    print('  *** ALL QUICK RUN CHECKS PASSED ***')
else:
    print(f'\n  FAILED CHECKS:')
    for name, ok, note in results:
        if not ok:
            print(f'    - {name}: {note}')
