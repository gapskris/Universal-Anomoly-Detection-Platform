"""
test_industry_speed.py
Benchmarks the UADP pipelines across all 7 industries to measure training time,
batch inference time, and single-record latency, comparing them with industry SLAs.
"""

import sys, os, time, io
import numpy as np
import pandas as pd

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from anomaly_detector.preprocessors.tabular import TabularPreprocessor
from anomaly_detector.preprocessors.time_series import TimeSeriesPreprocessor
from anomaly_detector.preprocessors.sequential import SequentialPreprocessor
from anomaly_detector.models import get_detector
from anomaly_detector.models.ensemble import EnsembleDetector

# Target Industry SLAs (in milliseconds per record)
SLAS = {
    'Banking & FinTech':   50.0,   # Card auth limit
    'Cybersecurity':       10.0,   # Core router throughput limit
    'Manufacturing / IoT':100.0,   # PLC sensor stream limit
    'E-Commerce':         100.0,   # Web session click rate limit
    'Healthcare':         200.0,   # Patient monitor refresh limit
    'DevOps / SRE':      1000.0,   # Prometheus alert scraping SLA
    'Supply Chain':      2000.0,   # ERP order batch SLA
}

def benchmark_use_case(name, df_path, exclude, algo_name, pipeline_type):
    print(f"\nBenchmarking Use Case: {name} (Model: {algo_name})")
    df = pd.read_csv(df_path)

    # 1. Preprocessing Time
    t_start = time.perf_counter()
    if pipeline_type == 'tabular':
        prep = TabularPreprocessor()
        X = prep.fit_transform(df, exclude)
    elif pipeline_type == 'time_series':
        target = [c for c in df.columns if c not in exclude and pd.api.types.is_numeric_dtype(df[c])][0]
        prep = TimeSeriesPreprocessor(target_col=target, period=24)
        X = prep.fit_transform(df, exclude)
    elif pipeline_type == 'sequential':
        prep = SequentialPreprocessor(window_size=10)
        X = prep.fit_transform(df, exclude)
    t_prep = (time.perf_counter() - t_start) * 1000

    # 2. Training Time
    if algo_name == 'ensemble':
        det = EnsembleDetector(contamination=0.05)
    elif algo_name == 'autoencoder':
        det = get_detector(algo_name, contamination=0.075, epochs=20)  # fast train for benchmark
    elif name == 'Healthcare':
        det = get_detector(algo_name, contamination=0.0476)
    else:
        det = get_detector(algo_name, contamination=0.05)

    t_start = time.perf_counter()
    det.fit(X)
    t_train = (time.perf_counter() - t_start) * 1000

    # 3. Batch Inference Time
    t_start = time.perf_counter()
    is_anomaly, scores = det.predict(X)
    t_batch = (time.perf_counter() - t_start) * 1000
    t_batch_per_rec = t_batch / len(X)

    # 4. Single-Record Latency (Inference latency on 100 individual records to simulate real-time)
    single_record_times = []
    # Test up to 100 records for latency statistics
    n_test = min(100, len(X))
    for i in range(n_test):
        rec = X[i:i+1]
        t_s = time.perf_counter()
        det.predict(rec)
        single_record_times.append((time.perf_counter() - t_s) * 1000)

    t_single_avg = np.mean(single_record_times)

    sla = SLAS[name]
    status = "✅ PASS" if t_single_avg <= sla else "❌ FAIL (Too Slow)"

    print(f"  Dataset rows      : {len(df)}")
    print(f"  Prep Time         : {t_prep:.2f} ms")
    print(f"  Train Time        : {t_train:.2f} ms")
    print(f"  Batch Predict     : {t_batch:.2f} ms ({t_batch_per_rec:.4f} ms/rec)")
    print(f"  Single Record Lat : {t_single_avg:.4f} ms")
    print(f"  Industry SLA      : {sla:.2f} ms")
    print(f"  Status            : {status}")

    return {
        'Industry': name,
        'Dataset': df_path,
        'Rows': len(df),
        'Algorithm': algo_name,
        'Prep Time (ms)': round(t_prep, 2),
        'Train Time (ms)': round(t_train, 2),
        'Batch Inference (ms)': round(t_batch, 2),
        'Single-Record Latency (ms)': round(t_single_avg, 4),
        'Industry SLA (ms)': sla,
        'Status': status
    }

if __name__ == '__main__':
    print("="*65)
    print(" UADP INDUSTRY PERFORMANCE BENCHMARK SUITE")
    print("="*65)

    results = []

    # 1. Banking
    results.append(benchmark_use_case(
        'Banking & FinTech', 'synthetic_data.csv',
        ['transaction_id', 'is_true_anomaly'], 'local_outlier_factor', 'tabular'
    ))

    # 2. Cybersecurity
    results.append(benchmark_use_case(
        'Cybersecurity', 'cybersecurity_data.csv',
        ['connection_id', 'is_true_anomaly'], 'local_outlier_factor', 'tabular'
    ))

    # 3. Manufacturing
    results.append(benchmark_use_case(
        'Manufacturing / IoT', 'engine_sensors.csv',
        ['tick', 'is_true_anomaly'], 'autoencoder', 'sequential'
    ))

    # 4. E-Commerce
    results.append(benchmark_use_case(
        'E-Commerce', 'ecommerce_data.csv',
        ['session_id', 'is_true_anomaly'], 'isolation_forest', 'tabular'
    ))

    # 5. Healthcare
    results.append(benchmark_use_case(
        'Healthcare', 'healthcare_data.csv',
        ['patient_id', 'is_true_anomaly'], 'isolation_forest', 'tabular'
    ))

    # 6. DevOps
    results.append(benchmark_use_case(
        'DevOps / SRE', 'server_metrics.csv',
        ['timestamp', 'is_true_anomaly'], 'seasonal_esd', 'time_series'
    ))

    # 7. Supply Chain
    results.append(benchmark_use_case(
        'Supply Chain', 'supplychain_data.csv',
        ['order_id', 'is_true_anomaly'], 'ensemble', 'tabular'
    ))

    # Build Markdown Report
    df_res = pd.DataFrame(results)
    report_path = os.path.join("doc", "industry_speed_report.md")

    md = []
    md.append("# UADP Industry Performance & Latency Report")
    md.append("\nThis report benchmarks the UADP pipelines against standard real-time industry SLAs.")
    md.append("\n## Performance Metrics Table\n")
    md.append(df_res.to_markdown(index=False))
    md.append("\n\n## Summary of Findings")
    
    fails = df_res[df_res['Status'].str.contains("FAIL")]
    if len(fails) == 0:
        md.append("\n✅ **All pipelines satisfy the real-time industry SLAs.** No debugging or optimizations are required.")
    else:
        md.append(f"\n⚠️ **{len(fails)} pipelines failed to meet the SLA limits.** Optimization is required.")

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md))

    print("\nReport saved to: doc/industry_speed_report.md")
