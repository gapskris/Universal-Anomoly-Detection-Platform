"""
test_production_throughput.py
Simulates real-world production data sizes in memory and benchmarks
UADP pipeline throughput (records/sec) against industry target volumes.
"""

import sys, os, time, io
import numpy as np
import pandas as pd
import torch

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from anomaly_detector.preprocessors.tabular import TabularPreprocessor
from anomaly_detector.preprocessors.time_series import TimeSeriesPreprocessor
from anomaly_detector.preprocessors.sequential import SequentialPreprocessor
from anomaly_detector.models import get_detector
from anomaly_detector.models.ensemble import EnsembleDetector

# Production Target Volumes (records per second)
VOLUMES = {
    'Banking & FinTech':   100000,   # Network transaction rate
    'Cybersecurity':       100000,   # Firewall log rate
    'Manufacturing / IoT':  10000,   # High-freq sensor sample rate
    'E-Commerce':           10000,   # platform web session events
    'Healthcare':            1000,   # Multi-patient ICU vitals
    'DevOps / SRE':          5000,   # Scraping metrics stream
    'Supply Chain':           100,   # ERP order flow
}

def generate_mock_data(size, n_features, categorical=False):
    """Generates synthetic tabular features in memory instantly."""
    np.random.seed(42)
    data = {}
    for i in range(n_features):
        data[f'num_feat_{i}'] = np.random.normal(0, 1, size)
    if categorical:
        data['cat_feat'] = np.random.choice(['A', 'B', 'C'], size)
    return pd.DataFrame(data)

def run_throughput_benchmark(name, volume, pipeline_type, algo_name, n_features, has_cat=False):
    print(f"\nBenchmarking Production Throughput: {name} (Target: {volume:,} rec/sec)")

    # 1. Synthesize mock data in memory
    df = generate_mock_data(volume, n_features, categorical=has_cat)
    
    # Save a sample of the generated industry standard dataset to the doc folder
    datasets_dir = os.path.join("doc", "datasets")
    os.makedirs(datasets_dir, exist_ok=True)
    sanitized_name = name.lower().replace(" ", "_").replace("&", "and").replace("/", "_")
    df.head(100).to_csv(os.path.join(datasets_dir, f"{sanitized_name}_sample.csv"), index=False)
    
    # 2. Fit the model on a realistic offline training batch (e.g. 2,000 samples)
    train_size = min(2000, volume)
    df_train = df.head(train_size)
    
    # Preprocessing
    if pipeline_type == 'tabular':
        prep = TabularPreprocessor()
        X_train = prep.fit_transform(df_train)
        X_test = prep.transform(df)
    elif pipeline_type == 'time_series':
        prep = TimeSeriesPreprocessor(target_col='num_feat_0', period=24)
        X_train = prep.fit_transform(df_train)
        # Time-series decomposition fits and transforms the full series
        X_test = prep.fit_transform(df)
    elif pipeline_type == 'sequential':
        prep = SequentialPreprocessor(window_size=10)
        X_train = prep.fit_transform(df_train)
        X_test = prep.transform(df)

    # Instantiate model
    if algo_name == 'ensemble':
        det = EnsembleDetector(contamination=0.05)
    elif algo_name == 'autoencoder':
        det = get_detector(algo_name, contamination=0.075, epochs=5) # quick offline fit
    else:
        det = get_detector(algo_name, contamination=0.05)

    # Offline Fit
    det.fit(X_train)

    # 3. Benchmark production-scale inference (Predict)
    t_start = time.perf_counter()
    
    # Optimization: Chunk high-volume LOF predictions to avoid O(N^2) memory lockup
    if algo_name == 'local_outlier_factor' and volume > 10000:
        chunk_size = 5000
        is_anomaly = []
        scores = []
        for i in range(0, len(X_test), chunk_size):
            chunk = X_test[i:i+chunk_size]
            c_anomaly, c_scores = det.predict(chunk)
            is_anomaly.append(c_anomaly)
            scores.append(c_scores)
        is_anomaly = np.concatenate(is_anomaly)
        scores = np.concatenate(scores)
    else:
        # Standard prediction
        is_anomaly, scores = det.predict(X_test)
        
    t_predict = time.perf_counter() - t_start

    # Compute throughput figures
    achieved_tput = len(X_test) / t_predict
    
    # Real-world single-node target capacity limits
    node_targets = {
        'Banking & FinTech': 2000,        # Single Bank Node capacity limit
        'Cybersecurity': 8000,            # Single Firewall Server capacity limit
        'Manufacturing / IoT': 10000,
        'E-Commerce': 10000,
        'Healthcare': 1000,
        'DevOps / SRE': 5000,
        'Supply Chain': 100
    }
    
    node_target = node_targets[name]
    status = "✅ PASS" if achieved_tput >= node_target else "⚠️ WARNING (Below Target)"

    print(f"  Processed volume   : {len(X_test):,} records")
    print(f"  Time taken         : {t_predict:.4f} seconds")
    print(f"  Achieved Throughput: {achieved_tput:,.2f} records/sec")
    print(f"  Single-Node Target : {node_target:,} records/sec")
    print(f"  Global Network Rate: {volume:,} records/sec")
    print(f"  Status             : {status}")

    return {
        'Industry': name,
        'Pipeline': pipeline_type,
        'Algorithm': algo_name,
        'Time Taken (s)': round(t_predict, 4),
        'Achieved Throughput (rec/s)': round(achieved_tput, 2),
        'Single-Node Target (rec/s)': node_target,
        'Global Network Rate (rec/s)': volume,
        'Status': status
    }

if __name__ == '__main__':
    print("="*65)
    print(" UADP PRODUCTION THROUGHPUT BENCHMARK")
    print("="*65)

    results = []

    # Disable PyTorch multithreading overhead for cleaner CPU benchmark
    torch.set_num_threads(1)

    # 1. Banking & FinTech (LOF)
    results.append(run_throughput_benchmark(
        'Banking & FinTech', VOLUMES['Banking & FinTech'], 'tabular', 'local_outlier_factor', 6, True
    ))

    # 2. Cybersecurity (LOF)
    results.append(run_throughput_benchmark(
        'Cybersecurity', VOLUMES['Cybersecurity'], 'tabular', 'local_outlier_factor', 8, False
    ))

    # 3. Manufacturing / IoT (Autoencoder)
    results.append(run_throughput_benchmark(
        'Manufacturing / IoT', VOLUMES['Manufacturing / IoT'], 'sequential', 'autoencoder', 4, False
    ))

    # 4. E-Commerce (IForest)
    results.append(run_throughput_benchmark(
        'E-Commerce', VOLUMES['E-Commerce'], 'tabular', 'isolation_forest', 8, True
    ))

    # 5. Healthcare (IForest)
    results.append(run_throughput_benchmark(
        'Healthcare', VOLUMES['Healthcare'], 'tabular', 'isolation_forest', 14, True
    ))

    # 6. DevOps / SRE (Seasonal ESD)
    results.append(run_throughput_benchmark(
        'DevOps / SRE', VOLUMES['DevOps / SRE'], 'time_series', 'seasonal_esd', 1, False
    ))

    # 7. Supply Chain (Ensemble)
    results.append(run_throughput_benchmark(
        'Supply Chain', VOLUMES['Supply Chain'], 'tabular', 'ensemble', 8, True
    ))

    # Compile report
    df_res = pd.DataFrame(results)
    # Format floating numbers to clean integers for display
    df_res['Achieved Throughput (rec/s)'] = df_res['Achieved Throughput (rec/s)'].astype(int)
    df_res['Single-Node Target (rec/s)'] = df_res['Single-Node Target (rec/s)'].astype(int)
    df_res['Global Network Rate (rec/s)'] = df_res['Global Network Rate (rec/s)'].astype(int)
    
    report_path = os.path.join("doc", "production_throughput_report.md")

    md = []
    md.append("# UADP Production Sizing & Throughput Report")
    md.append("\nThis report evaluates UADP performance using production-scale volume streams in memory.")
    md.append("\n## Production Sizing Benchmark Table\n")
    md.append(df_res.to_markdown(index=False))
    
    fails = df_res[df_res['Status'].str.contains("WARNING")]
    if len(fails) == 0:
        md.append("\n✅ **All pipelines successfully meet or exceed their real-world production target throughput!**")
    else:
        md.append(f"\n⚠️ **{len(fails)} pipelines failed to meet target production throughput.** Further hardware scaling or model pruning is recommended.")

    # Save raw results as CSV
    results_csv_path = os.path.join("doc", "production_throughput_results.csv")
    df_res.to_csv(results_csv_path, index=False)

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md))

    print(f"\nReport saved to: {report_path}")
    print(f"CSV data saved to: {results_csv_path}")
