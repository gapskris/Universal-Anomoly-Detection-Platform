# 🔍 UADP — Universal Anomaly Detection Platform

> **Production-grade anomaly detection for the modern data-driven enterprise.**
> Detect fraud, failures, intrusions, and anomalies across any data domain — with explainability, drift monitoring, real-time streaming, and a beautiful web dashboard.

---

## What Is UADP?

UADP is a modular, extensible machine learning platform that learns what *normal* looks like in your data and automatically flags anything that deviates from it. Unlike rule-based alerting ("flag if value > X"), UADP adapts to your data's actual distribution — handling seasonality, high dimensionality, temporal patterns, and complex sensor correlations.

**Version 2.0** — 8 core enhancements + **5 expert ML improvements** (v2.1):
Ensemble Scoring · SHAP Explainability · Concept Drift Detection · Real-Time Streaming · Hyperparameter Auto-Tuning · Web Dashboard · Active Learning · Benchmark Suite
**+** AE Explainability · EVT Dynamic Thresholding · EWM Time-Decay Streaming · NLP Text Logs · Multivariate TS Correlation

---

## Real-World Use Cases

| Industry | What UADP Detects |
|:---------|:-----------------|
| 🏦 **Banking & FinTech** | Fraudulent transactions, money laundering, account takeovers |
| 🛡️ **Cybersecurity** | Network intrusions, anomalous login behaviour, DDoS attacks |
| 🏭 **Manufacturing / IoT** | Machine failures, sensor drift, predictive maintenance signals |
| 🛒 **E-Commerce** | Bot traffic, fake reviews, order anomalies |
| 🏥 **Healthcare** | Abnormal patient vitals, billing fraud, equipment malfunctions |
| ⚙️ **DevOps / SRE** | CPU/memory spikes, latency anomalies, service outages |
| 🚚 **Supply Chain** | Demand spikes, inventory anomalies, logistics disruptions |

---

## Feature Overview

### Detection Pipelines

| Pipeline | Data Type | Algorithm(s) | Example Dataset |
|:---------|:----------|:-------------|:----------------|
| **Tabular** | Structured rows, no time order | Isolation Forest, LOF, IQR, Ensemble | `synthetic_data.csv` |
| **Time-Series** | Date-indexed, seasonal metrics | Seasonal ESD (S-H-ESD) | `server_metrics.csv` |
| **Sequential** | Multi-sensor IoT windows | Deep Autoencoder (PyTorch, GPU) | `engine_sensors.csv` |

### Detection Algorithms

| Algorithm | Best For | F1 (test) |
|:----------|:---------|:---------:|
| **Local Outlier Factor** | Density-based anomalies, local clusters | **0.9505** |
| **Isolation Forest** | High-dimensional data, general purpose | 0.6602 |
| **Ensemble (IF+LOF+IQR)** | Production — minimize false positives | 0.5049 |
| **IQR** | Simple numeric checks, data quality | 0.3059 |
| **Seasonal ESD** | Cyclic time-series (CPU, traffic, KPIs) | — |
| **Deep Autoencoder** | Multi-sensor IoT telemetry (GPU) | >0.80 |

### Advanced Features (v2.0 — 8 Core Enhancements)

| Feature | What It Does |
|:--------|:-------------|
| 🔀 **Ensemble Scoring** | Combines IF + LOF + IQR via weighted consensus |
| 📉 **Concept Drift Detection** | KS test monitors when "normal" shifts over time |
| 🔎 **SHAP Explainability** | Per-feature attribution — explains *why* each anomaly was flagged |
| ⚡ **Real-Time Streaming** | Record-by-record detection with no batch latency |
| 🎯 **Hyperparameter Tuning** | Optuna Bayesian search — no manual tuning needed |
| 🌐 **Web Dashboard** | Drag-and-drop Streamlit UI with Plotly visualizations |
| 🔁 **Active Learning** | Analyst feedback loop that improves precision over time |
| 📊 **Benchmark Suite** | Runs all models, ranks them, auto-recommends the best |

### Expert ML Features (v2.1 — 5 New Capabilities)

| Feature | Module | What It Does |
|:--------|:-------|:-------------|
| 🔬 **AE Reconstruction Explainer** | `explainability/ae_explainer.py` | Decomposes autoencoder loss per sensor — tells *which* sensor triggered the alert |
| 📊 **EVT Dynamic Thresholding** | `tuning/evt_threshold.py` | Fits Generalized Pareto Distribution to score tails — replaces hardcoded contamination % |
| ⚡ **EWM Time-Decay Streaming** | `streaming/online_detector.py` | Exponential time-decay weighting adapts baseline to slow temporal drift |
| 🔐 **NLP Text Log Detection** | `preprocessors/text_preprocessor.py` | Converts raw syslog/firewall text to ML features via TF-IDF LSA + 8 security signals |
| 📡 **Multivariate TS Correlation** | `preprocessors/multivariate_ts_preprocessor.py` | Frobenius norm of correlation deviation catches "silent anomalies" invisible to univariate models |

---

## Project Structure

```
AnomolyDetection/
│
├── anomaly_detector/                    # Core library
│   ├── core.py                          # Pipeline router
│   ├── preprocessors/                   # Feature engineering
│   │   ├── tabular.py                   # RobustScaler + one-hot encoding
│   │   ├── time_series.py               # Seasonal decomposition
│   │   ├── sequential.py                # Sliding window generator
│   │   ├── text_preprocessor.py         # [NEW v2.1] NLP text log → features
│   │   └── multivariate_ts_preprocessor.py  # [NEW v2.1] Correlation deviation features
│   ├── models/                          # Algorithm registry
│   │   ├── tabular_models.py            # Isolation Forest, LOF, IQR
│   │   ├── ts_models.py                 # Seasonal ESD
│   │   ├── seq_models.py                # PyTorch Deep Autoencoder
│   │   └── ensemble.py                  # Weighted ensemble detector
│   ├── drift/
│   │   └── detector.py                  # KS-based concept drift detection
│   ├── explainability/
│   │   ├── shap_explainer.py            # SHAP feature attribution (tree models)
│   │   └── ae_explainer.py              # [NEW v2.1] AE reconstruction decomposition
│   ├── streaming/
│   │   └── online_detector.py           # [UPGRADED v2.1] EWM time-decay streaming
│   ├── tuning/
│   │   ├── optimizer.py                 # Optuna hyperparameter search
│   │   └── evt_threshold.py             # [NEW v2.1] EVT POT dynamic thresholding
│   ├── active_learning/
│   │   └── feedback.py                  # Analyst feedback loop
│   ├── benchmark/
│   │   └── suite.py                     # Model comparison & recommendation
│   └── visualizers/                     # Scatter plots, time-series charts
│
├── dashboard.py                         # [UPGRADED v2.1] Streamlit web dashboard
├── main.py                              # CLI entry point
├── generate_test_data.py                # Synthetic dataset generator
├── test_improvements.py                 # Core features test suite (8/8 PASS)
├── test_usecases.py                     # Industry use-case tests (7/7 PASS)
├── test_production_throughput.py        # Production throughput benchmark (7/7 PASS)
├── test_expert_features.py              # [NEW v2.1] Expert ML tests (28/28 PASS)
├── quick_run_check.py                   # [NEW v2.1] Full health check script
├── requirements.txt                     # Package dependencies
│
└── doc/                                 # Documentation
    ├── UADP_Feature_Guide.md            # Complete feature reference
    ├── expert_improvements.md           # [NEW v2.1] Expert feature deep-dives
    ├── audit_report.md                  # [NEW v2.1] Final code audit report
    ├── use_case_benchmarks.md           # Industry F1 scores
    ├── production_throughput_report.md  # Throughput benchmark results
    ├── test_statistics.md               # Test statistics
    ├── industry_speed_report.md         # Per-record latency vs SLAs
    ├── expert_features_test_results.json # [NEW v2.1] Expert test results JSON
    ├── algo_isolation_forest.md         # Algorithm deep-dive
    ├── algo_local_outlier_factor.md     # Algorithm deep-dive
    ├── algo_interquartile_range.md      # Algorithm deep-dive
    ├── algo_seasonal_esd.md             # Algorithm deep-dive
    ├── algo_autoencoder.md              # Algorithm deep-dive
    ├── anomaly_detection_analysis.md    # Algorithm-to-use-case mapping
    ├── walkthrough.md                   # Implementation walkthrough
    ├── datasets/                        # Industry-standard sample datasets (7 files)
    └── scripts/                         # Archived test & dashboard scripts
```

---

## Quick Start

### 1. Environment Setup

```powershell
# Create virtual environment
python -m venv anomoly-kernel

# Activate (Windows PowerShell)
.\anomoly-kernel\Scripts\Activate.ps1

# Install all dependencies
pip install -r requirements.txt

# Install v2.0 enhancement packages
pip install shap streamlit optuna river plotly
```

### 2. Generate Synthetic Datasets

```bash
python generate_test_data.py
```

Produces:
- `synthetic_data.csv` — 1,050 tabular transaction records (5% anomalies)
- `server_metrics.csv` — Time-series server CPU/memory metrics
- `engine_sensors.csv` — Multivariate IoT engine sensor telemetry

### 3. Launch the Web Dashboard *(Easiest)*

```bash
.\anomoly-kernel\Scripts\streamlit.exe run dashboard.py
```

Open **http://localhost:8501** → Upload any CSV → Select algorithm → Click **Run Detection**.

---

## CLI Usage

### Tabular — Isolation Forest

```bash
python main.py detect \
  --input synthetic_data.csv \
  --output output_if.csv \
  --algorithm isolation_forest \
  --exclude transaction_id is_true_anomaly \
  --visualize if_plot.png
```

### Tabular — Local Outlier Factor

```bash
python main.py detect \
  --input synthetic_data.csv \
  --output output_lof.csv \
  --algorithm local_outlier_factor \
  --exclude transaction_id is_true_anomaly \
  --visualize lof_plot.png
```

### Time-Series — Seasonal ESD

```bash
python main.py detect \
  --input server_metrics.csv \
  --output output_sesd.csv \
  --algorithm seasonal_esd \
  --datetime-col timestamp \
  --target-col cpu_utilization \
  --exclude is_true_anomaly \
  --visualize sesd_plot.png
```

### Sequential (IoT) — Deep Autoencoder

```bash
python main.py detect \
  --input engine_sensors.csv \
  --output output_ae.csv \
  --algorithm autoencoder \
  --exclude tick is_true_anomaly \
  --visualize ae_plot.png \
  --window-size 10 \
  --epochs 100 \
  --bottleneck 2 \
  --contamination 0.075
```

---

## Python API Usage

### Ensemble Detection

```python
from anomaly_detector.models.ensemble import EnsembleDetector
from anomaly_detector.preprocessors.tabular import TabularPreprocessor
import pandas as pd

df = pd.read_csv("synthetic_data.csv")
prep = TabularPreprocessor()
X = prep.fit_transform(df, exclude_cols=['transaction_id', 'is_true_anomaly'])

det = EnsembleDetector(contamination=0.05)
det.fit(X)
is_anomaly, scores = det.predict(X)
```

### SHAP Explainability

```python
from sklearn.ensemble import IsolationForest
from anomaly_detector.explainability.shap_explainer import SHAPExplainer

model = IsolationForest(contamination=0.05).fit(X)
explainer = SHAPExplainer(model=model, feature_names=prep.feature_names)
explainer.fit(X)
shap_values = explainer.explain(X)

# Global importance
print(explainer.summary_report(shap_values))

# Per-anomaly explanation
print(explainer.top_features(shap_values, idx=0))
```

### Concept Drift Detection

```python
from anomaly_detector.drift.detector import DriftDetector

drift = DriftDetector(alpha=0.05)
drift.fit(X_train)

result = drift.detect(X_new_batch)
if result['drift_detected']:
    print(drift.report(feature_names))
    # trigger_model_retraining()
```

### Real-Time Streaming

```python
from anomaly_detector.streaming.online_detector import OnlineAnomalyDetector

detector = OnlineAnomalyDetector(window_size=250)

for record in live_data_feed:
    x = record.to_numpy()
    score = detector.score_one(x)
    detector.learn_one(x)
    if score > threshold:
        alert(record)
```

### Hyperparameter Optimization

```python
from anomaly_detector.tuning.optimizer import HyperparameterOptimizer

opt = HyperparameterOptimizer(n_trials=50)
best_params = opt.optimize_isolation_forest(X)
print(opt.report())
```

### Benchmark Suite

```python
from anomaly_detector.benchmark.suite import BenchmarkSuite

suite = BenchmarkSuite(contamination=0.05)
result = suite.run(df, exclude_cols=['id'], label_col='is_true_anomaly')
suite.print_report(result)
```

### Active Learning Feedback

```python
from anomaly_detector.active_learning.feedback import ActiveLearningFeedback

al = ActiveLearningFeedback()
al.record_feedback(x_vector, is_true_anomaly=True)   # Analyst confirms
al.record_feedback(x_vector, is_true_anomaly=False)  # Analyst rejects

al.train_classifier()
refined_scores = al.refine_scores(X, base_scores, alpha=0.5)
```

---

## Evaluate All Results

```bash
python evaluate_results.py
```

```bash
# Run the full v2.0 test suite (8/8 improvements)
.\anomoly-kernel\Scripts\python.exe test_improvements.py
```

---

## Algorithm Selection Guide

```
What type of data do you have?
│
├── Tabular (rows of features, no time order)
│   ├── Many features, large dataset        → Isolation Forest
│   ├── Cluster-based, local density        → Local Outlier Factor ← Best F1
│   ├── Quick single-column check           → IQR
│   └── Production, low false positives     → Ensemble
│
├── Time-series (date-indexed, seasonal)
│   └── Cyclic metrics (CPU, traffic)       → Seasonal ESD
│
└── IoT / Sequential (multi-sensor windows)
    └── Non-linear sensor correlations      → Deep Autoencoder (GPU)
```

---

## Performance Results (Synthetic Data — 1,050 rows)

| Algorithm | Precision | Recall | F1-Score | Accuracy |
|:----------|:---------:|:------:|:--------:|:--------:|
| **Local Outlier Factor** | **0.9412** | **0.9600** | **0.9505** | **0.9952** |
| Isolation Forest | 0.6415 | 0.6800 | 0.6602 | 0.9667 |
| Ensemble (IF+LOF+IQR) | 0.4906 | 0.5200 | 0.5049 | 0.9514 |
| IQR | 0.2167 | 0.5200 | 0.3059 | 0.8876 |

> **Auto-recommended**: Local Outlier Factor (F1=0.9505) — output from Benchmark Suite

---

## Dependencies

```
scikit-learn    — Core ML algorithms
torch           — Deep Autoencoder (GPU-accelerated)
shap            — Explainability / feature attribution
streamlit       — Web dashboard UI
optuna          — Bayesian hyperparameter optimization
river           — Streaming ML ecosystem
plotly          — Interactive visualizations
pandas          — Data manipulation
scipy           — KS drift test, statistical tools
numpy           — Numerical computing
matplotlib      — Static plots and charts
```

---

## Documentation

Full documentation is available in the [`doc/`](doc/) folder:

| Document | Description |
|:---------|:------------|
| [`UADP_Feature_Guide.md`](doc/UADP_Feature_Guide.md) | Complete feature reference with code examples |
| [`anomaly_detection_analysis.md`](doc/anomaly_detection_analysis.md) | Algorithm-to-use-case mapping matrix |
| [`algo_isolation_forest.md`](doc/algo_isolation_forest.md) | Isolation Forest — theory & implementation |
| [`algo_local_outlier_factor.md`](doc/algo_local_outlier_factor.md) | LOF — theory & implementation |
| [`algo_interquartile_range.md`](doc/algo_interquartile_range.md) | IQR — theory & implementation |
| [`algo_seasonal_esd.md`](doc/algo_seasonal_esd.md) | Seasonal ESD — theory & implementation |
| [`algo_autoencoder.md`](doc/algo_autoencoder.md) | Deep Autoencoder — architecture & training |
| [`walkthrough.md`](doc/walkthrough.md) | Implementation walkthrough & test results |

---

*UADP — From raw data to explainable, real-time anomaly intelligence.*
