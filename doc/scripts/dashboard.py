"""
UADP Web Dashboard — Streamlit Application v2.0
================================================
Now includes Expert ML Features:
  - EVT Dynamic Thresholding toggle
  - Autoencoder Feature Attribution (AE Explainability)
  - Time-Decay Streaming mode
  - NLP Text Log Analysis
  - Multivariate TS Correlation panel

Run with:  streamlit run dashboard.py
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.decomposition import PCA
import io, sys, os

# ─── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="UADP · Universal Anomaly Detection Platform",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── Custom Dark CSS ──────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    .main { background: #0e1117; }
    .stMetric { background: #1a1d27; border-radius: 12px; padding: 16px; border: 1px solid #2d3748; }
    .stSidebar { background: #161b22; }
    div[data-testid="metric-container"] { background: #1a1d27; border-radius: 10px; padding: 12px; border: 1px solid #30363d; }
    .anomaly-badge { background: #e74c3c22; border: 1px solid #e74c3c; border-radius: 8px; padding: 4px 12px; color: #e74c3c; font-weight: 600; }
    .normal-badge  { background: #2ecc7122; border: 1px solid #2ecc71; border-radius: 8px; padding: 4px 12px; color: #2ecc71; font-weight: 600; }
    .expert-badge  { background: #9b59b622; border: 1px solid #9b59b6; border-radius: 8px; padding: 4px 12px; color: #9b59b6; font-weight: 600; }
    .feature-card  { background: #1a1d27; border-radius: 10px; padding: 16px; border: 1px solid #30363d; margin-bottom: 8px; }
</style>
""", unsafe_allow_html=True)

# ─── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🔍 UADP Settings")
    st.markdown("---")

    uploaded = st.file_uploader("📂 Upload CSV Dataset", type=["csv"])

    algorithm = st.selectbox("🤖 Algorithm", [
        "isolation_forest", "local_outlier_factor", "iqr",
        "ensemble", "seasonal_esd", "autoencoder"
    ])

    pipeline = st.selectbox("🔀 Pipeline", ["auto", "tabular", "time_series", "sequential", "multivariate_ts"])

    contamination = st.slider("⚗️ Contamination (expected outlier %)",
                               min_value=0.01, max_value=0.30,
                               value=0.05, step=0.01,
                               format="%.2f")

    st.markdown("---")
    st.markdown("**🔬 Expert ML Features**")

    use_evt = st.checkbox("📊 EVT Dynamic Thresholding", value=False,
                          help="Replace static contamination threshold with statistically-proven EVT Peak-Over-Threshold")
    if use_evt:
        evt_far = st.slider("Target False Alarm Rate", min_value=0.001, max_value=0.05,
                             value=0.01, step=0.001, format="%.3f")
        evt_quantile = st.slider("POT Quantile (tail start)", min_value=0.80, max_value=0.99,
                                  value=0.90, step=0.01, format="%.2f")

    use_ae_explain = st.checkbox("🔬 AE Feature Attribution", value=False,
                                  help="Show per-sensor/feature contribution to anomalies (Autoencoder only)")

    use_streaming = st.checkbox("⚡ Time-Decay Streaming Mode", value=False,
                                 help="Process data as a real-time stream with exponential time-decay weighting")
    if use_streaming:
        decay_factor = st.slider("Decay Factor (α)", min_value=0.85, max_value=0.999,
                                  value=0.97, step=0.005, format="%.3f")

    st.markdown("---")
    st.markdown("**Advanced Options**")
    label_col = st.text_input("🏷️ Ground Truth Label Column (optional)", value="")
    exclude_input = st.text_area("🚫 Exclude Columns (comma separated)", value="")

    run_btn = st.button("🚀 Run Detection", use_container_width=True, type="primary")

# ─── Main Area ────────────────────────────────────────────────────────────────
st.markdown("# 🔍 Universal Anomaly Detection Platform")
st.markdown("*Drag-and-drop your dataset, configure your model, and explore results instantly.*")

# Expert Feature Badges
feat_cols = st.columns(5)
badge_style = lambda color, text: f'<span style="background:{color}22;border:1px solid {color};border-radius:6px;padding:3px 10px;color:{color};font-size:12px;font-weight:600;">{text}</span>'
with feat_cols[0]: st.markdown(badge_style("#3498db", "5 Algorithms"), unsafe_allow_html=True)
with feat_cols[1]: st.markdown(badge_style("#9b59b6", "EVT Thresholding"), unsafe_allow_html=True)
with feat_cols[2]: st.markdown(badge_style("#e67e22", "AE Explainability"), unsafe_allow_html=True)
with feat_cols[3]: st.markdown(badge_style("#27ae60", "NLP Text Logs"), unsafe_allow_html=True)
with feat_cols[4]: st.markdown(badge_style("#e74c3c", "Multivariate TS"), unsafe_allow_html=True)

st.markdown("---")

if uploaded is None:
    st.info("👈 Upload a CSV dataset in the sidebar to get started.")
    with st.expander("💡 Don't have a dataset? Generate one using:"):
        st.code("python generate_test_data.py", language="bash")
        st.caption("This generates `synthetic_data.csv`, `server_metrics.csv`, and `engine_sensors.csv`")
    with st.expander("🔬 Expert ML Feature Showcase"):
        tab_exp1, tab_exp2, tab_exp3, tab_exp4, tab_exp5 = st.tabs([
            "AE Explainer", "EVT Threshold", "EWM Streaming", "NLP Logs", "Multivariate TS"
        ])
        with tab_exp1:
            st.markdown("### Autoencoder Feature Attribution")
            st.markdown("**Per-sensor reconstruction loss decomposition** tells you *why* the anomaly was flagged:")
            st.code("""
temperature   |  72.3% |  HIGH  (val=14.98, norm=-0.02)
vibration     |   9.4% |  LOW   (val=-0.12, norm=0.00)
pressure      |   8.1% |  HIGH  (val=0.12, norm=0.00)
            """)
        with tab_exp2:
            st.markdown("### EVT Peak-Over-Threshold")
            st.markdown("Fits a **Generalized Pareto Distribution** to the tail of anomaly scores:")
            st.latex(r"T = t + \frac{\sigma}{\xi}\left[\left(\frac{\alpha \cdot n}{n_t}\right)^{-\xi} - 1\right]")
        with tab_exp3:
            st.markdown("### Exponential Time-Decay Streaming")
            st.markdown("EWM baseline adapts to slow drift — giving higher weight to recent records:")
            st.latex(r"w_t = \alpha^{n-t}, \quad \alpha \in (0,1)")
        with tab_exp4:
            st.markdown("### NLP Text Log Detection")
            st.markdown("Converts raw syslog/auth/firewall text to features: **TF-IDF LSA** + **8 security rule signals**")
        with tab_exp5:
            st.markdown("### Multivariate Correlation Features")
            st.markdown("Frobenius norm of correlation matrix deviation detects **silent anomalies** invisible to univariate models:")
            st.latex(r"\|C_{\text{window}} - C_{\text{reference}}\|_F")
    st.stop()

# Load data
df = pd.read_csv(uploaded)
st.success(f"✅ Loaded dataset: **{uploaded.name}** — {df.shape[0]:,} rows × {df.shape[1]} columns")

with st.expander("📊 Preview Raw Data", expanded=False):
    st.dataframe(df.head(50), use_container_width=True)

if not run_btn:
    st.info("Configure settings in the sidebar and click **Run Detection**.")
    st.stop()

# Parse excluded columns
exclude_cols = [c.strip() for c in exclude_input.split(",") if c.strip()]
if label_col.strip():
    exclude_cols.append(label_col.strip())

# ─── Run Pipeline ─────────────────────────────────────────────────────────────

# ── Streaming Mode ─────────────────────────────────────────────────────
if use_streaming:
    with st.spinner("Running Time-Decay Streaming pipeline..."):
        try:
            sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
            from anomaly_detector.streaming.online_detector import OnlineAnomalyDetector

            stream_det = OnlineAnomalyDetector(decay_factor=decay_factor, warm_up=20)
            result_df = stream_det.process_stream(df, exclude_cols=exclude_cols)
            result_df = result_df.rename(columns={
                'stream_is_anomaly': 'is_anomaly',
                'stream_anomaly_score': 'anomaly_score'
            })
            is_anomaly = result_df['is_anomaly'].values
            scores = result_df['anomaly_score'].values
            st.success("✅ Streaming detection complete!")

            # Show threshold adaptation chart
            st.markdown("### ⚡ Adaptive EWM Threshold Over Time")
            fig_stream = go.Figure()
            fig_stream.add_trace(go.Scatter(y=result_df['anomaly_score'],
                                             name='Anomaly Score', line=dict(color='#3498db')))
            if 'stream_z_threshold' in result_df.columns:
                fig_stream.add_trace(go.Scatter(y=result_df['stream_z_threshold'],
                                                 name='Adaptive Threshold', line=dict(color='#e74c3c', dash='dash')))
            fig_stream.update_layout(template='plotly_dark', height=350,
                                      paper_bgcolor='#0e1117', plot_bgcolor='#0e1117',
                                      title="EWM Anomaly Score & Adaptive Threshold")
            st.plotly_chart(fig_stream, use_container_width=True)

        except Exception as e:
            st.error(f"❌ Streaming Error: {e}")
            import traceback; st.code(traceback.format_exc())
            st.stop()

# ── Multivariate TS Mode ──────────────────────────────────────────────
elif pipeline == 'multivariate_ts':
    with st.spinner("Running Multivariate Time-Series Correlation pipeline..."):
        try:
            sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
            from anomaly_detector.preprocessors.multivariate_ts_preprocessor import MultivariateTimeSeriesPreprocessor
            from anomaly_detector.models.tabular_models import IsolationForestDetector

            prep = MultivariateTimeSeriesPreprocessor(window_size=30, step_size=5)
            X = prep.fit_transform(df, exclude_cols=exclude_cols)
            det = IsolationForestDetector(contamination=contamination)
            det.fit(X)
            is_anom_win, win_scores = det.predict(X)

            # Map windows back to rows (use last row of each window)
            n = len(df)
            is_anomaly = np.zeros(n, dtype=bool)
            scores = np.zeros(n)
            for i, (a, s) in enumerate(zip(is_anom_win, win_scores)):
                row_idx = min(i * 5 + 29, n - 1)
                is_anomaly[row_idx] = a
                scores[row_idx] = s

            result_df = df.copy()
            result_df['is_anomaly'] = is_anomaly
            result_df['anomaly_score'] = scores
            st.success("✅ Multivariate TS detection complete!")

            # Show correlation report
            st.markdown("### 📡 Reference Correlation Matrix")
            st.code(prep.correlation_report())

        except Exception as e:
            st.error(f"❌ Multivariate TS Error: {e}")
            import traceback; st.code(traceback.format_exc())
            st.stop()

# ── Standard Pipeline ─────────────────────────────────────────────────
else:
    with st.spinner(f"Running `{algorithm}` pipeline…"):
        try:
            sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
            from anomaly_detector.preprocessors import TabularPreprocessor, TimeSeriesPreprocessor, SequentialPreprocessor
            from anomaly_detector.models import get_detector
            from anomaly_detector.models.ensemble import EnsembleDetector

            pipe = pipeline
            if pipe == 'auto':
                if algorithm in ['autoencoder', 'ae']:
                    pipe = 'sequential'
                elif algorithm in ['seasonal_esd', 'sesd', 'esd']:
                    pipe = 'time_series'
                else:
                    pipe = 'tabular'

            result_df = df.copy()
            X = None
            det = None

            if pipe == 'tabular':
                prep = TabularPreprocessor()
                X = prep.fit_transform(df, exclude_cols)
                det = EnsembleDetector(contamination=contamination) if algorithm == 'ensemble' \
                      else get_detector(algorithm, contamination=contamination)
                det.fit(X)
                is_anomaly, scores = det.predict(X)

            elif pipe == 'time_series':
                numeric_cols = [c for c in df.columns
                                if c not in exclude_cols and pd.api.types.is_numeric_dtype(df[c])]
                target = numeric_cols[0] if numeric_cols else None
                prep = TimeSeriesPreprocessor(target_col=target, period=24)
                X = prep.fit_transform(df, exclude_cols)
                det = get_detector(algorithm, contamination=contamination)
                det.fit(X)
                is_anomaly, scores = det.predict(X)

            elif pipe == 'sequential':
                prep = SequentialPreprocessor(window_size=10)
                X_windows = prep.fit_transform(df, exclude_cols)
                det = get_detector(algorithm, contamination=contamination, epochs=20)
                det.fit(X_windows)
                is_anomaly_win, score_win = det.predict(X_windows)
                n = len(df)
                is_anomaly = np.zeros(n, dtype=bool)
                scores = np.zeros(n)
                is_anomaly[9:] = is_anomaly_win
                scores[9:] = score_win
                X = X_windows.reshape(len(X_windows), -1)

            result_df['is_anomaly']    = is_anomaly
            result_df['anomaly_score'] = scores
            st.success("✅ Detection complete!")

        except Exception as e:
            st.error(f"❌ Error: {str(e)}")
            import traceback
            st.code(traceback.format_exc())
            st.stop()

# ─── Apply EVT Dynamic Thresholding (post-processing) ────────────────────────
if use_evt and 'anomaly_score' in result_df.columns:
    try:
        from anomaly_detector.tuning.evt_threshold import EVTThreshold
        evt = EVTThreshold(pot_quantile=evt_quantile, false_alarm_rate=evt_far)
        evt.fit(result_df['anomaly_score'].values)
        result_df['is_anomaly'] = evt.predict(result_df['anomaly_score'].values)
        is_anomaly = result_df['is_anomaly'].values

        st.info(f"📊 **EVT Dynamic Threshold Applied** — "
                f"Threshold: `{evt.dynamic_threshold:.4f}` | "
                f"ξ={evt.gpd_shape:.3f} | σ={evt.gpd_scale:.3f} | "
                f"FAR target: {evt_far:.1%}")
    except Exception as e:
        st.warning(f"EVT thresholding failed: {e}")

# ─── KPI Cards ────────────────────────────────────────────────────────────────
n_total    = len(result_df)
n_anomaly  = int(result_df['is_anomaly'].sum())
n_normal   = n_total - n_anomaly
pct        = n_anomaly / n_total * 100

col1, col2, col3, col4 = st.columns(4)
col1.metric("📦 Total Records",   f"{n_total:,}")
col2.metric("🔴 Anomalies Found", f"{n_anomaly:,}",  delta=f"{pct:.2f}%")
col3.metric("🟢 Normal Records",  f"{n_normal:,}")
col4.metric("🎯 Algorithm",       algorithm.replace("_", " ").title())

st.markdown("---")

# ─── Ground Truth Metrics ─────────────────────────────────────────────────────
if label_col.strip() and label_col.strip() in df.columns:
    from sklearn.metrics import precision_recall_fscore_support, accuracy_score
    y_true = df[label_col.strip()].astype(bool).values
    p, r, f1, _ = precision_recall_fscore_support(y_true, result_df['is_anomaly'].values,
                                                    average='binary', zero_division=0)
    acc = accuracy_score(y_true, result_df['is_anomaly'].values)

    st.markdown("### 📐 Performance Metrics (vs Ground Truth)")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Precision", f"{p:.4f}")
    m2.metric("Recall",    f"{r:.4f}")
    m3.metric("F1-Score",  f"{f1:.4f}")
    m4.metric("Accuracy",  f"{acc:.4f}")
    st.markdown("---")

# ─── Visualizations ───────────────────────────────────────────────────────────
st.markdown("### 📈 Anomaly Detection Results")

# Build tab list dynamically
tab_labels = ["📉 Scatter / PCA", "📊 Score Distribution", "🗃️ Results Table"]
if use_ae_explain and algorithm in ['autoencoder', 'ae']:
    tab_labels.append("🔬 AE Feature Attribution")
if use_evt:
    tab_labels.append("📊 EVT Calibration")
if pipeline == 'multivariate_ts':
    tab_labels.append("📡 Correlation Matrix")

tabs = st.tabs(tab_labels)

with tabs[0]:
    numeric_cols = result_df.select_dtypes(include=[np.number]).columns.tolist()
    feature_cols = [c for c in numeric_cols if c not in ['is_anomaly', 'anomaly_score',
                                                          'stream_z_threshold']]
    if len(feature_cols) >= 2:
        pca = PCA(n_components=2)
        X_vis = result_df[feature_cols].fillna(0).values
        X_pca = pca.fit_transform(X_vis)
        var = pca.explained_variance_ratio_ * 100
        vis_df = pd.DataFrame({
            'PC1': X_pca[:, 0], 'PC2': X_pca[:, 1],
            'Anomaly': result_df['is_anomaly'].map({True: 'Anomaly', False: 'Normal'}),
            'Score':   result_df['anomaly_score'].abs()
        })
        fig = px.scatter(
            vis_df, x='PC1', y='PC2', color='Anomaly',
            size='Score', size_max=20,
            color_discrete_map={'Anomaly': '#e74c3c', 'Normal': '#3498db'},
            labels={'PC1': f'PC1 ({var[0]:.1f}%)', 'PC2': f'PC2 ({var[1]:.1f}%)'},
            title=f'PCA Projection — Anomaly Scatter ({algorithm})',
            template='plotly_dark', opacity=0.75
        )
        fig.update_layout(height=500, paper_bgcolor='#0e1117', plot_bgcolor='#0e1117')
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning("Not enough numeric features for a 2D scatter plot.")

with tabs[1]:
    score_df = pd.DataFrame({
        'Anomaly Score': result_df['anomaly_score'],
        'Category': result_df['is_anomaly'].map({True: 'Anomaly', False: 'Normal'})
    })
    fig2 = px.histogram(
        score_df, x='Anomaly Score', color='Category', nbins=80,
        color_discrete_map={'Anomaly': '#e74c3c', 'Normal': '#3498db'},
        barmode='overlay', template='plotly_dark', opacity=0.75,
        title='Anomaly Score Distribution'
    )
    if use_evt and 'evt' in dir():
        fig2.add_vline(x=evt.dynamic_threshold, line_dash="dash",
                       line_color="#f39c12", annotation_text="EVT Threshold")
    fig2.update_layout(height=400, paper_bgcolor='#0e1117', plot_bgcolor='#0e1117')
    st.plotly_chart(fig2, use_container_width=True)

with tabs[2]:
    anomaly_rows = result_df[result_df['is_anomaly']].sort_values('anomaly_score', ascending=False)
    st.markdown(f"**{len(anomaly_rows)} anomalous records** (sorted by score):")
    st.dataframe(anomaly_rows.head(200), use_container_width=True)

# AE Explainability Tab
tab_idx = 3
if use_ae_explain and algorithm in ['autoencoder', 'ae'] and len(tabs) > tab_idx:
    with tabs[tab_idx]:
        st.markdown("### 🔬 Autoencoder Feature Attribution")
        st.markdown("Per-feature reconstruction loss contribution for anomalous windows.")
        try:
            from anomaly_detector.preprocessors import SequentialPreprocessor
            from anomaly_detector.models.seq_models import AutoencoderDetector
            from anomaly_detector.explainability.ae_explainer import AutoencoderExplainer

            prep_ae = SequentialPreprocessor(window_size=10)
            X_ae = prep_ae.fit_transform(df, exclude_cols)
            det_ae = AutoencoderDetector(contamination=contamination, epochs=15)
            det_ae.fit(X_ae)
            is_anom_ae, scores_ae = det_ae.predict(X_ae)

            feat_names = [c for c in df.select_dtypes(include=[np.number]).columns
                          if c not in exclude_cols]

            explainer = AutoencoderExplainer(det_ae, feature_names=feat_names)
            attributions = explainer.explain(X_ae)
            global_df = explainer.global_summary(attributions)

            st.markdown("#### Global Feature Importance (avg % reconstruction loss)")
            fig_attr = px.bar(global_df, x='mean_contribution_%', y='feature',
                               orientation='h', error_x='std_contribution_%',
                               color='mean_contribution_%',
                               color_continuous_scale='Viridis',
                               template='plotly_dark',
                               title="Mean Feature Attribution Across All Anomalous Windows")
            fig_attr.update_layout(height=400, paper_bgcolor='#0e1117', plot_bgcolor='#0e1117',
                                    yaxis={'categoryorder': 'total ascending'})
            st.plotly_chart(fig_attr, use_container_width=True)

            anomaly_idxs = np.where(is_anom_ae)[0]
            if len(anomaly_idxs) > 0:
                sel_idx = st.selectbox("Select Anomaly Window to Explain",
                                        options=anomaly_idxs.tolist()[:20])
                top_df = explainer.top_features(attributions, X_ae, sample_idx=sel_idx, top_n=10)
                st.dataframe(top_df, use_container_width=True)
        except Exception as e:
            st.warning(f"AE Explainability requires Autoencoder pipeline: {e}")
        tab_idx += 1

# EVT Calibration Tab
if use_evt and len(tabs) > tab_idx:
    with tabs[tab_idx]:
        st.markdown("### 📊 EVT Peak-Over-Threshold Calibration")
        try:
            col_a, col_b = st.columns(2)
            with col_a:
                st.metric("GPD Shape (ξ)", f"{evt.gpd_shape:.4f}" if evt.gpd_shape else "N/A")
                st.metric("GPD Scale (σ)", f"{evt.gpd_scale:.4f}" if evt.gpd_scale else "N/A")
                st.metric("Tail Threshold (t)", f"{evt.tail_threshold:.4f}")
            with col_b:
                st.metric("Dynamic Alert Threshold", f"{evt.dynamic_threshold:.4f}")
                st.metric("Tail Samples", f"{evt.n_tail}")
                st.metric("Fallback Used", "Yes" if evt._fallback_used else "No")
            st.code(evt.report())
        except Exception as e:
            st.warning(f"EVT tab error: {e}")
        tab_idx += 1

# Multivariate TS Correlation Tab
if pipeline == 'multivariate_ts' and len(tabs) > tab_idx:
    with tabs[tab_idx]:
        st.markdown("### 📡 Multivariate Correlation Matrix")
        try:
            st.code(prep.correlation_report())
            feat_df = pd.DataFrame(X, columns=prep.feature_names[:X.shape[1]])
            if 'corr_frobenius_norm' in feat_df.columns:
                fig_frob = px.line(feat_df['corr_frobenius_norm'].reset_index(),
                                    x='index', y='corr_frobenius_norm',
                                    template='plotly_dark',
                                    title="Frobenius Norm of Correlation Deviation Over Time")
                fig_frob.update_layout(height=350, paper_bgcolor='#0e1117', plot_bgcolor='#0e1117')
                st.plotly_chart(fig_frob, use_container_width=True)
        except Exception as e:
            st.warning(f"Correlation tab error: {e}")

# ─── Download Results ─────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("### 💾 Download Results")
csv_buffer = io.StringIO()
result_df.to_csv(csv_buffer, index=False)
st.download_button(
    label="📥 Download CSV with Anomaly Labels",
    data=csv_buffer.getvalue(),
    file_name=f"uadp_results_{algorithm}.csv",
    mime="text/csv",
    use_container_width=True
)
