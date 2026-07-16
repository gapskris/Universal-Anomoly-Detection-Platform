import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

def plot_scatter(df: pd.DataFrame, X_scaled: np.ndarray, is_anomaly: np.ndarray, 
                 scores: np.ndarray, output_path: str = None, 
                 title: str = "Anomaly Detection Results"):
    """
    Plots tabular anomalies in 2D using PCA if needed.
    """
    plt.rcParams['figure.facecolor'] = '#121212'
    plt.rcParams['axes.facecolor'] = '#1e1e1e'
    plt.rcParams['axes.edgecolor'] = '#333333'
    plt.rcParams['axes.labelcolor'] = '#e0e0e0'
    plt.rcParams['xtick.color'] = '#b0b0b0'
    plt.rcParams['ytick.color'] = '#b0b0b0'
    plt.rcParams['text.color'] = '#e0e0e0'
    plt.rcParams['grid.color'] = '#333333'
    
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.grid(True, linestyle='--', alpha=0.5)

    n_features = X_scaled.shape[1]

    if n_features == 1:
        normal_idx = np.where(~is_anomaly)[0]
        anomaly_idx = np.where(is_anomaly)[0]
        ax.scatter(normal_idx, X_scaled[normal_idx, 0], c='#3498db', alpha=0.6, label='Normal', s=40)
        ax.scatter(anomaly_idx, X_scaled[anomaly_idx, 0], c='#e74c3c', alpha=0.9, label='Anomaly', s=80, edgecolors='white', linewidths=1.5)
        ax.set_xlabel("Data Index")
        ax.set_ylabel("Feature Value (Scaled)")
    elif n_features == 2:
        normal_mask = ~is_anomaly
        anomaly_mask = is_anomaly
        ax.scatter(X_scaled[normal_mask, 0], X_scaled[normal_mask, 1], c='#3498db', alpha=0.6, label='Normal', s=40)
        
        score_min, score_max = scores.min(), scores.max()
        sizes = 50 + 200 * (scores[anomaly_mask] - score_min) / (score_max - score_min) if score_max > score_min else 100
        ax.scatter(X_scaled[anomaly_mask, 0], X_scaled[anomaly_mask, 1], c='#e74c3c', alpha=0.9, label='Anomaly', s=sizes, edgecolors='white', linewidths=1.5)
        
        ax.set_xlabel("Feature 1 (Scaled)")
        ax.set_ylabel("Feature 2 (Scaled)")
    else:
        pca = PCA(n_components=2, random_state=42)
        X_pca = pca.fit_transform(X_scaled)
        
        normal_mask = ~is_anomaly
        anomaly_mask = is_anomaly
        ax.scatter(X_pca[normal_mask, 0], X_pca[normal_mask, 1], c='#3498db', alpha=0.6, label='Normal', s=40)
        
        score_min, score_max = scores.min(), scores.max()
        sizes = 50 + 200 * (scores[anomaly_mask] - score_min) / (score_max - score_min) if score_max > score_min else 100
        ax.scatter(X_pca[anomaly_mask, 0], X_pca[anomaly_mask, 1], c='#e74c3c', alpha=0.9, label='Anomaly', s=sizes, edgecolors='white', linewidths=1.5)
        
        var_exp = pca.explained_variance_ratio_ * 100
        ax.set_xlabel(f"PC1 (Explained Var: {var_exp[0]:.1f}%)")
        ax.set_ylabel(f"PC2 (Explained Var: {var_exp[1]:.1f}%)")
        ax.set_title(f"{title} (PCA Projection)", fontsize=14, pad=15)

    if n_features <= 2:
        ax.set_title(title, fontsize=14, pad=15)
        
    legend = ax.legend(facecolor='#1e1e1e', edgecolor='#333333', loc='upper right')
    for text in legend.get_texts():
        text.set_color('#e0e0e0')

    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, facecolor='#121212', edgecolor='none', dpi=300)
        plt.close()
        print(f"Scatter plot saved to: {output_path}")
    else:
        plt.show()
