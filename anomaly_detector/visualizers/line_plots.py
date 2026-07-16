import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

def plot_time_series(df: pd.DataFrame, target_col: str, is_anomaly: np.ndarray, 
                     datetime_col: str = None, output_path: str = None, 
                     title: str = "Time-Series Anomaly Detection"):
    """
    Plots a time-series column and shades the background red where anomalies occur.
    """
    plt.rcParams['figure.facecolor'] = '#121212'
    plt.rcParams['axes.facecolor'] = '#1e1e1e'
    plt.rcParams['axes.edgecolor'] = '#333333'
    plt.rcParams['axes.labelcolor'] = '#e0e0e0'
    plt.rcParams['xtick.color'] = '#b0b0b0'
    plt.rcParams['ytick.color'] = '#b0b0b0'
    plt.rcParams['text.color'] = '#e0e0e0'
    plt.rcParams['grid.color'] = '#333333'

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.grid(True, linestyle='--', alpha=0.3)

    # Prepare timeline (x-axis)
    if datetime_col and datetime_col in df.columns:
        x = pd.to_datetime(df[datetime_col])
    else:
        x = np.arange(len(df))

    y = df[target_col].values

    # Plot metric line
    ax.plot(x, y, color='#3498db', linewidth=2, label=target_col)

    # Shade anomaly windows
    anomaly_indices = np.where(is_anomaly)[0]
    
    # Draw vertical spans for anomalies
    if len(anomaly_indices) > 0:
        # Group consecutive anomalies to draw single combined blocks for cleaner look
        in_block = False
        start_idx = None
        
        for i in range(len(df)):
            if is_anomaly[i]:
                if not in_block:
                    in_block = True
                    start_idx = i
            else:
                if in_block:
                    in_block = False
                    # Shade from start_idx to i-1
                    ax.axvspan(x[start_idx], x[i-1], color='#e74c3c', alpha=0.3, label='Anomaly Block' if 'Anomaly Block' not in ax.get_legend_handles_labels()[1] else "")
        # Check if last element was in a block
        if in_block:
            ax.axvspan(x[start_idx], x[len(df)-1], color='#e74c3c', alpha=0.3, label='Anomaly Block' if 'Anomaly Block' not in ax.get_legend_handles_labels()[1] else "")

        # Also scatter point dots on anomalies for highlighting
        ax.scatter(x[anomaly_indices], y[anomaly_indices], color='#e74c3c', s=25, zorder=5, label='Anomaly Point')

    ax.set_title(title, fontsize=14, pad=15)
    ax.set_ylabel("Metric Value")
    ax.set_xlabel("Time" if datetime_col else "Index")
    
    legend = ax.legend(facecolor='#1e1e1e', edgecolor='#333333', loc='upper right')
    for text in legend.get_texts():
        text.set_color('#e0e0e0')

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, facecolor='#121212', edgecolor='none', dpi=300)
        plt.close()
        print(f"Time-series anomaly plot saved to: {output_path}")
    else:
        plt.show()
