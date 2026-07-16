import pandas as pd
from sklearn.metrics import precision_recall_fscore_support, accuracy_score

def evaluate(pipeline_name, algo_name, file_path):
    try:
        df = pd.read_csv(file_path)
        y_true = df['is_true_anomaly'].astype(bool)
        y_pred = df['is_anomaly'].astype(bool)
        
        precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='binary', zero_division=0)
        acc = accuracy_score(y_true, y_pred)
        
        print(f"| {pipeline_name:<15} | {algo_name:<20} | {precision:.4f} | {recall:.4f} | {f1:.4f} | {acc:.4f} |")
    except Exception as e:
        print(f"Error evaluating {pipeline_name} ({algo_name}): {str(e)}")

if __name__ == '__main__':
    print("\n=== UADP Unified Performance Evaluation ===\n")
    print("| Pipeline        | Algorithm            | Precision | Recall   | F1-Score | Accuracy |")
    print("|-----------------|----------------------|-----------|----------|----------|----------|")
    evaluate("Tabular", "Isolation Forest", "output_if.csv")
    evaluate("Time-Series", "Seasonal ESD", "output_sesd.csv")
    evaluate("Sequential (IoT)", "Autoencoder (DL)", "output_ae.csv")
    print()
