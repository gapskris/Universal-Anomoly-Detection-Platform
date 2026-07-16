import click
import os
import sys
from anomaly_detector.core import AnomalyDetectionPipeline

@click.group()
def cli():
    """
    UADP - Universal Anomaly Detection Platform CLI tool.
    """
    pass

@cli.command()
@click.option('--input', '-i', type=click.Path(exists=True), required=True, 
              help='Path to the input CSV dataset.')
@click.option('--output', '-o', type=click.Path(), default=None, 
              help='Path to save the output CSV with results.')
@click.option('--algorithm', '-a', type=click.Choice([
                  'isolation_forest', 'local_outlier_factor', 'iqr', 
                  'seasonal_esd', 'autoencoder'
              ]), default='isolation_forest', help='Anomaly detection algorithm to use.')
@click.option('--pipeline', '-p', type=click.Choice(['auto', 'tabular', 'time_series', 'sequential']),
              default='auto', help='Pipeline type to route the data.')
@click.option('--contamination', '-c', type=float, default=0.05, 
              help='Expected proportion of outliers in the data (for ML models).')
@click.option('--exclude', '-e', multiple=True, type=str, 
              help='Columns to exclude from model training (e.g., ID or labels).')
@click.option('--datetime-col', '-dt', type=str, default=None,
              help='Datetime column name (Time Series pipeline only).')
@click.option('--target-col', '-t', type=str, default=None,
              help='Target metric column (Time Series pipeline only).')
@click.option('--window-size', '-w', type=int, default=10,
              help='Lookback window size (Sequential pipeline only).')
@click.option('--period', '-per', type=int, default=24,
              help='Seasonality period for decomposition (Time Series pipeline only).')
@click.option('--visualize', '-v', type=click.Path(), default=None, 
              help='Path to save the visualization plot.')
@click.option('--factor', '-f', type=float, default=1.5, 
              help='IQR factor (IQR model only).')
@click.option('--epochs', '-ep', type=int, default=30,
              help='Number of training epochs (Autoencoder only).')
@click.option('--lr', type=float, default=0.001,
              help='Learning rate (Autoencoder only).')
@click.option('--bottleneck', type=int, default=8,
              help='Bottleneck dimension (Autoencoder only).')
def detect(input, output, algorithm, pipeline, contamination, exclude, datetime_col, 
           target_col, window_size, period, visualize, factor, epochs, lr, bottleneck):
    """
    Run the UADP anomaly detection pipeline.
    """
    click.echo(f"=== Starting UADP Anomaly Detection ===")
    click.echo(f"Algorithm:      {algorithm}")
    click.echo(f"Pipeline:       {pipeline}")
    click.echo(f"Contamination:  {contamination}")
    
    try:
        # Construct pipeline
        pipe = AnomalyDetectionPipeline(
            algorithm_name=algorithm,
            pipeline_type=pipeline,
            contamination=contamination,
            exclude_cols=list(exclude),
            datetime_col=datetime_col,
            target_col=target_col,
            window_size=window_size,
            period=period,
            factor=factor,
            epochs=epochs,
            lr=lr,
            bottleneck_dim=bottleneck
        )
        
        # Run pipeline
        pipe.run(
            input_path=input,
            output_path=output,
            visualize_path=visualize
        )
        
        click.echo(f"=== UADP Anomaly Detection Completed ===")
        
    except Exception as e:
        click.echo(f"Error running pipeline: {str(e)}", err=True)
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == '__main__':
    cli()
