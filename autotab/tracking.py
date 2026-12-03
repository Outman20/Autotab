import mlflow
import pandas as pd


def log_ranking(ranking: pd.DataFrame, data_path: str,
                experiment: str = 'autotab') -> None:
    """Log each model of a comparison ranking as an MLflow run."""
    mlflow.set_experiment(experiment)
    for _, row in ranking.iterrows():
        with mlflow.start_run(run_name=row['model']):
            mlflow.log_param('model', row['model'])
            mlflow.log_param('data', data_path)
            for metric in ranking.columns.drop('model'):
                mlflow.log_metric(metric, row[metric])