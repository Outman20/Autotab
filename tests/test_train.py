import pandas as pd
import pytest

from autotab.preprocessing import build_preprocessor
from autotab.train import train_baseline

@pytest.fixture
def taxi_df():
    return pd.DataFrame({
        "distance": [1.2, 3.5, 2.1, 8.0, 5.5, 0.9, 4.4, 6.1, 2.8, 7.3,
                     3.3, 1.8, 6.6, 2.4, 5.0, 7.9, 0.5, 4.1, 3.9, 6.8],
        "passengers": [1, 2, 1, 3, 1, 2, 1, 1, 2, 3, 1, 2, 1, 1, 3, 2, 1, 2, 1, 3],
        "fare": [5, 12, 8, 25, 18, 4, 15, 20, 10, 23, 11, 7, 21, 9, 17, 26, 3, 14, 13, 22],
        "tip": [0, 1, 0, 1, 1, 0, 1, 1, 0, 1, 0, 0, 1, 0, 1, 1, 0, 1, 0, 1],
    })

def test_preprocessor_output_shape(taxi_df):
    pre = build_preprocessor(taxi_df, "fare")
    X = pre.fit_transform(taxi_df.drop(columns=["fare"]))
    assert X.shape[0] == len(taxi_df)

def test_train_regression(taxi_df):
    pipeline, metrics = train_baseline(taxi_df.drop(columns=["tip"]),
"fare")
    assert metrics["problem_type"] == "regression"
    assert metrics["mae"] >= 0

def test_train_classification(taxi_df):
    pipeline, metrics = train_baseline(taxi_df, "tip")
    assert metrics["problem_type"] == "classification"
    assert 0 <= metrics["accuracy"] <= 1

def test_trained_pipeline_can_predcit(taxi_df):
    pipeline, _ = train_baseline(taxi_df.drop(columns=["tip"]), "fare")
    predictions = pipeline.predict(taxi_df.drop(columns=["fare", "tip"]))
    assert len(predictions) == len(taxi_df)

def test_train_baseline_drops_rows_with_missing_target():
    n = 20
    df = pd.DataFrame({
        "distance": [float(i) for i in range(n)],
        "fare": [2.0 * i + 5 for i in range(n)],
    })
    df.loc[3, "fare"] = None   # hueco en el target
    pipeline, metrics = train_baseline(df, "fare")
    assert "mae" in metrics