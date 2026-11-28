import pandas as pd
import pytest

from autotab.profiling import detect_column_types, detect_problem_type

@pytest.fixture
def sample_df():
    return pd.DataFrame({
        "price": [10.5, 20.1, 15.3, 8.9, 30.2, 12.0, 25.5, 18.7, 9.9, 22.2, 14.4],
        "paid": [0, 1, 1, 0, 1, 0, 1, 1, 0, 1, 0],
        "date": ["2024-01-01"] * 11,
    })

def test_detect_column_types_returns_all_columns(sample_df):
    # Regression test for bug #1: only the last columnn was returned
    types = detect_column_types(sample_df)
    assert set (types) == {"price", "paid", "date"}

def test_detect_column_types_values(sample_df):
    types = detect_column_types(sample_df)
    assert types["price"] == "numeric"
    assert types["paid"] == "categorical"
    assert types["date"] == "datetime"

def test_detect_problem_type(sample_df):
    assert detect_problem_type(sample_df, "price") == "regression"
    assert detect_problem_type(sample_df, "paid") == "classification"

def test_detect_problem_type_missing_target(sample_df):
    with pytest.raises(ValueError):
        detect_problem_type(sample_df, "does_not_exist")