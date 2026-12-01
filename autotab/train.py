import pandas as pd
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.metrics import accuracy_score, mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from autotab.preprocessing import build_preprocessor
from autotab.profiling import detect_problem_type

def train_baseline(df: pd.DataFrame, target: str, test_size: float = 0.2):
    """Train a baseline model and return (pipeline, metrics)."""
    df = df.dropna(subset=[target])
    problem_type = detect_problem_type(df, target)

    X = df.drop(columns=[target])
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    if problem_type == 'classification':
        model = LogisticRegression(max_iter=1000)
    else:
        model = LinearRegression()

    pipeline = Pipeline([
        ('preprocessor', build_preprocessor(df, target)),
        ('model', model)
    ])
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    if problem_type == 'classification':
        metrics = {'accuracy': accuracy_score(y_test, y_pred)}
    else:
        metrics = {'mae': mean_absolute_error(y_test, y_pred)}

    metrics["problem_type"] = problem_type
    return pipeline, metrics