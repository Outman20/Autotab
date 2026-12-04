import numpy as np
import pandas as pd
import shap
from scipy import sparse
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.pipeline import Pipeline

from autotab.preprocessing import build_preprocessor
from autotab.profiling import detect_problem_type

def feature_importance(df: pd.DataFrame, target: str) -> pd.DataFrame:
    """Return the mean absolute SHAP value of each feature, sorted."""
    df = df.dropna(subset=[target])
    problem_type = detect_problem_type(df, target)
    X = df.drop(columns=[target])
    y = df[target]

    if problem_type == "classification":
        model = RandomForestClassifier(random_state=42)
    else:
        model = RandomForestRegressor(random_state=42)

    pipeline = Pipeline([
        ('preprocessor', build_preprocessor(df, target)),
        ('model', model),
    ])
    pipeline.fit(X, y)

    X_transformed = pipeline.named_steps['preprocessor'].transform(X)
    if sparse.issparse(X_transformed):
        X_transformed = X_transformed.toarray()
    names = pipeline.named_steps['preprocessor'].get_feature_names_out()
    explainer  = shap.Explainer(pipeline.named_steps['model'])
    values = explainer(X_transformed).values
    if values.ndim == 3:
        values = np.abs(values).mean(axis=2)

    importance = np.abs(values).mean(axis=0)
    return (pd.DataFrame({'feature': names, 'importance': importance}).sort_values('importance', ascending=False).reset_index(drop=True))

