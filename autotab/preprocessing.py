import pandas as pd 
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from autotab.profiling import detect_column_types

def build_preprocessor(df: pd.DataFrame, target: str) -> ColumnTransformer:
    """Build a ColumnTransformer addapted to the colummn types of df."""
    column_types = detect_column_types(df.drop(columns=[target]))

    numeric_cols = [c for c, t in column_types.items() if t == 'numeric']
    categorical_cols = [c for c, t in column_types.items() if t == 'categorical']

    numeric_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='mean')),
        ('scaler', StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OneHotEncoder(handle_unknown='ignore'))
    ])

    return ColumnTransformer([
        ('numeric', numeric_pipeline, numeric_cols),
        ('categorical', categorical_pipeline, categorical_cols)
    ])