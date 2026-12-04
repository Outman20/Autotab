import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from autotab.profiling import detect_column_types


def extract_date_features(X: pd.DataFrame) -> pd.DataFrame:
    """Turn each datetime column into weekday, month and hour columns."""
    features = pd.DataFrame(index=X.index)
    for col in X.columns:
        dates = pd.to_datetime(X[col], errors='coerce', format='mixed')
        features[f'{col}_weekday'] = dates.dt.day_of_week
        features[f'{col}_month'] = dates.dt.month
        features[f'{col}_hour'] = dates.dt.hour
    return features

def date_feature_names(transformer, input_features):
    """Names of the columns created by extract_date_features."""
    return [f'{col}_{part}' for col in input_features
            for part in ('weekday', 'month', 'hour')]


def build_preprocessor(df: pd.DataFrame, target: str) -> ColumnTransformer:
    """Build a ColumnTransformer adapted to the column types of df."""
    column_types = detect_column_types(df.drop(columns=[target]))

    numeric_cols = [c for c, t in column_types.items() if t == 'numeric']
    categorical_cols = [c for c, t in column_types.items() if t == 'categorical']
    datetime_cols = [c for c, t in column_types.items() if t == 'datetime']

    text_cols = [c for c, t in column_types.items() if t == 'text']
    if text_cols:
        print(f"Warning: ignoring text columns: {text_cols}")

    numeric_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='mean')),
        ('scaler', StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OneHotEncoder(handle_unknown='ignore'))
    ])

    datetime_pipeline = Pipeline([
                ('extract', FunctionTransformer(extract_date_features,feature_names_out=date_feature_names)),
        ('imputer', SimpleImputer(strategy='most_frequent'))
    ])

    return ColumnTransformer([
        ('numeric', numeric_pipeline, numeric_cols),
        ('categorical', categorical_pipeline, categorical_cols),
        ('datetime', datetime_pipeline, datetime_cols)
    ])