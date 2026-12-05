import pandas as pd

CATEGORICAL_RATIO = 0.05
MAX_NUMERIC_CATEGORIES = 10

def detect_column_types(df: pd.DataFrame) -> dict[str, str]:
    """Return a mapping column -> 'numeric' | 'categorical' | 'datetime' |
    'text'."""
    types = {}
    n_rows = len(df)

    for name in df.columns:
        col = df[name]
        n_unique = col.nunique(dropna=True)

        if pd.api.types.is_bool_dtype(col):
            types[name] = 'categorical'
        elif pd.api.types.is_datetime64_any_dtype(col):
            types[name] = 'datetime'
        elif pd.api.types.is_numeric_dtype(col):

            if n_unique <= MAX_NUMERIC_CATEGORIES:
                types[name] = 'categorical'
            else:
                types[name] = 'numeric'
        else:
            parsed = pd.to_datetime(col, errors='coerce', format='mixed')
            if parsed.notna().mean() > 0.9:
                types[name] = 'datetime'
            elif n_rows > 0 and n_unique / n_rows < CATEGORICAL_RATIO:
                types[name] = 'categorical'
            else:
                types[name] = 'text'

    return types

def detect_problem_type(df: pd.DataFrame, target: str) -> str:
    """Return 'classification' or 'regression' based on the target column
    type."""

    if target not in df.columns:
        raise ValueError(f"Target column '{target}' not found in DataFrame")

    column_types = detect_column_types(df)
    target_type = column_types[target]

    if target_type == 'categorical':
            return 'classification'
    if target_type == 'numeric':
        return 'regression'

    raise ValueError(
        f"Target column '{target}' has type '{target_type}', "
        "which can´t be used as a target"
    )
    
def profile_dataset(df: pd.DataFrame, target: str | None = None) -> dict:
    """Summarize a dataset: rows, column types, nulls and class balance."""
    column_types = detect_column_types(df)
    profile = {
        'rows': len(df),
        'columns': {
            col: {'type': column_types[col], 'nulls': int(df[col].isna().sum())}
            for col in df.columns
        },
    }

    if target:
        problem_type = detect_problem_type(df, target)
        profile['problem_type'] = problem_type
        if problem_type == 'classification':
            profile['class_counts'] = df[target].value_counts().to_dict()

    return profile
