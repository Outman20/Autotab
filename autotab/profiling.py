import pandas as pd

CATEGORICAL_RATIO = 0.05
MAX_NUMERIC_CATEGORIES = 10

def detect_column_types(df: pd.DataFrame) -> dict[str, str]:
    """"Retrun a mapping column -Y 'numeric'  | 'categorical' | 'datetime |
    'text' ."""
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
            parsed = pd.to_datetime(col, errors='coerce')
            if parsed.notna().mean() > 0.9:
                types[name] = 'datetime'
            elif n_rows > 0 and n_unique / n_rows < CATEGORICAL_RATIO:
                types[name] = 'categorical'
            else:
                types[name] = 'text'

    return types