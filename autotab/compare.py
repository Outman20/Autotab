import pandas as pd
from sklearn.model_selection import cross_validate
from sklearn.pipeline import Pipeline

from autotab.models import get_candidate_models
from autotab.preprocessing import build_preprocessor
from autotab.profiling import detect_problem_type


def compare_models(df: pd.DataFrame, target: str, cv: int = 5) -> pd.DataFrame:
    """Cross-validate every candidate model and return a ranking table."""
    df = df.dropna(subset=[target])
    problem_type = detect_problem_type(df, target)
    X = df.drop(columns=[target])
    y = df[target]

    if problem_type == 'classification':
        scoring = {'accuracy': 'accuracy', 'f1': 'f1_weighted'}
        main_metric = 'f1'
    else:
        scoring = {'rmse': 'neg_root_mean_squared_error', 'r2': 'r2'}
        main_metric = 'r2'

    rows = []
    for name, model in get_candidate_models(problem_type).items():
        pipeline = Pipeline([
            ('preprocessor', build_preprocessor(df, target)),
            ('model', model)
        ])
        scores = cross_validate(pipeline, X, y, cv=cv, scoring=scoring)

        row = {'model': name}
        for metric in scoring:
            values = scores[f'test_{metric}']
            if metric == 'rmse':
                values = -values  # sklearn returns it negative
            row[metric] = values.mean()
        rows.append(row)

    ranking = pd.DataFrame(rows).sort_values(main_metric, ascending=False)
    return ranking.reset_index(drop=True)