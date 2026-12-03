import optuna
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline

from autotab.preprocessing import build_preprocessor
from autotab.profiling import detect_problem_type

optuna.logging.set_verbosity(optuna.logging.WARNING)


def tune_random_forest(df: pd.DataFrame, target: str,
                       n_trials: int = 20, cv: int = 3) -> tuple[dict, float]:
    """Search the best Random Forest hyperparameters. Return (params, score)."""
    df = df.dropna(subset=[target])
    problem_type = detect_problem_type(df, target)
    X = df.drop(columns=[target])
    y = df[target]

    if problem_type == 'classification':
        model_class, scoring = RandomForestClassifier, 'f1_weighted'
    else:
        model_class, scoring = RandomForestRegressor, 'r2'

    def objective(trial):
        params = {
            'n_estimators': trial.suggest_int('n_estimators', 50, 300),
            'max_depth': trial.suggest_int('max_depth', 2, 20),
            'min_samples_leaf': trial.suggest_int('min_samples_leaf', 1, 10),
        }
        pipeline = Pipeline([
            ('preprocessor', build_preprocessor(df, target)),
            ('model', model_class(random_state=42, **params))
        ])
        return cross_val_score(pipeline, X, y, cv=cv, scoring=scoring).mean()

    sampler = optuna.samplers.TPESampler(seed=42)
    study = optuna.create_study(direction='maximize', sampler=sampler)
    study.optimize(objective, n_trials=n_trials)
    return study.best_params, study.best_value