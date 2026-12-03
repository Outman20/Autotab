from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression, LogisticRegression


def get_candidate_models(problem_type: str) -> dict:
    """Return a dict name -> untrained model for the given problem type."""
    if problem_type == 'classification':
        return {
            'logistic_regression': LogisticRegression(max_iter=1000),
            'random_forest': RandomForestClassifier(random_state=42),
            'gradient_boosting': GradientBoostingClassifier(random_state=42),
        }
    return {
        'linear_regression': LinearRegression(),
        'random_forest': RandomForestRegressor(random_state=42),
        'gradient_boosting': GradientBoostingRegressor(random_state=42),
    }