import numpy as np
import pandas as pd

from autotab.tune import tune_random_forest


def test_tune_random_forest_returns_params_and_score():
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 10, 60)
    df = pd.DataFrame({'x': x, 'y': 3 * x + rng.normal(0, 1, 60)})

    params, score = tune_random_forest(df, target='y', n_trials=2)

    assert set(params) == {'n_estimators', 'max_depth', 'min_samples_leaf'}
    assert 0 < score <= 1