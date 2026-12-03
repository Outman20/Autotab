import numpy as np
import pandas as pd

from autotab.compare import compare_models


def test_compare_models_returns_ranking():
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 10, 60)
    df = pd.DataFrame({'x': x, 'y': 3 * x + rng.normal(0, 1, 60)})

    ranking = compare_models(df, target='y', cv=3)

    assert len(ranking) == 3
    assert list(ranking.columns) == ['model', 'rmse', 'r2']
    assert ranking['r2'].is_monotonic_decreasing