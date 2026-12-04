import numpy as np
import pandas as pd

from autotab.explain import feature_importance

def test_feature_importance_ranks_useful_feature_firts():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({
        'x': rng.uniform(0, 10, 60),
        'noise': rng.uniform(0, 10, 60),
    })
    df['y'] = 3 * df['x'] + rng.normal(0, 1, 60)

    importance = feature_importance(df, target='y')

    assert list(importance.columns) == ['feature', 'importance']
    assert importance.loc[0, 'feature'] == 'numeric__x'