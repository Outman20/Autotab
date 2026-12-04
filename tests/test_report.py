import numpy as np
import pandas as pd

from autotab.report import build_report

def test_build_report_has_all_selections():
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 10, 60)
    df = pd.DataFrame({'x': x, 'y': 3 * x + rng.normal(0, 1, 60), 'noise': rng.uniform(0, 10, 60)})

    report = build_report(df, target='y')

    assert '## Dataset' in report
    assert '## Model comparison' in report
    assert '## Feature importance (SHAP)' in report
    