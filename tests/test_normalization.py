import pytest
import pandas as pd
from foundation import normalization

def test_log_transform():
    df = pd.DataFrame({'mcap': [1, 10, 100]})
    out = normalization.log_transform(df, ['mcap'])
    assert 'mcap' in out.columns
    assert all(out['mcap'] >= 0)

def test_compute_zscore():
    df = pd.DataFrame({'x': [1,2,3,4,5]})
    out = normalization.compute_zscore(df, ['x'])
    assert 'x_z' in out.columns
