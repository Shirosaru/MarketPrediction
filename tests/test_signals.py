import pytest
import pandas as pd
from foundation import signals

def test_compute_onchain_momentum():
    df = pd.DataFrame({
        'close': [1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31],
        'vol': [10]*31,
        'mcap': [100]*31
    })
    score = signals.compute_onchain_momentum(df)
    assert isinstance(score, pd.Series)
    assert len(score) == len(df)
