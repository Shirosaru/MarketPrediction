import pytest
import pandas as pd
import os
from foundation.storage import FeatureStore

def test_save_and_get_market_data(tmp_path):
    store = FeatureStore(db_path=str(tmp_path / 'test.duckdb'), data_dir=str(tmp_path))
    df = pd.DataFrame({'close': [1,2,3], 'symbol': ['BTC']*3})
    store.save_market_data(df, 'BTC')
    loaded = store.get_market_data('BTC')
    assert not loaded.empty
    assert 'close' in loaded.columns
