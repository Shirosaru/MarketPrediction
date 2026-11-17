import pytest
from foundation.universe import get_market_data, filter_universe
from foundation.fetchers import DataFetcher
from foundation.storage import FeatureStore
from foundation.signals import *
from foundation.normalization import *
from foundation.clustering import *
from foundation.validation import validate_market_data
from foundation.cache import cache_api_call
from foundation.provenance import log_provenance

def test_get_market_data():
    coins = get_market_data(limit=10)
    assert isinstance(coins, list)
    assert len(coins) > 0

def test_filter_universe():
    coins = get_market_data(limit=10)
    filtered = filter_universe(coins)
    assert isinstance(filtered, list)

def test_data_fetcher():
    fetcher = DataFetcher()
    df = fetcher.fetch_market_chart('bitcoin', days=1)
    assert hasattr(df, 'shape')

def test_feature_store(tmp_path):
    store = FeatureStore(db_path=str(tmp_path / 'test.duckdb'), data_dir=str(tmp_path))
    import pandas as pd
    df = pd.DataFrame({'a': [1,2], 'b': [3,4]})
    store.save_market_data(df, 'TEST')
    loaded = store.get_market_data('TEST')
    assert hasattr(loaded, 'shape')

def test_signals_and_normalization():
    import pandas as pd
    df = pd.DataFrame({'mcap': [1e7, 2e7], 'vol': [1e6, 2e6]})
    _ = log_transform(df, ['mcap'])
    _ = compute_onchain_momentum(df)

def test_clustering():
    import pandas as pd
    df = pd.DataFrame({'mcap': [1e7, 2e7], 'vol': [1e6, 2e6]})
    _ = cluster_tokens(df, n_clusters=2)

def test_validation():
    import pandas as pd
    df = pd.DataFrame([
        {"symbol": "BTC", "id": "bitcoin", "name": "Bitcoin", "mcap": 1e9, "vol": 1e7, "vol_to_mcap": 0.01, "commit_count_4w": 10}
    ])
    _ = validate_market_data(df)

def test_cache():
    def slow_fn(x):
        return x * 2
    assert cache_api_call('test', slow_fn, 2) == 4

def test_provenance(tmp_path):
    log_provenance('test_event', {'foo': 'bar'}, log_dir=str(tmp_path))
    import os
    assert os.path.exists(str(tmp_path) + '/provenance.log')
