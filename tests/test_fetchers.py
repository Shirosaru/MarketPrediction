import pytest
from foundation.fetchers import DataFetcher
import pandas as pd

def test_fetch_market_chart(monkeypatch):
    fetcher = DataFetcher()
    # Monkeypatch _request to return a fake response
    class FakeResp:
        def json(self):
            return {
                'prices': [[1, 100], [2, 110]],
                'market_caps': [[1, 1000], [2, 1100]],
                'total_volumes': [[1, 10], [2, 11]]
            }
    monkeypatch.setattr(fetcher, '_request', lambda url, params=None: FakeResp())
    df = fetcher.fetch_market_chart('bitcoin', days=2)
    assert isinstance(df, pd.DataFrame)
    assert 'close' in df.columns
    assert 'mcap' in df.columns
    assert 'vol' in df.columns
