import pytest
from foundation import universe

def test_get_market_data():
    # This is a smoke test; in real tests, mock requests.get
    data = universe.get_market_data(limit=5)
    assert isinstance(data, list)
    assert len(data) <= 5

def test_filter_universe():
    # Provide fake data for filtering
    coins = [
        {'id': 'bitcoin', 'symbol': 'BTC', 'market_cap': 100000000, 'total_volume': 1000000},
        {'id': 'fakecoin', 'symbol': 'FAKE', 'market_cap': 1000, 'total_volume': 10},
    ]
    filtered = universe.filter_universe(coins)
    assert any(c['symbol'] == 'BTC' for c in filtered)
    assert all(c['market_cap'] >= universe.MIN_MARKET_CAP for c in filtered)
