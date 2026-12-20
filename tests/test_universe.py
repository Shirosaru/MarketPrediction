import pytest

from foundation import cache, universe
from foundation.fetchers import DataFetcher


@pytest.mark.parametrize("limit, expected_pages", [(0, 0), (5, 1), (250, 1), (251, 2), (501, 3)])
def test_get_market_data_respects_limit_and_paginates(monkeypatch, limit, expected_pages):
    calls = []

    class Response:
        status_code = 200

        def __init__(self, page):
            self.page = page

        def raise_for_status(self):
            pass

        def json(self):
            return [{"id": str((self.page - 1) * 250 + i)} for i in range(250)]

    def get(url, params):
        calls.append(params["page"])
        assert params["per_page"] == 250
        return Response(params["page"])

    monkeypatch.setattr(universe.requests, "get", get)
    monkeypatch.setattr(universe.time, "sleep", lambda _: None)
    monkeypatch.setattr(cache, "cache_api_call", lambda key, fn: fn())
    coins = universe.get_market_data(limit=limit)
    assert len(coins) == limit
    assert calls == list(range(1, expected_pages + 1))
    assert [coin["id"] for coin in coins] == [str(i) for i in range(limit)]


def test_market_data_limit_is_validated():
    for limit in (-1, 1.5, True):
        with pytest.raises(ValueError, match="limit"):
            universe.get_market_data(limit)


def test_filter_universe(monkeypatch):
    coins = [
        {'id': 'bitcoin', 'name': 'Bitcoin', 'symbol': 'BTC', 'market_cap': 100000000, 'total_volume': 1000000},
        {'id': 'fakecoin', 'name': 'Fakecoin', 'symbol': 'FAKE', 'market_cap': 1000, 'total_volume': 10},
    ]
    monkeypatch.setattr(DataFetcher, "fetch_github_activity", lambda self, coin_id: {"commit_count_4w": 3})
    monkeypatch.setattr(universe.time, "sleep", lambda _: None)
    monkeypatch.setattr(cache, "cache_api_call", lambda key, fn: fn())
    filtered = universe.filter_universe(coins)
    assert [coin['symbol'] for coin in filtered] == ['BTC']
    assert filtered[0]['mcap'] == 100000000
    assert filtered[0]['commit_count_4w'] == 3


def test_filter_universe_rejects_failed_developer_check(monkeypatch, caplog):
    coins = [
        {'id': 'bitcoin', 'name': 'Bitcoin', 'symbol': 'BTC', 'market_cap': 100000000, 'total_volume': 1000000},
        {'id': 'ethereum', 'name': 'Ethereum', 'symbol': 'ETH', 'market_cap': 100000000, 'total_volume': 1000000},
    ]

    def activity(self, coin_id):
        if coin_id == "ethereum":
            raise RuntimeError("API unavailable")
        return {"commit_count_4w": 3}

    monkeypatch.setattr(DataFetcher, "fetch_github_activity", activity)
    monkeypatch.setattr(universe.time, "sleep", lambda _: None)
    monkeypatch.setattr(cache, "cache_api_call", lambda key, fn: fn())
    filtered = universe.filter_universe(coins)
    assert [coin["symbol"] for coin in filtered] == ["BTC"]
    assert "API unavailable" in caplog.text
