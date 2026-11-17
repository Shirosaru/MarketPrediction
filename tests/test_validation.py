import pytest
import pandas as pd
from foundation.validation import validate_market_data

def test_validate_market_data_valid():
    df = pd.DataFrame([
        {
            "symbol": "BTC",
            "id": "bitcoin",
            "name": "Bitcoin",
            "mcap": 1000000000.0,
            "vol": 50000000.0,
            "vol_to_mcap": 0.05,
            "commit_count_4w": 100
        }
    ])
    df_valid = validate_market_data(df)
    assert not df_valid.empty


def test_validate_market_data_invalid():
    df = pd.DataFrame([
        {
            "symbol": "BTC",
            "id": "bitcoin",
            "name": "Bitcoin",
            "mcap": "not_a_float",
            "vol": 50000000.0,
            "vol_to_mcap": 0.05,
            "commit_count_4w": 100
        }
    ])
    with pytest.raises(Exception):
        validate_market_data(df)
