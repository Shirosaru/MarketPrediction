import pytest
from foundation import load_config

def test_load_config_default():
    config = load_config()
    assert isinstance(config, dict)
    assert "coingecko_api_url" in config
    assert "min_market_cap" in config
    assert "stablecoin_keywords" in config

def test_load_config_custom(tmp_path):
    # Create a temporary config file
    config_path = tmp_path / "custom.yaml"
    config_path.write_text("""
coingecko_api_url: "http://test.url"
min_market_cap: 123
stablecoin_keywords: ["usd"]
""")
    config = load_config(str(config_path))
    assert config["coingecko_api_url"] == "http://test.url"
    assert config["min_market_cap"] == 123
    assert config["stablecoin_keywords"] == ["usd"]
