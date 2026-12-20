import numpy as np
import pandas as pd
import pytest

from altseason.long_term import evaluate_trend


def prices(values, start="2020-01-01"):
    return pd.Series(values, index=pd.date_range(start, periods=len(values), tz="UTC"), dtype=float)


def test_rule_uses_previous_close_and_costs_both_strategies():
    data = prices([100.0] * 3 + [110.0, 120.0, 90.0, 80.0])
    result = evaluate_trend(data, "2020-01-03", "2020-01-07", window=2, fee_rate=0.01, slippage=0.02)
    strategies = result["full"]["strategies"]
    assert strategies["trend_2d"]["trade_count"] == 2
    assert strategies["buy_and_hold"]["trade_count"] == 1
    assert strategies["trend_2d"]["return"] == pytest.approx((80 * 0.98 * 0.99 / (120 * 1.02 * 1.01)) - 1)
    assert strategies["buy_and_hold"]["return"] == pytest.approx((80 / (100 * 1.02) / 1.01) - 1)
    assert result["full"]["latest"]["position_for_next_bar"] == "risk_off"


def test_equality_stays_flat_and_initial_state_uses_previous_close():
    data = prices([100.0, 110.0, 110.0, 100.0])
    result = evaluate_trend(data, "2020-01-03", "2020-01-04", window=2, fee_rate=0, slippage=0)
    strategies = result["full"]["strategies"]
    assert strategies["trend_2d"]["trade_count"] == 2
    assert strategies["trend_2d"]["return"] == pytest.approx(100 / 110 - 1)
    assert result["full"]["latest"]["position_for_next_bar"] == "risk_off"


def test_holdout_restarts_equity_but_uses_prior_history_and_includes_years():
    data = prices([100.0] * 368 + [110.0] * 365, start="2019-12-30")
    result = evaluate_trend(data, "2020-01-01", "2021-12-31", holdout_start="2021-01-01",
                            window=2, fee_rate=0, slippage=0)
    assert result["full"]["strategies"]["buy_and_hold"]["annual_returns"] == pytest.approx({"2020": 0.0, "2021": 0.1})
    assert result["holdout"]["strategies"]["buy_and_hold"]["annual_returns"] == {"2021": 0.0}
    assert result["holdout"]["strategies"]["trend_2d"]["annual_returns"] == {"2021": 0.0}
    assert result["holdout"]["strategies"]["trend_2d"]["trade_count"] == 2


def test_invalid_or_incomplete_data_is_not_silently_accepted():
    data = prices([100.0, 110.0, 120.0])
    with pytest.raises(ValueError, match="prior closes"):
        evaluate_trend(data, "2020-01-02", "2020-01-03", window=2)
    with pytest.raises(ValueError, match="consecutive"):
        evaluate_trend(data.drop(data.index[1]), "2020-01-01", "2020-01-03", window=2)
    with pytest.raises(ValueError, match="holdout_start"):
        evaluate_trend(prices([100.0, 110.0, 120.0, 130.0]), "2020-01-03", "2020-01-04",
                        holdout_start="2020-01-05", window=2)
    data.iloc[0] = np.nan
    with pytest.raises(ValueError, match="finite and positive"):
        evaluate_trend(data, "2020-01-01", "2020-01-03", window=2)
