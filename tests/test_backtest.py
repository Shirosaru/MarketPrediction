import numpy as np
import pandas as pd
import pytest

from altseason.backtest import backtest_signals, backtest_signals_detailed


def test_legacy_defaults_and_sparse_signals():
    prices = pd.Series([100.0, 120.0, 110.0], index=[1, 2, 3])
    signals = pd.Series([1, -1], index=[1, 3])
    final, equity = backtest_signals(prices, signals, initial_cash=1000)
    assert final == pytest.approx(1100)
    assert equity.tolist() == pytest.approx([1000, 1200, 1100])


def test_fees_slippage_and_drawdown_are_applied_on_both_sides():
    prices = pd.Series([100.0, 120.0, 110.0])
    result = backtest_signals_detailed(prices, pd.Series([1, 0, -1]), 1000,
                                       fee_rate=0.01, slippage=0.02)
    quantity = 1000 / (102 * 1.01)
    proceeds = quantity * 110 * 0.98 * 0.99
    assert result["final_value"] == pytest.approx(proceeds)
    assert result["trade_count"] == 2
    assert result["trades"][0]["fee"] == pytest.approx(quantity * 102 * 0.01)
    assert result["trades"][1]["fee"] == pytest.approx(quantity * 110 * 0.98 * 0.01)
    assert result["turnover_on_initial_cash"] == pytest.approx((quantity * 102 + quantity * 110 * 0.98) / 1000)
    assert result["max_drawdown"] == pytest.approx(1 - proceeds / (quantity * 120))


def test_delay_uses_next_bar_and_discards_unexecuted_final_signal():
    prices = pd.Series([100.0, 200.0, 50.0, 100.0])
    result = backtest_signals_detailed(prices, pd.Series([1, -1, 0, 1]), execution_delay=1)
    assert result["equity_curve"].tolist() == pytest.approx([1, 1, 0.25, 0.25])
    assert result["max_drawdown"] == pytest.approx(0.75)
    assert [trade["date"] for trade in result["trades"]] == [1, 2]


def test_empty_and_open_position_include_initial_cost_in_drawdown():
    empty = backtest_signals_detailed(pd.Series(dtype=float), pd.Series(dtype=float))
    assert empty["final_value"] == 1
    assert empty["max_drawdown"] == 0
    result = backtest_signals_detailed(pd.Series([100.0]), pd.Series([1]), fee_rate=0.1)
    assert result["final_value"] == pytest.approx(1 / 1.1)
    assert result["max_drawdown"] == pytest.approx(1 - 1 / 1.1)


@pytest.mark.parametrize("kwargs", [
    {"fee_rate": -0.01}, {"fee_rate": 1}, {"slippage": np.nan},
    {"slippage": 1}, {"execution_delay": -1}, {"execution_delay": 1.5},
    {"initial_cash": 0},
])
def test_invalid_backtest_parameters_raise(kwargs):
    with pytest.raises(ValueError):
        backtest_signals_detailed(pd.Series([100.0]), pd.Series([1]), **kwargs)


def test_invalid_price_and_signal_data_raise():
    with pytest.raises(ValueError, match="prices"):
        backtest_signals_detailed(pd.Series([0.0]), pd.Series([1]))
    with pytest.raises(ValueError, match="signals"):
        backtest_signals_detailed(pd.Series([1.0]), pd.Series([2]))
    with pytest.raises(ValueError, match="signals"):
        backtest_signals_detailed(pd.Series([1.0]), pd.Series([np.nan]))
    with pytest.raises(ValueError, match="unique"):
        backtest_signals_detailed(pd.Series([1.0, 2.0], index=[1, 1]), pd.Series([1], index=[1]))
