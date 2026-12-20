"""Simple long-horizon backtesting utilities."""
import pandas as pd
import numpy as np
from typing import Tuple


def backtest_signals(prices: pd.Series, signals: pd.Series, initial_cash: float = 1.0, *,
                     fee_rate: float = 0.0, slippage: float = 0.0,
                     execution_delay: int = 0) -> Tuple[float, pd.Series]:
    """Return final value and equity curve; defaults preserve same-close execution."""
    result = backtest_signals_detailed(prices, signals, initial_cash, fee_rate=fee_rate,
                                       slippage=slippage, execution_delay=execution_delay)
    return result["final_value"], result["equity_curve"]


def backtest_signals_detailed(prices: pd.Series, signals: pd.Series, initial_cash: float = 1.0, *,
                              fee_rate: float = 0.0, slippage: float = 0.0,
                              execution_delay: int = 0) -> dict:
    """Simulate all-in long/flat trading and return costs, trades, and risk metrics."""
    if not np.isfinite(initial_cash) or initial_cash <= 0:
        raise ValueError("initial_cash must be finite and positive")
    if not np.isfinite(fee_rate) or not 0 <= fee_rate < 1:
        raise ValueError("fee_rate must be finite and in [0, 1)")
    if not np.isfinite(slippage) or not 0 <= slippage < 1:
        raise ValueError("slippage must be finite and in [0, 1)")
    if isinstance(execution_delay, bool) or not isinstance(execution_delay, int) or execution_delay < 0:
        raise ValueError("execution_delay must be a nonnegative integer")
    if not prices.index.is_unique or not prices.index.is_monotonic_increasing or not signals.index.is_unique:
        raise ValueError("price dates must be unique and increasing and signal dates must be unique")
    if not np.isfinite(prices).all() or (prices <= 0).any():
        raise ValueError("prices must be finite and positive")
    aligned = signals.reindex(prices.index, fill_value=0)
    if not aligned.isin([-1, 0, 1]).all():
        raise ValueError("signals must be -1, 0, or 1")
    aligned = aligned.shift(execution_delay, fill_value=0)

    cash = initial_cash
    position = 0.0
    values = []
    trades = []
    traded_notional = 0.0
    for (date, price), sig in zip(prices.items(), aligned):
        if sig == 1 and position == 0:
            execution_price = price * (1 + slippage)
            position = cash / (execution_price * (1 + fee_rate))
            notional = position * execution_price
            fee = notional * fee_rate
            cash = 0.0
            traded_notional += notional
            trades.append({"date": date, "side": "buy", "price": execution_price,
                           "quantity": position, "notional": notional, "fee": fee})
        elif sig == -1 and position > 0:
            execution_price = price * (1 - slippage)
            notional = position * execution_price
            fee = notional * fee_rate
            cash = notional - fee
            traded_notional += notional
            trades.append({"date": date, "side": "sell", "price": execution_price,
                           "quantity": position, "notional": notional, "fee": fee})
            position = 0.0
        values.append(cash + position * price)
    val_series = pd.Series(values, index=prices.index, dtype=float)
    final = val_series.iloc[-1] if len(val_series) else initial_cash
    peaks = np.maximum.accumulate(np.r_[initial_cash, val_series.to_numpy()])
    max_drawdown = float(np.max(1 - np.r_[initial_cash, val_series.to_numpy()] / peaks))
    return {"final_value": float(final), "equity_curve": val_series, "trades": trades,
            "return": float(final / initial_cash - 1), "max_drawdown": max_drawdown,
            "trade_count": len(trades), "traded_notional": float(traded_notional),
            "turnover_on_initial_cash": float(traded_notional / initial_cash)}


def recommend_trades(predicted_return: float, threshold_buy: float = 0.2, threshold_sell: float = -0.1) -> str:
    """Simple rule: if predicted return > threshold_buy => buy, < threshold_sell => sell.
    Returns a string action."""
    if predicted_return >= threshold_buy:
        return 'buy'
    if predicted_return <= threshold_sell:
        return 'sell'
    return 'hold'
