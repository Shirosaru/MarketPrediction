"""Simple long-horizon backtesting utilities."""
import pandas as pd
import numpy as np
from typing import Tuple


def backtest_signals(prices: pd.Series, signals: pd.Series, initial_cash: float = 1.0) -> Tuple[float, pd.Series]:
    """Very small simulator:

    - `prices` is a series indexed by date of close prices.
    - `signals` is -1/0/1 (sell/hold/buy) aligned to `prices`.

    This simulator assumes full allocation on buy and full exit on sell for simplicity.
    Returns final portfolio value and a series with portfolio value history.
    """
    cash = initial_cash
    position = 0.0
    values = []
    last_price = None
    for date, price in prices.items():
        sig = signals.reindex([date]).iloc[0] if date in signals.index else 0
        if sig == 1 and position == 0:
            # buy as much as possible
            position = cash / price
            cash = 0.0
        elif sig == -1 and position > 0:
            cash = position * price
            position = 0.0
        total = cash + position * price
        values.append((date, total))
        last_price = price
    val_series = pd.Series([v for (_, v) in values], index=[d for (d, _) in values])
    final = val_series.iloc[-1] if len(val_series) else initial_cash
    return final, val_series


def recommend_trades(predicted_return: float, threshold_buy: float = 0.2, threshold_sell: float = -0.1) -> str:
    """Simple rule: if predicted return > threshold_buy => buy, < threshold_sell => sell.
    Returns a string action."""
    if predicted_return >= threshold_buy:
        return 'buy'
    if predicted_return <= threshold_sell:
        return 'sell'
    return 'hold'
