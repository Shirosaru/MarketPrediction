"""Paper-only evaluation of a fixed 200-day Bitcoin trend rule."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from altseason.backtest import backtest_signals_detailed


def _utc_date(value):
    date = pd.Timestamp(value)
    if pd.isna(date):
        raise ValueError("dates must not be missing")
    date = date.tz_localize("UTC") if date.tzinfo is None else date.tz_convert("UTC")
    if date != date.normalize():
        raise ValueError("dates must be at UTC midnight")
    return date.normalize()


def _prices(prices):
    if not isinstance(prices, pd.Series) or not isinstance(prices.index, pd.DatetimeIndex):
        raise ValueError("prices must be a Series with a datetime index")
    if prices.empty or not prices.index.is_unique or not prices.index.is_monotonic_increasing:
        raise ValueError("prices must be nonempty, unique and increasing")
    if not np.isfinite(prices).all() or (prices <= 0).any():
        raise ValueError("prices must be finite and positive")
    dates = pd.DatetimeIndex([_utc_date(date) for date in prices.index], name=prices.index.name)
    if not (dates.to_series().diff().dropna() == pd.Timedelta(days=1)).all():
        raise ValueError("prices must contain consecutive daily closes")
    return pd.Series(prices.to_numpy(dtype=float), index=dates, name="close")


def _annual(equity, initial_cash):
    first, last = equity.index[0], equity.index[-1]
    years = {}
    for year in range(first.year, last.year + 1):
        start = pd.Timestamp(year=year, month=1, day=1, tz="UTC")
        end = pd.Timestamp(year=year, month=12, day=31, tz="UTC")
        if start < first or end > last:
            continue
        previous = start - pd.Timedelta(days=1)
        opening = float(equity.loc[previous]) if previous >= first else initial_cash
        years[str(year)] = float(equity.loc[end] / opening - 1)
    return years


def _period(prices, start, end, window, fee_rate, slippage):
    closes = prices.loc[start:end]
    if closes.empty:
        raise ValueError("start and end must select at least one bar")
    history = prices.loc[:start].iloc[:-1]
    if len(history) < window:
        raise ValueError(f"at least {window} prior closes are required before start")
    moving_average = prices.rolling(window).mean()
    positions = (prices > moving_average).astype(int).shift(1)
    signals = positions.diff().fillna(0).astype(int)
    signals = signals.loc[start:end]
    signals.iloc[0] = int(positions.loc[start])
    baseline_signals = pd.Series(0, index=closes.index, dtype=int)
    baseline_signals.iloc[0] = 1
    strategies = {
        "buy_and_hold": backtest_signals_detailed(closes, baseline_signals, fee_rate=fee_rate,
                                                   slippage=slippage),
        f"trend_{window}d": backtest_signals_detailed(closes, signals, fee_rate=fee_rate, slippage=slippage),
    }
    results = {}
    for name, strategy in strategies.items():
        equity = strategy["equity_curve"]
        results[name] = {
            "return": strategy["return"],
            "max_drawdown": strategy["max_drawdown"],
            "trade_count": strategy["trade_count"],
            "turnover_on_initial_cash": strategy["turnover_on_initial_cash"],
            "annual_returns": _annual(equity, 1.0),
        }
    latest = prices.loc[end]
    average = moving_average.loc[end]
    return {
        "start": start.isoformat(), "end": end.isoformat(), "bars": len(closes),
        "strategies": results,
        "latest": {"date": end.isoformat(), "close": float(latest), "moving_average": float(average),
                   "position_for_next_bar": "risk_on" if latest > average else "risk_off",
                   "note": "Not a price or next-year return forecast; execution is at the next available close."},
    }


def evaluate_trend(prices, start, end, holdout_start=None, window=200, fee_rate=0.001, slippage=0.001):
    """Compare a fixed trend rule with buy-and-hold, using completed daily closes."""
    if isinstance(window, bool) or not isinstance(window, int) or window < 2:
        raise ValueError("window must be an integer of at least 2")
    if not np.isfinite(fee_rate) or not 0 <= fee_rate < 1:
        raise ValueError("fee_rate must be finite and in [0, 1)")
    if not np.isfinite(slippage) or not 0 <= slippage < 1:
        raise ValueError("slippage must be finite and in [0, 1)")
    prices = _prices(prices)
    start, end = _utc_date(start), _utc_date(end)
    if start >= end or start not in prices.index or end not in prices.index:
        raise ValueError("start must precede end and both must be available daily closes")
    full = _period(prices, start, end, window, fee_rate, slippage)
    result = {"asset": "BTC", "mode": "paper_only", "window": window, "fee_rate": fee_rate,
              "slippage": slippage, "execution": "next_daily_close", "full": full}
    if holdout_start is not None:
        holdout_start = _utc_date(holdout_start)
        if not start < holdout_start < end or holdout_start not in prices.index:
            raise ValueError("holdout_start must lie between start and end and be an available daily close")
        result["holdout"] = _period(prices, holdout_start, end, window, fee_rate, slippage)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prices_csv", type=Path, help="Daily BTC CSV; dates and closes must cover consecutive days")
    parser.add_argument("--date-column", default=None, help="Date column (default: date or timestamp)")
    parser.add_argument("--close-column", default="close")
    parser.add_argument("--start", required=True, help="First evaluation date (UTC)")
    parser.add_argument("--end", required=True, help="Last completed evaluation date (UTC)")
    parser.add_argument("--holdout-start", help="Optional independent reporting period, fixed before inspecting it")
    parser.add_argument("--window", type=int, default=200)
    parser.add_argument("--fee-rate", type=float, default=0.001, help="Per-side fee (default: 0.1%)")
    parser.add_argument("--slippage", type=float, default=0.001, help="Per-side slippage (default: 0.1%)")
    args = parser.parse_args()
    frame = pd.read_csv(args.prices_csv)
    date_column = args.date_column or ("date" if "date" in frame.columns else "timestamp")
    if date_column not in frame or args.close_column not in frame:
        parser.error(f"CSV must contain {date_column!r} and {args.close_column!r}")
    dates = pd.DatetimeIndex(pd.to_datetime(frame[date_column], utc=True, errors="raise"))
    prices = pd.Series(pd.to_numeric(frame[args.close_column], errors="raise").to_numpy(), index=dates)
    result = evaluate_trend(prices, args.start, args.end, args.holdout_start, args.window,
                            args.fee_rate, args.slippage)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
