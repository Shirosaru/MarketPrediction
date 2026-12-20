"""Paper-only evaluation of whether future Bitcoin closes exceed their EMA."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from altseason.backtest import backtest_signals_detailed


MODEL_VERSION = "future-ema-logit-v1"
FEATURES = ["price_vs_ema", "ema_short_vs_medium", "ema_medium_vs_long", "return_1", "return_5"]


def compute_ema(prices: pd.Series, period: int) -> pd.Series:
    """Compute an EMA with the first full window's mean as its seed (TA-Lib convention)."""
    if isinstance(period, bool) or not isinstance(period, int) or period < 1:
        raise ValueError("EMA period must be a positive integer")
    if not np.isfinite(prices).all() or (prices <= 0).any():
        raise ValueError("prices must be finite and positive")
    ema = prices.astype(float).ewm(span=period, adjust=False).mean()
    if len(prices) < period:
        return pd.Series(float("nan"), index=prices.index, name=prices.name)
    seed = float(prices.iloc[:period].mean())
    correction = seed - ema.iloc[period - 1]
    if period > 1:
        decay = (1 - 2 / (period + 1)) ** np.arange(len(prices) - period + 1)
        ema.iloc[period - 1:] += correction * decay
    ema.iloc[:period - 1] = np.nan
    return ema


def build_future_ema_target(df: pd.DataFrame, horizon_bars: int = 1, ema_period: int = 5) -> pd.Series:
    """Label whether close is strictly above its EMA `horizon_bars` later; ties are zero."""
    if isinstance(horizon_bars, bool) or not isinstance(horizon_bars, int) or horizon_bars < 1:
        raise ValueError("horizon_bars must be a positive integer")
    if "close" not in df:
        raise ValueError("data must contain a close column")
    close = df["close"]
    ema = compute_ema(close, ema_period)
    future = close.shift(-horizon_bars) > ema.shift(-horizon_bars)
    return future.where(close.shift(-horizon_bars).notna() & ema.shift(-horizon_bars).notna()).astype(float)


def _positive_int(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _prices(prices):
    if not isinstance(prices, pd.Series) or not isinstance(prices.index, pd.DatetimeIndex):
        raise ValueError("prices must be a Series with a datetime index")
    if prices.empty or not prices.index.is_unique or not prices.index.is_monotonic_increasing:
        raise ValueError("prices must be nonempty, unique and increasing")
    if prices.index.hasnans:
        raise ValueError("price dates must not be missing")
    if not np.isfinite(prices).all() or (prices <= 0).any():
        raise ValueError("prices must be finite and positive")
    return pd.Series(prices.to_numpy(dtype=float), index=prices.index.tz_localize("UTC")
                     if prices.index.tz is None else prices.index.tz_convert("UTC"), name="close")


def _scores(probabilities, labels):
    return {"accuracy": float(np.mean((probabilities >= 0.5) == labels)),
            "brier": float(np.mean((probabilities - labels) ** 2)), "samples": len(labels),
            "positive_rate": float(np.mean(labels))}


def _backtest(prices, positions, fee_rate, slippage):
    desired = positions.reindex(prices.index)
    if desired.isna().any():
        raise ValueError("backtest positions must be available for every evaluation bar")
    signals = desired.diff().fillna(0).astype(int)
    signals.iloc[0] = int(desired.iloc[0])
    result = backtest_signals_detailed(prices, signals, fee_rate=fee_rate, slippage=slippage)
    return {"return": result["return"], "max_drawdown": result["max_drawdown"],
            "trade_count": result["trade_count"], "turnover": result["turnover_on_initial_cash"],
            "total_fees": sum(trade["fee"] for trade in result["trades"]),
            "exposure_fraction": float(desired.mean())}


def evaluate_future_ema(prices, horizon_bars=1, ema_period=5, holdout_start=None,
                        min_train=500, min_test=100, *, end=None, backtest=False,
                        fee_rate=0.001, slippage=0.001):
    """Compare a logistic model with today's EMA relation and a training-majority baseline."""
    horizon_bars = _positive_int(horizon_bars, "horizon_bars")
    ema_period = _positive_int(ema_period, "ema_period")
    min_train = _positive_int(min_train, "min_train")
    min_test = _positive_int(min_test, "min_test")
    prices = _prices(prices)
    if not np.isfinite(fee_rate) or not 0 <= fee_rate < 1:
        raise ValueError("fee_rate must be finite and in [0, 1)")
    if not np.isfinite(slippage) or not 0 <= slippage < 1:
        raise ValueError("slippage must be finite and in [0, 1)")
    if end is not None:
        end = pd.Timestamp(end)
        if pd.isna(end):
            raise ValueError("end must not be missing")
        end = end.tz_localize("UTC") if end.tzinfo is None else end.tz_convert("UTC")
        prices = prices.loc[:end]
        if prices.empty:
            raise ValueError("end must leave at least one price")
    frame = prices.to_frame()
    ema = compute_ema(prices, ema_period)
    medium = compute_ema(prices, ema_period * 2)
    long = compute_ema(prices, ema_period * 4)
    features = pd.DataFrame({
        "price_vs_ema": prices / ema - 1,
        "ema_short_vs_medium": ema / medium - 1,
        "ema_medium_vs_long": medium / long - 1,
        "return_1": prices.pct_change(1),
        "return_5": prices.pct_change(5),
    })
    labels = build_future_ema_target(frame, horizon_bars, ema_period)
    labeled = features.join(labels.rename("label")).dropna()
    result = {"asset": "BTC", "mode": "paper_only", "horizon_bars": horizon_bars,
              "ema_period": ema_period, "model_version": MODEL_VERSION,
              "target": "future_close_above_future_ema", "tie": 0}
    if labeled.empty:
        return dict(result, status="insufficient_data", reason="no matured labels")
    split = int(len(labeled) * 0.7)
    if holdout_start is not None:
        holdout = pd.Timestamp(holdout_start)
        if pd.isna(holdout):
            raise ValueError("holdout_start must not be missing")
        holdout = holdout.tz_localize("UTC") if holdout.tzinfo is None else holdout.tz_convert("UTC")
        split = labeled.index.searchsorted(holdout)
    train = labeled.iloc[:max(0, split - horizon_bars)]
    test = labeled.iloc[split:]
    if len(train) < min_train or len(test) < min_test or train["label"].nunique() < 2:
        return dict(result, status="insufficient_data",
                    reason="insufficient training/test bars or a single training class",
                    train_samples=len(train), test_samples=len(test))
    model = LogisticRegression(max_iter=1000, random_state=0)
    model.fit(train[FEATURES], train["label"])
    observed = test["label"].to_numpy()
    probabilities = model.predict_proba(test[FEATURES])[:, 1]
    current_relation = (test["price_vs_ema"] > 0).to_numpy(dtype=float)
    majority = float(train["label"].mean())
    sampled = np.arange(0, len(test), max(horizon_bars, ema_period))
    comparisons = {"model": probabilities, "current_relation": current_relation,
                   "training_majority": np.full(len(test), majority)}
    latest = features.dropna().iloc[[-1]]
    result.update({
        "status": "evaluated", "train_start": train.index[0].isoformat(),
        "train_end": train.index[-1].isoformat(), "test_start": test.index[0].isoformat(),
        "test_end": test.index[-1].isoformat(), "train_samples": len(train), "test_samples": len(test),
        "scores": {name: _scores(values, observed) for name, values in comparisons.items()},
        "sampled_scores": {name: _scores(values[sampled], observed[sampled]) for name, values in comparisons.items()},
        "sample_stride": max(horizon_bars, ema_period),
        "latest": {"date": latest.index[0].isoformat(),
                   "model_probability": float(model.predict_proba(latest[FEATURES])[0, 1]),
                   "current_relation": int(latest["price_vs_ema"].iloc[0] > 0)},
        "note": "The model is frozen at the test split; bars are not independent because EMA and forward windows overlap.",
    })
    if backtest:
        available = features.dropna()
        probabilities = pd.Series(model.predict_proba(available[FEATURES])[:, 1], index=available.index)
        full_positions = pd.DataFrame(index=prices.index)
        full_positions["model"] = (probabilities >= 0.5).astype(int)
        full_positions["current_relation"] = (features["price_vs_ema"] > 0).astype(int).where(features["price_vs_ema"].notna())
        closes = prices.loc[test.index[0]:]
        delayed = full_positions.shift(horizon_bars).loc[closes.index]
        if delayed.isna().any().any():
            raise ValueError("backtest requires known positions for the full execution delay")
        baseline = pd.Series(1, index=closes.index)
        result["backtest"] = {
            "start": closes.index[0].isoformat(), "end": closes.index[-1].isoformat(),
            "execution_delay_bars": horizon_bars, "fee_rate": fee_rate, "slippage": slippage,
            "initial_cash": 1.0, "cash_yield": 0.0, "open_position_marked_at_last_close": True,
            "strategies": {
                "buy_and_hold": _backtest(closes, baseline, fee_rate, slippage),
                "model": _backtest(closes, delayed["model"], fee_rate, slippage),
                "current_relation": _backtest(closes, delayed["current_relation"], fee_rate, slippage),
            },
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prices_csv", type=Path, help="CSV with dated closes; use one consistent bar interval")
    parser.add_argument("--date-column", help="Date column (default: date or timestamp)")
    parser.add_argument("--date-unit", choices=["s", "ms", "us", "ns"], help="Unit for numeric timestamps (default: infer)")
    parser.add_argument("--close-column", default="close")
    parser.add_argument("--horizon-bars", type=int, default=1)
    parser.add_argument("--ema-period", type=int, default=5)
    parser.add_argument("--holdout-start", help="First test timestamp (timezone-aware or UTC); default: 70%% split")
    parser.add_argument("--end", help="Last completed bar to include (timezone-aware or UTC)")
    parser.add_argument("--min-train", type=int, default=500)
    parser.add_argument("--min-test", type=int, default=100)
    parser.add_argument("--backtest", action="store_true", help="Compare model and current EMA relation with buy-and-hold")
    parser.add_argument("--fee-rate", type=float, default=0.001, help="Per-side fee (default: 0.1%%)")
    parser.add_argument("--slippage", type=float, default=0.001, help="Per-side slippage (default: 0.1%%)")
    args = parser.parse_args()
    frame = pd.read_csv(args.prices_csv)
    date_column = args.date_column or ("date" if "date" in frame.columns else "timestamp")
    if date_column not in frame or args.close_column not in frame:
        parser.error(f"CSV must contain {date_column!r} and {args.close_column!r}")
    date_unit = args.date_unit
    if date_unit is None and pd.api.types.is_numeric_dtype(frame[date_column]):
        magnitude = frame[date_column].abs().median()
        date_unit = "s" if magnitude < 1e11 else "ms" if magnitude < 1e14 else "us" if magnitude < 1e17 else "ns"
    dates = pd.DatetimeIndex(pd.to_datetime(frame[date_column], utc=True, unit=date_unit, errors="raise"))
    prices = pd.Series(pd.to_numeric(frame[args.close_column], errors="raise").to_numpy(), index=dates)
    result = evaluate_future_ema(prices, args.horizon_bars, args.ema_period, args.holdout_start,
                                 args.min_train, args.min_test, end=args.end, backtest=args.backtest,
                                 fee_rate=args.fee_rate, slippage=args.slippage)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
