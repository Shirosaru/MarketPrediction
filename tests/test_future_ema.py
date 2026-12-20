import numpy as np
import pandas as pd
import pytest

from altseason.future_ema import build_future_ema_target, compute_ema, evaluate_future_ema


def prices(values):
    return pd.Series(values, index=pd.date_range("2020-01-01", periods=len(values), freq="min", tz="UTC"),
                     dtype=float)


def test_ema_seed_and_future_target_match_original_relationship():
    data = prices([10, 12, 14, 16, 18, 20])
    ema = compute_ema(data, 3)
    assert ema.iloc[:2].isna().all()
    assert ema.iloc[2:].tolist() == pytest.approx([12, 14, 16, 18])
    target = build_future_ema_target(data.to_frame("close"), horizon_bars=1, ema_period=3)
    assert pd.isna(target.iloc[0])
    assert target.iloc[1:].tolist() == pytest.approx([1, 1, 1, 1, np.nan], nan_ok=True)
    assert build_future_ema_target(prices([10] * 6).to_frame("close"), 2, 3).tolist() == pytest.approx(
        [0, 0, 0, 0, np.nan, np.nan], nan_ok=True)


def test_ema_is_not_computed_from_future_prices():
    data = prices([10, 12, 14, 16, 18, 20])
    changed = data.copy()
    changed.iloc[-1] = 200
    assert compute_ema(data, 3).iloc[:-1].tolist() == pytest.approx(compute_ema(changed, 3).iloc[:-1].tolist(), nan_ok=True)
    assert build_future_ema_target(data.to_frame("close"), 1, 3).iloc[:-2].tolist() == pytest.approx(
        build_future_ema_target(changed.to_frame("close"), 1, 3).iloc[:-2].tolist(), nan_ok=True)


def test_chronological_holdout_gap_and_baselines():
    rng = np.random.default_rng(7)
    data = prices(100 * np.exp(np.cumsum(rng.normal(0, 0.02, 300))))
    holdout = data.index[210]
    result = evaluate_future_ema(data, horizon_bars=2, ema_period=3, holdout_start=holdout,
                                  min_train=40, min_test=20)
    assert result["status"] == "evaluated"
    assert result["test_start"] == holdout.isoformat()
    assert pd.Timestamp(result["train_end"]) == holdout - pd.Timedelta(minutes=3)
    assert result["test_end"] == data.index[-3].isoformat()
    assert result["latest"]["date"] == data.index[-1].isoformat()
    assert set(result["scores"]) == {"model", "current_relation", "training_majority"}
    assert result["sample_stride"] == 3
    assert result["sampled_scores"]["model"]["samples"] < result["scores"]["model"]["samples"]
    assert all(0 <= value["accuracy"] <= 1 for value in result["scores"].values())


def test_invalid_inputs_and_insufficient_data_are_explicit():
    data = prices([10] * 20)
    assert evaluate_future_ema(data, min_train=5, min_test=2)["status"] == "insufficient_data"
    with pytest.raises(ValueError, match="horizon_bars"):
        evaluate_future_ema(data, horizon_bars=0)
    with pytest.raises(ValueError, match="EMA period"):
        compute_ema(data, 0)
    with pytest.raises(ValueError, match="unique and increasing"):
        evaluate_future_ema(data.iloc[::-1])


def test_backtest_starts_in_cash_and_uses_only_prior_positions():
    data = prices([100, 105, 110, 115, 120, 125])
    positions = pd.Series([0, 1, 1, 0, 0, 0], index=data.index)
    from altseason.future_ema import _backtest
    result = _backtest(data.iloc[1:], positions.shift(1).iloc[1:], 0, 0)
    assert result["trade_count"] == 2
    assert result["return"] == pytest.approx(120 / 110 - 1)
    assert result["exposure_fraction"] == pytest.approx(2 / 5)


def test_backtest_evaluates_holdout_and_does_not_reuse_future_labels():
    rng = np.random.default_rng(7)
    data = prices(100 * np.exp(np.cumsum(rng.normal(0, 0.02, 300))))
    result = evaluate_future_ema(data, horizon_bars=2, ema_period=3, holdout_start=data.index[210],
                                  min_train=40, min_test=20, backtest=True, fee_rate=0.001, slippage=0.001)
    backtest = result["backtest"]
    assert backtest["execution_delay_bars"] == 2
    assert backtest["start"] == data.index[210].isoformat()
    assert backtest["end"] == data.index[-1].isoformat()
    assert backtest["strategies"]["buy_and_hold"]["trade_count"] == 1
    assert backtest["strategies"]["buy_and_hold"]["exposure_fraction"] == 1
    assert all(0 <= strategy["max_drawdown"] <= 1 for strategy in backtest["strategies"].values())
    assert all(0 <= strategy["exposure_fraction"] <= 1 for strategy in backtest["strategies"].values())
    assert backtest["strategies"]["model"]["total_fees"] >= 0
    assert evaluate_future_ema(data, horizon_bars=2, ema_period=3, holdout_start=data.index[210],
                               min_train=40, min_test=20, end=data.index[-3],
                               backtest=True)["backtest"]["end"] == data.index[-3].isoformat()
