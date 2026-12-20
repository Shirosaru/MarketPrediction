"""Paper-only walk-forward evaluation of BTC-relative forecasts."""

import argparse
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from altseason.decision_research import FEATURES, MODEL_VERSION, prepare_price_features


def _scores(predictions, outcomes):
    probabilities = np.asarray(predictions, dtype=float)
    labels = np.asarray(outcomes, dtype=float)
    bins = []
    for lower in np.arange(0, 1, 0.2):
        upper = lower + 0.2
        mask = (probabilities >= lower) & (probabilities < upper if upper < 1 else probabilities <= 1)
        if mask.any():
            bins.append({"lower": round(float(lower), 1), "upper": round(float(upper), 1),
                         "count": int(mask.sum()), "mean_probability": float(probabilities[mask].mean()),
                         "outcome_rate": float(labels[mask].mean())})
    return {"brier": float(np.mean((probabilities - labels) ** 2)),
            "directional_accuracy": float(np.mean((probabilities > 0.5) == labels)),
            "calibration_bins": bins}


def walk_forward(prices, symbol, as_of, holdout_start, horizon=30, min_train=60, fold_days=30):
    """Evaluate expanding-window models without using labels unavailable at each fold."""
    if min_train < 2 or fold_days < 1:
        raise ValueError("min_train must be at least 2 and fold_days must be positive")
    symbol, cutoff, _, labeled = prepare_price_features(prices, symbol, as_of, horizon)
    holdout = pd.Timestamp(holdout_start)
    holdout = holdout.tz_localize("UTC") if holdout.tzinfo is None else holdout.tz_convert("UTC")
    if holdout != holdout.normalize() or holdout >= cutoff.normalize():
        raise ValueError("holdout_start must be a UTC date before as_of")
    result = {"symbol": symbol, "horizon_days": horizon, "as_of": cutoff.isoformat(),
              "holdout_start": holdout.isoformat(), "model_version": MODEL_VERSION,
              "mode": "paper_only", "fold_days": fold_days, "min_train": min_train, "periods": {}}
    if labeled.empty:
        result["status"] = "insufficient_data"
        return result

    first_test = labeled.index[0] + pd.Timedelta(days=horizon + min_train)
    periods = (("development", first_test, holdout), ("holdout", holdout, cutoff.normalize()))
    for name, start, end in periods:
        folds = []
        all_predictions = {"model": [], "base_rate": [], "momentum": []}
        all_outcomes = []
        test_dates = []
        while start < end:
            fold_end = min(start + pd.Timedelta(days=fold_days), end)
            train = labeled[labeled.index + pd.Timedelta(days=horizon) < start]
            test = labeled[(labeled.index >= start) & (labeled.index < fold_end)]
            if name == "development":
                test = test[test.index + pd.Timedelta(days=horizon) < holdout]
            fold = {"start": start.isoformat(), "end_exclusive": fold_end.isoformat(),
                    "train_count": len(train), "test_count": len(test)}
            if train.empty or len(train) < min_train:
                fold["status"] = "insufficient_training_data"
            elif train["label"].nunique() < 2:
                fold["status"] = "single_training_class"
            elif test.empty:
                fold["status"] = "no_matured_test_labels"
            else:
                model = LogisticRegression(max_iter=1000, random_state=0)
                model.fit(train[FEATURES], train["label"])
                predictions = model.predict_proba(test[FEATURES])[:, 1]
                base_rate = np.full(len(test), train["label"].mean())
                momentum = (test["asset_30d"] > test["btc_30d"]).astype(float).to_numpy()
                outcomes = test["label"].to_numpy()
                fold.update({"status": "evaluated",
                             "last_train_label_date": (train.index[-1] + pd.Timedelta(days=horizon)).isoformat(),
                             "last_test_label_date": (test.index[-1] + pd.Timedelta(days=horizon)).isoformat(),
                             "model_brier": float(np.mean((predictions - outcomes) ** 2)),
                             "baseline_brier": float(np.mean((base_rate - outcomes) ** 2))})
                for key, values in (("model", predictions), ("base_rate", base_rate), ("momentum", momentum)):
                    all_predictions[key].extend(values)
                all_outcomes.extend(outcomes)
                test_dates.extend(test.index)
            folds.append(fold)
            start = fold_end
        period = {"folds": folds, "evaluated_count": len(all_outcomes)}
        if all_outcomes:
            period["scores"] = {key: _scores(values, all_outcomes) for key, values in all_predictions.items()}
            selected = []
            last_date = None
            for i, date in enumerate(test_dates):
                if last_date is None or date > last_date + pd.Timedelta(days=horizon):
                    selected.append(i)
                    last_date = date
            outcomes = np.asarray(all_outcomes)[selected]
            period["non_overlapping"] = {
                "count": len(selected),
                "first_feature_date": test_dates[selected[0]].isoformat(),
                "last_feature_date": test_dates[selected[-1]].isoformat(),
                "scores": {key: _scores(np.asarray(values)[selected], outcomes)
                           for key, values in all_predictions.items()},
            }
        else:
            period["status"] = "insufficient_data"
        result["periods"][name] = period
    result["status"] = "evaluated" if all(result["periods"][p]["evaluated_count"] for p in result["periods"]) else "insufficient_data"
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prices_csv", help="CSV with UTC daily date, symbol and close columns")
    parser.add_argument("symbol", help="Altcoin ticker to compare against BTC")
    parser.add_argument("--as-of", required=True, help="UTC evaluation date; current day's bar is excluded")
    parser.add_argument("--holdout-start", required=True, help="UTC date reserved for final evaluation")
    parser.add_argument("--horizon", type=int, default=30)
    parser.add_argument("--min-train", type=int, default=60)
    parser.add_argument("--fold-days", type=int, default=30)
    args = parser.parse_args()
    result = walk_forward(pd.read_csv(args.prices_csv), args.symbol, args.as_of, args.holdout_start,
                          args.horizon, args.min_train, args.fold_days)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
