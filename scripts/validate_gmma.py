#!/usr/bin/env python3
"""Purged out-of-sample check of the GMMA ensemble vs. a naive baseline.

Per coin: train on the first 60% of days minus a `horizon` embargo (labels overlap forward by
`horizon` days, which inflates the 80/20 split in train_gmma.py), test on the last 40%.
Output: Results/gmma_validation.csv, which screen.py uses to gate model signals.
"""
import os
import sys
import warnings
import numpy as np
import pandas as pd
import requests

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from altseason.features_gmma import compute_gmma_features
from altseason.features import build_target
from altseason.ensemble import Ensemble

BN = "https://data-api.binance.vision/api/v3"
COINS = ["BTC", "ETH", "SOL", "XRP", "ADA", "AVAX", "LINK", "DOGE", "DOT", "LTC", "ATOM", "NEAR", "UNI", "AAVE", "ARB"]
HORIZONS = {"1m": 30, "3m": 90}


def ohlcv(sym):
    r = requests.get(f"{BN}/klines", params={"symbol": f"{sym}USDT", "interval": "1d", "limit": 1000}, timeout=30)
    r.raise_for_status()
    k = r.json()
    return pd.DataFrame({"open": [float(x[1]) for x in k], "high": [float(x[2]) for x in k], "low": [float(x[3]) for x in k],
                         "close": [float(x[4]) for x in k], "volume": [float(x[5]) for x in k]},
                        index=pd.to_datetime([x[0] for x in k], unit="ms").floor("D"))


def main():
    rows = []
    for sym in COINS:
        try:
            feats = compute_gmma_features(ohlcv(sym))
        except Exception as e:
            print(f"skip {sym}: {e}")
            continue
        for name, h in HORIZONS.items():
            data = feats.join(build_target(feats, h).rename("target")).dropna()
            if len(data) < 250:
                continue
            X = data.drop(columns=["target", "close"]).select_dtypes(include=[np.number])
            y = data["target"].values
            cut = int(len(X) * 0.6)
            tr = slice(0, max(cut - h, 1))
            ens = Ensemble(n_members=3)
            ens.fit(X.iloc[tr], y[tr])
            p, yt = ens.predict(X.iloc[cut:]), y[cut:]
            base_up = float(np.mean(y[tr] > 0))  # always predict the training-majority direction
            base_acc = float(np.mean((yt > 0) == (base_up >= 0.5)))
            rows.append({"symbol": sym, "horizon": name, "n_test": len(yt),
                         "acc": float(np.mean(np.sign(p) == np.sign(yt))), "baseline_acc": base_acc,
                         "corr": float(np.corrcoef(p, yt)[0, 1]) if np.std(p) > 0 else 0.0,
                         "pred_abs_mean": float(np.abs(p).mean()), "real_abs_mean": float(np.abs(yt).mean())})
            print(rows[-1])
    df = pd.DataFrame(rows)
    df["edge"] = df["acc"] - df["baseline_acc"]
    summ = df.groupby("horizon").agg(coins=("symbol", "size"), acc=("acc", "mean"), baseline=("baseline_acc", "mean"),
                                     edge=("edge", "mean"), corr=("corr", "mean"),
                                     pred_abs=("pred_abs_mean", "mean"), real_abs=("real_abs_mean", "mean")).round(3)
    print(summ.to_string())
    out = os.path.join(os.path.dirname(__file__), "..", "Results", "gmma_validation.csv")
    df.to_csv(out, index=False)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
