#!/usr/bin/env python3
"""Walk-forward check: does 30d relative strength vs BTC predict the next 30d relative return, by BTC regime?

Uses Binance public daily klines (no key). Output: Results/signal_validation.csv
"""
import os
import sys
import numpy as np
import pandas as pd
import requests

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from foundation.signals import classify_market_regime

BN = "https://data-api.binance.vision/api/v3"
LIMIT = 1000
H = 30


def closes(sym):
    r = requests.get(f"{BN}/klines", params={"symbol": f"{sym}USDT", "interval": "1d", "limit": LIMIT}, timeout=30)
    r.raise_for_status()
    k = r.json()
    return pd.Series([float(x[4]) for x in k], index=pd.to_datetime([x[0] for x in k], unit="ms").floor("D"))


def top_symbols(n=60):
    t = requests.get(f"{BN}/ticker/24hr", timeout=30).json()
    t = [x for x in t if x["symbol"].endswith("USDT") and not any(s in x["symbol"] for s in ("UP", "DOWN", "USDC", "FDUSD", "TUSD", "BUSD", "EUR"))]
    t.sort(key=lambda x: float(x["quoteVolume"]), reverse=True)
    return [x["symbol"][:-4] for x in t[:n]]


def main():
    btc = closes("BTC")
    px = {}
    for s in top_symbols():
        if s == "BTC":
            continue
        try:
            px[s] = closes(s)
        except Exception:
            continue
    px = pd.DataFrame(px)
    px = px.loc[px.index.intersection(btc.index)]
    b = btc.loc[px.index]

    # Regime on each date, from BTC's trailing 30d path (same rule the pipeline uses)
    regimes = {}
    for i in range(31, len(b) - H):
        regimes[b.index[i]] = classify_market_regime(pd.DataFrame({"close": b.iloc[: i + 1].values}))["regime"]

    rows = []
    for d, reg in regimes.items():
        i = b.index.get_loc(d)
        past = px.iloc[i] / px.iloc[i - 30] - 1
        fut = px.iloc[i + H] / px.iloc[i] - 1
        rel_past = past - (b.iloc[i] / b.iloc[i - 30] - 1)
        rel_fut = fut - (b.iloc[i + H] / b.iloc[i] - 1)
        m = pd.concat([rel_past, rel_fut, fut], axis=1, keys=["p", "f", "abs"]).dropna()
        if len(m) < 20:
            continue
        top = m["p"] >= m["p"].quantile(0.8)
        rows.append({"date": d, "regime": reg, "ic": m["p"].corr(m["f"], method="spearman"),
                     "top_quintile_rel_fut": m.loc[top, "f"].mean(), "top_quintile_abs_fut": m.loc[top, "abs"].mean()})

    df = pd.DataFrame(rows)
    out = df.groupby("regime").agg(days=("ic", "size"), mean_ic=("ic", "mean"),
                                   top_rel_vs_btc=("top_quintile_rel_fut", "mean"),
                                   top_abs_return=("top_quintile_abs_fut", "mean")).round(4)
    print(out.to_string())
    path = os.path.join(os.path.dirname(__file__), "..", "Results", "signal_validation.csv")
    out.to_csv(path)
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
