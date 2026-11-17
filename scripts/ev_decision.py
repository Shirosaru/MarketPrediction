#!/usr/bin/env python3
"""Decision-time expected-value gate.

At decision time, for the candidate rule "buy top-quintile 30d relative-strength alts" in the *current* BTC regime,
estimate the 30d net return distribution from history (walk-forward, no look-ahead in the regime label) and only
say GO if the lower confidence bound of expected value beats both cash and BTC after costs.

Output: Results/ev_decision.json
"""
import json
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from validate_signal import closes, top_symbols, H
from foundation.signals import classify_market_regime

COST = 0.003   # round-trip fees + slippage
Z = 1.64       # one-sided ~95% lower bound
KELLY_CAP = 0.25


def main():
    btc = closes("BTC")
    px = pd.DataFrame({s: closes(s) for s in top_symbols() if s != "BTC"})
    px = px.loc[px.index.intersection(btc.index)]
    b = btc.loc[px.index]

    rows = []
    for i in range(31, len(b) - H):
        reg = classify_market_regime(pd.DataFrame({"close": b.iloc[: i + 1].values}))["regime"]
        past = px.iloc[i] / px.iloc[i - 30] - 1
        fut = (px.iloc[i + H] / px.iloc[i] - 1)
        top = past >= past.quantile(0.8)
        sel = fut[top].dropna()
        if len(sel) < 3:
            continue
        rows.append({"date": b.index[i], "regime": reg, "net": sel.mean() - COST, "btc": b.iloc[i + H] / b.iloc[i] - 1})
    df = pd.DataFrame(rows)
    cur = classify_market_regime(pd.DataFrame({"close": b.values}))["regime"]

    out = {"current_regime": cur, "cost": COST, "by_regime": {}}
    for reg, g in df.groupby("regime"):
        # Overlapping 30d windows: effective sample is ~ days/H, not days
        n_eff = max(len(g) / H, 1.0)
        net, btc_r = g["net"], g["btc"]
        ev, se = net.mean(), net.std() / np.sqrt(n_eff)
        ev_vs_btc = (net - btc_r).mean()
        se_vs_btc = (net - btc_r).std() / np.sqrt(n_eff)
        win = float((net > 0).mean())
        avg_win, avg_loss = net[net > 0].mean(), -net[net <= 0].mean()
        kelly = max(0.0, win - (1 - win) * avg_win / avg_loss) if avg_loss and avg_loss > 0 else 0.0
        go = bool(ev - Z * se > 0 and ev_vs_btc - Z * se_vs_btc > 0)
        out["by_regime"][reg] = {"days": int(len(g)), "n_eff": round(n_eff, 1), "ev_net": round(float(ev), 4),
                                 "ev_lcb": round(float(ev - Z * se), 4), "ev_vs_btc": round(float(ev_vs_btc), 4),
                                 "ev_vs_btc_lcb": round(float(ev_vs_btc - Z * se_vs_btc), 4),
                                 "win_rate": round(win, 3), "kelly_cap": round(min(kelly, KELLY_CAP), 3), "go": go}
    out["decision"] = "GO" if out["by_regime"].get(cur, {}).get("go") else "NO-GO"
    print(json.dumps(out, indent=1))
    json.dump(out, open(os.path.join(os.path.dirname(__file__), "..", "Results", "ev_decision.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
