#!/usr/bin/env python3
"""JEPA-style go/no-go for alts vs BTC, validated walk-forward before it is allowed to gate anything.

Encoder f embeds a 30d context window; predictor g predicts the (EMA target-encoder) embedding of the next
30d window in latent space, with a variance hinge to avoid collapse. A logistic probe on f(context) then
scores P(coin beats BTC over the next 30d). Compared on a purged time split against (a) majority baseline and
(b) the same probe on raw flattened features, so we can see whether the JEPA stage adds anything.

Outputs: Results/jepa_validation.json (metrics + `validated` flag), Results/jepa_scores.csv (latest P(go) per coin).
"""
import copy
import json
import os
import numpy as np
import pandas as pd
import requests
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

BN = "https://data-api.binance.vision/api/v3"
W = 30            # context / target window and label horizon (days)
EMBARGO = 2 * W   # context+label overlap between train and test
MIN_AUC, MIN_SPREAD = 0.55, 0.0
SEED = 0
RES = os.path.join(os.path.dirname(__file__), "..", "Results")


def klines(sym):
    r = requests.get(f"{BN}/klines", params={"symbol": f"{sym}USDT", "interval": "1d", "limit": 1000}, timeout=30)
    r.raise_for_status()
    k = r.json()
    return pd.DataFrame({"close": [float(x[4]) for x in k], "vol": [float(x[7]) for x in k]},
                        index=pd.to_datetime([x[0] for x in k], unit="ms").floor("D"))


def top_symbols(n=40):
    t = requests.get(f"{BN}/ticker/24hr", timeout=30).json()
    bad = ("UP", "DOWN", "USDC", "FDUSD", "TUSD", "BUSD", "EUR", "USD1", "PAXG", "XUSD")
    t = [x for x in t if x["symbol"].endswith("USDT") and not any(b in x["symbol"][:-4] for b in bad)]
    t.sort(key=lambda x: float(x["quoteVolume"]), reverse=True)
    return [x["symbol"][:-4] for x in t[:n]]


def feats(df, btc_ret):
    r = np.log(df["close"]).diff()
    f = pd.DataFrame({
        "ret": r,
        "rel": r - btc_ret.reindex(df.index),
        "vz": (np.log1p(df["vol"]) - np.log1p(df["vol"]).rolling(30).mean()) / np.log1p(df["vol"]).rolling(30).std(),
        "dd": df["close"] / df["close"].rolling(30).max() - 1,
    })
    return f


def build(sym_frames, btc):
    """Return (X_ctx, X_tgt, y, dates, syms): context window, next window, forward rel-return label."""
    btc_ret = np.log(btc["close"]).diff()
    Xc, Xt, y, dts, sy = [], [], [], [], []
    for s, df in sym_frames.items():
        f = feats(df, btc_ret).dropna()
        a = f.values.astype(np.float32)
        idx = f.index
        for t in range(W, len(f) - W, 3):
            ctx, tgt = a[t - W:t], a[t:t + W]
            d0, d1 = idx[t - 1], idx[t + W - 1]
            if d1 not in btc.index or d0 not in btc.index:
                continue
            fwd = df["close"].loc[d1] / df["close"].loc[d0] - 1
            bfwd = btc["close"].loc[d1] / btc["close"].loc[d0] - 1
            Xc.append(ctx.ravel()); Xt.append(tgt.ravel()); y.append(float(fwd - bfwd > 0)); dts.append(d0); sy.append(s)
    return np.array(Xc), np.array(Xt), np.array(y), pd.DatetimeIndex(dts), np.array(sy)


class Enc(nn.Module):
    def __init__(self, d_in, d=32):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, 128), nn.GELU(), nn.Linear(128, d))

    def forward(self, x):
        return self.net(x)


def train_jepa(Xc, Xt, epochs=60):
    torch.manual_seed(SEED)
    mu, sd = Xc.mean(0), Xc.std(0) + 1e-6
    xc = torch.tensor((Xc - mu) / sd, dtype=torch.float32)
    xt = torch.tensor((Xt - mu) / sd, dtype=torch.float32)
    enc, pred = Enc(xc.shape[1]), nn.Sequential(nn.Linear(32, 64), nn.GELU(), nn.Linear(64, 32))
    tgt_enc = copy.deepcopy(enc)
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-2)
    for _ in range(epochs):
        for i in torch.randperm(len(xc)).split(256):
            z = enc(xc[i])
            with torch.no_grad():
                zt = tgt_enc(xt[i])
            var = torch.relu(1.0 - z.std(0)).mean() + torch.relu(1.0 - zt.std(0)).mean()
            loss = ((pred(z) - zt) ** 2).mean() + var
            opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad():
                for p, q in zip(tgt_enc.parameters(), enc.parameters()):
                    p.mul_(0.99).add_(q.detach(), alpha=0.01)
    enc.eval()
    return enc, mu, sd


def embed(enc, mu, sd, X):
    with torch.no_grad():
        return enc(torch.tensor((X - mu) / sd, dtype=torch.float32)).numpy()


def main():
    btc = klines("BTC")
    frames = {}
    for s in top_symbols():
        if s == "BTC":
            continue
        try:
            frames[s] = klines(s)
        except Exception:
            pass
    Xc, Xt, y, dts, syms = build(frames, btc)
    cut = dts.sort_values()[int(len(dts) * 0.7)]
    tr = dts < cut - pd.Timedelta(days=EMBARGO)
    te = dts >= cut
    print(f"windows: train={tr.sum()} test={te.sum()} cut={cut.date()}")

    enc, mu, sd = train_jepa(Xc[tr], Xt[tr])
    Ztr, Zte = embed(enc, mu, sd, Xc[tr]), embed(enc, mu, sd, Xc[te])
    jepa = LogisticRegression(C=0.1, max_iter=500).fit(Ztr, y[tr])
    p_te = jepa.predict_proba(Zte)[:, 1]

    raw_mu, raw_sd = Xc[tr].mean(0), Xc[tr].std(0) + 1e-6
    raw = LogisticRegression(C=0.1, max_iter=500).fit((Xc[tr] - raw_mu) / raw_sd, y[tr])
    p_raw = raw.predict_proba((Xc[te] - raw_mu) / raw_sd)[:, 1]

    yt = y[te]
    base = float(max(y[tr].mean(), 1 - y[tr].mean()))
    base_acc = float(np.mean((yt > 0.5) == (y[tr].mean() >= 0.5)))

    def stats(p):
        go = p > 0.5
        return {"auc": float(roc_auc_score(yt, p)), "acc": float(np.mean(go == (yt > 0.5))),
                "go_hit_rate": float(yt[go].mean()) if go.any() else None,
                "nogo_hit_rate": float(yt[~go].mean()) if (~go).any() else None,
                "go_share": float(go.mean())}

    out = {"cut": str(cut.date()), "n_train": int(tr.sum()), "n_test": int(te.sum()), "baseline_acc": base_acc,
           "test_base_rate_outperform_btc": float(yt.mean()), "jepa": stats(p_te), "raw_logit": stats(p_raw)}
    spread = (out["jepa"]["go_hit_rate"] or 0) - (out["jepa"]["nogo_hit_rate"] or 0)
    out["jepa"]["go_minus_nogo_hit_rate"] = spread
    out["validated"] = bool(out["jepa"]["auc"] >= MIN_AUC and spread > MIN_SPREAD and out["jepa"]["acc"] > base_acc + 0.02
                            and out["jepa"]["auc"] > out["raw_logit"]["auc"])
    print(json.dumps(out, indent=1))
    os.makedirs(RES, exist_ok=True)
    json.dump(out, open(os.path.join(RES, "jepa_validation.json"), "w"), indent=1)

    # Refit on everything for latest-window scoring (only used downstream if validated)
    enc, mu, sd = train_jepa(Xc, Xt)
    clf = LogisticRegression(C=0.1, max_iter=500).fit(embed(enc, mu, sd, Xc), y)
    btc_ret = np.log(btc["close"]).diff()
    rows = []
    for s, df in frames.items():
        f = feats(df, btc_ret).dropna()
        if len(f) >= W:
            z = embed(enc, mu, sd, f.values[-W:].astype(np.float32).ravel()[None])
            rows.append({"symbol": s.upper(), "jepa_p_go": float(clf.predict_proba(z)[0, 1])})
    pd.DataFrame(rows).to_csv(os.path.join(RES, "jepa_scores.csv"), index=False)


if __name__ == "__main__":
    main()
