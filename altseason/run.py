"""Small CLI runner demonstrating the pipeline."""
import argparse
import json
import pandas as pd
import numpy as np

from .data import load_csv, load_hdf, fetch_yahoo_data
from .features import compute_features, build_target
from .ensemble import Ensemble
from .backtest import backtest_signals, recommend_trades


def run_pipeline(data_ptr: str, horizons_months: list = [6], holdings: dict = None):
    # load data
    if data_ptr.endswith('.h5') or data_ptr.endswith('.hdf'):
        df = load_hdf(data_ptr)
    elif data_ptr.endswith('.csv'):
        df = load_csv(data_ptr)
    else:
        # assume symbol
        df = fetch_yahoo_data(data_ptr)

    # ensure `close` exists
    if 'close' not in df.columns:
        for c in ['Close', 'close_price', 'price']:
            if c in df.columns:
                df['close'] = df[c]
                break

    feats = compute_features(df)
    
    results = {}
    
    for months in horizons_months:
        horizon_days = int(months * 30)
        target = build_target(feats, horizon_days)

        # align and drop NA
        data = feats.join(target.rename('target')).dropna()
        if len(data) < 50:
             results[f"{months}m"] = {"error": "Not enough data"}
             continue

        X = data.drop(columns=['target', 'close'])
        # keep numeric columns only (drop Date/Symbol or other object columns)
        numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
        X = X[numeric_cols]
        y = data['target'].values

        # train simple ensemble on all available history except last point
        ens = Ensemble(n_members=3)
        ens.fit(X, y)

        # predict on most recent row
        X_last = X.iloc[[-1]]
        pred = ens.predict(X_last)[0]
        
        action = recommend_trades(pred, threshold_buy=0.15, threshold_sell=-0.05)
        
        results[f"{months}m"] = {
            'predicted_return': float(pred),
            'action': action,
        }

    return results

    return {
        'predicted_return': float(pred),
        'action': action,
        'backtest_final_value': float(final),
        'history_len': len(hist),
        'suggestion': suggestion,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', required=True)
    p.add_argument('--horizons', default="1,3,6,9,12,18", help="Comma separated months")
    p.add_argument('--holdings', default=None, help='JSON string or path to JSON file with holdings')
    args = p.parse_args()

    holdings = None
    if args.holdings:
        try:
            holdings = json.loads(args.holdings)
        except Exception:
            with open(args.holdings, 'r') as f:
                holdings = json.load(f)

    horizons = [int(h) for h in args.horizons.split(',')]
    out = run_pipeline(args.data, horizons, holdings)
    print('Result:')
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
