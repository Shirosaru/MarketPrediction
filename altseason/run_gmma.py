import argparse
import json
import pandas as pd
import numpy as np

from .data import load_csv, load_hdf, fetch_yahoo_data
from .features_gmma import compute_gmma_features
from .run import build_target, Ensemble, backtest_signals, recommend_trades

def run_pipeline_gmma(data_ptr, horizons_months: list = [6], holdings: dict = None, models_dir: str = None):
    # load data
    if isinstance(data_ptr, pd.DataFrame):
        df = data_ptr.copy()
    elif data_ptr.endswith('.h5') or data_ptr.endswith('.hdf'):
        df = load_hdf(data_ptr)
    elif data_ptr.endswith('.csv'):
        df = load_csv(data_ptr)
    else:
        df = fetch_yahoo_data(data_ptr)

    # ensure `close` exists
    if 'close' not in df.columns:
        if 'Close' in df.columns: df['close'] = df['Close']
    
    # Use GMMA features
    feats = compute_gmma_features(df)
    
    if feats.empty:
         return {h: {"error": "Feature computation returned empty"} for h in horizons_months}
    
    results = {}
    
    for months in horizons_months:
        horizon_days = int(months * 30)
        target = build_target(feats, horizon_days)

        # align and drop NA for training data
        data = feats.join(target.rename('target')).dropna()

        if len(data) < 50:
             # If strictly training, we need data. If predicting, we might be okay if we have features?
             # But we generally need historical context for features (rolling windows).
             if models_dir: 
                 # If we have a model, we can try to predict even if we don't have enough labeled data for training
                 pass
             else:
                 results[f"{months}m"] = {"error": "Not enough data"}
                 continue

        X_train = data.drop(columns=['target', 'close']) # aligning with target for training/testing
        numeric_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
        X_train = X_train[numeric_cols]
        y_train = data['target'].values
        
        # Prepare latest sample for prediction (using latest features, ignoring target availability)
        # We need raw features
        X_full = feats.copy()
        for c in X_full.columns:
            if c not in numeric_cols:
                 X_full = X_full.drop(columns=[c])
        # Ensure we haven't dropped rows due to target shifting
        X_last = X_full.iloc[[-1]]
        
        # Load model or train
        ens = None
        if models_dir:
            import joblib
            import os
            model_path = os.path.join(models_dir, f"gmma_model_{months}m.pkl")
            if os.path.exists(model_path):
                ens = joblib.load(model_path)
            else:
                results[f"{months}m"] = {"error": f"Model not found: {model_path}"}
                continue
        else:
            # train fresh (fallback)
            if len(X_train) < 50:
                 results[f"{months}m"] = {"error": "Not enough data (train)"}
                 continue
            ens = Ensemble(n_members=3)
            ens.fit(X_train, y_train)

        # predict on most recent
        pred = ens.predict(X_last)[0]
        
        action = recommend_trades(pred, threshold_buy=0.15, threshold_sell=-0.05)
        
        results[f"{months}m"] = {
            'predicted_return': float(pred),
            'action': action,
        }

    return results

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', required=True)
    p.add_argument('--horizons', default="1,3,6,9,12,18", help="Comma separated months")
    p.add_argument('--models-dir', default=None, help="Directory to load pre-trained models from")
    args = p.parse_args()

    horizons = [int(h) if '.' not in h else float(h) for h in args.horizons.split(',')]
    out = run_pipeline_gmma(args.data, horizons, models_dir=args.models_dir)
    print('Result:')
    print(json.dumps(out, indent=2))

if __name__ == '__main__':
    main()
