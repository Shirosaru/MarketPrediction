import pandas as pd
import numpy as np
import argparse
import sys
from datetime import datetime

# Adjust path to ensure we can import from the package
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from altseason.features_gmma import compute_gmma_features
from altseason.ensemble import Ensemble
from altseason.run import build_target

def load_and_process_data(filepath):
    print(f"Loading data from {filepath}...")
    # Load minute data
    # Support CSV and Parquet inputs
    if filepath.endswith('.parquet') or filepath.endswith('.parq'):
        df = pd.read_parquet(filepath)
    else:
        try:
            df = pd.read_csv(filepath, on_bad_lines='skip', encoding='utf-8')
        except Exception:
            # Fallback for different encodings or older pandas
            df = pd.read_csv(filepath, error_bad_lines=False, encoding='latin1')
    
    # Check column names
    # Usually: timestamp, open, high, low, close, volume...
    # Rename if necessary
    df.columns = [c.lower() for c in df.columns]
    
    if 'timestamp' in df.columns:
        # Check if timestamp is likely unix (int/float) or string date
        # If it's 2012-01-01..., to_datetime with unit='s' fails.
        # We try automatic inference first.
        try:
             df['date'] = pd.to_datetime(df['timestamp'])
        except Exception:
             # Fallback to assumming it is seconds if it looks numeric but failed default
             df['date'] = pd.to_datetime(df['timestamp'], unit='s')
             
        df = df.set_index('date')
    elif 'date' in df.columns:
        df['date'] = pd.to_datetime(df['date'])
        df = df.set_index('date')
        
    print("Resampling to daily...")
    # Build an aggregation mapping based on available columns so we can handle
    # parquet files that only contain `close` and `vol`/`volume`.
    cols = set(df.columns)
    agg_map = {}
    if {'open', 'high', 'low', 'close', 'volume'}.issubset(cols):
        agg_map = {
            'open': 'first',
            'high': 'max',
            'low': 'min',
            'close': 'last',
            'volume': 'sum'
        }
    else:
        # Fallbacks for slimmer schemas
        if 'open' in cols:
            agg_map['open'] = 'first'
        if 'high' in cols:
            agg_map['high'] = 'max'
        if 'low' in cols:
            agg_map['low'] = 'min'
        if 'close' in cols:
            agg_map['close'] = 'last'
        # support 'vol' as used in MarketData parquet files
        if 'volume' in cols:
            agg_map['volume'] = 'sum'
        elif 'vol' in cols:
            agg_map['vol'] = 'sum'

    if not agg_map:
        raise ValueError(f"No aggregatable price/volume columns found in {filepath}: {sorted(list(cols))}")

    df_daily = df.resample('1D').agg(agg_map).dropna()

    # Normalize column names: ensure we have open,high,low,close,volume
    if 'close' not in df_daily.columns and 'last' in df_daily.columns:
        df_daily = df_daily.rename(columns={'last': 'close'})

    # If only 'vol' existed, rename to 'volume'
    if 'vol' in df_daily.columns and 'volume' not in df_daily.columns:
        df_daily = df_daily.rename(columns={'vol': 'volume'})

    # If OHLC missing, fill with close as conservative fallback
    for c in ('open', 'high', 'low'):
        if c not in df_daily.columns and 'close' in df_daily.columns:
            df_daily[c] = df_daily['close']

    # Ensure final column order
    expected = ['open', 'high', 'low', 'close', 'volume']
    for c in expected:
        if c not in df_daily.columns:
            df_daily[c] = np.nan

    return df_daily[expected].dropna()

def train_models(df, horizons_months=list(range(1, 19))):
    print("Computing GMMA features...")
    df_feats = compute_gmma_features(df)
    
    results = {}
    
    for m in horizons_months:
        days = int(m * 30)
        print(f"\n--- Training for {m} months ({days} days) horizon ---")
        
        target = build_target(df_feats, days)
        data = df_feats.join(target.rename('target')).dropna()
        
        # Require a minimum number of samples to train; default is 100
        min_samples = train_models.min_samples if hasattr(train_models, 'min_samples') else 100
        if len(data) < min_samples:
            print(f"Not enough data for {m}m horizon (have={len(data)}, need={min_samples})")
            continue
            
        X = data.drop(columns=['target', 'close'])
        numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
        X = X[numeric_cols]
        y = data['target'].values
        
        # Train/Test Split (Time series split)
        train_size = int(len(X) * 0.8)
        # Embargo `days` rows: labels look `days` ahead, so adjacent train/test rows share outcomes
        X_train, X_test = X.iloc[:max(train_size - days, 1)], X.iloc[train_size:]
        y_train, y_test = y[:max(train_size - days, 1)], y[train_size:]
        
        model = Ensemble(n_members=5) # More members for robust training
        model.fit(X_train, y_train)
        
        # Evaluate
        preds = model.predict(X_test)
        
        # Metrics
        mse = np.mean((preds - y_test)**2)
        direction_acc = np.mean(np.sign(preds) == np.sign(y_test))
        
        print(f"MSE: {mse:.4f}")
        print(f"Directional Accuracy: {direction_acc:.2%}")
        
        # Save model
        import joblib
        import os
        os.makedirs('models', exist_ok=True)
        model_path = f"models/gmma_model_{m}m.pkl"
        joblib.dump(model, model_path)
        print(f"Saved model to {model_path}")
        
        results[f"{m}m"] = {
            'model': model,
            'mse': mse,
            'accuracy': direction_acc
        }
        
    return results

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', required=True, help="Path to historical CSV")
    parser.add_argument('--horizons', default=None, help="Comma-separated list of months (default: 1-18)")
    parser.add_argument('--min-samples', type=int, default=100, help='Minimum training samples required (default: 100)')
    parser.add_argument('--info-only', action='store_true', help='Print resampled daily length and exit')
    args = parser.parse_args()
    
    if args.info_only:
        import sys
        devnull = open(os.devnull, 'w')
        old_stdout = sys.stdout
        try:
            sys.stdout = devnull
            df = load_and_process_data(args.data)
        finally:
            sys.stdout = old_stdout
            devnull.close()
        print(len(df))
        return

    df = load_and_process_data(args.data)
    
    if args.horizons:
        horizons = [int(h) for h in args.horizons.split(',')]
        # attach configured min_samples to function for use inside
        train_models.min_samples = args.min_samples
        results = train_models(df, horizons_months=horizons)
    else:
        train_models.min_samples = args.min_samples
        results = train_models(df)
    
    print("\n=== Final Summary ===")
    for k, v in results.items():
        print(f"Horizon {k}: Acc={v['accuracy']:.2%} MSE={v['mse']:.4f}")

if __name__ == '__main__':
    main()
