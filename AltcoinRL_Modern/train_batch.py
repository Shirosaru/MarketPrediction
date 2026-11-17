"""Batch RL trainer for altcoins.

Usage:
  python train_batch.py --data-dir ../MarketData/market_data_v4 --timesteps 20000 --limit 5

This script converts per-coin parquet files to temporary CSVs and calls train.py for each.
Requires pyarrow or fastparquet for reading parquet.
"""
import os
import argparse
import subprocess
import tempfile
import pandas as pd


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data-dir', required=True, help='Directory with per-coin parquet files')
    p.add_argument('--timesteps', type=int, default=20000)
    p.add_argument('--limit', type=int, default=None)
    p.add_argument('--coins', type=str, default=None, help='Comma-separated list of coin symbols to train')
    args = p.parse_args()

    base_dir = os.path.dirname(os.path.abspath(__file__))
    checkpoints_dir = os.path.join(base_dir, 'checkpoints')
    os.makedirs(checkpoints_dir, exist_ok=True)

    files = sorted([f for f in os.listdir(args.data_dir) if f.endswith('.parquet')])
    if args.coins:
        wanted = set([s.strip().upper() for s in args.coins.split(',')])
        files = [f for f in files if f.split('_')[0].upper() in wanted]
    if args.limit:
        files = files[:args.limit]

    for fn in files:
        path = os.path.join(args.data_dir, fn)
        symbol = fn.split('_')[0]
        print(f"Preparing RL train for {symbol} from {path}...")
        try:
            df = pd.read_parquet(path)
        except Exception as e:
            print(f"Failed to read parquet {path}: {e}")
            continue

        # Normalize column names and ensure required OHLCV columns exist for GMMA features
        df.columns = [c.lower() for c in df.columns]
        if 'close' not in df.columns and 'price' in df.columns:
            df['close'] = df['price']
        # volume field may be 'vol'
        if 'volume' not in df.columns and 'vol' in df.columns:
            df['volume'] = df['vol']

        # Fill open/high/low from close if missing (daily parquet often only has close)
        for c in ('open', 'high', 'low'):
            if c not in df.columns and 'close' in df.columns:
                df[c] = df['close']

        # Drop non-numeric/string identifier columns that break the env observation
        if 'symbol' in df.columns:
            df = df.drop(columns=['symbol'])
        # Also drop any other object dtype columns
        obj_cols = df.select_dtypes(include=['object']).columns.tolist()
        if obj_cols:
            df = df.drop(columns=obj_cols)

        # Write temp CSV
        with tempfile.NamedTemporaryFile(suffix='.csv', delete=False) as tf:
            tmp_path = tf.name
        df.to_csv(tmp_path, index=False)

        out_name = f"{symbol}_rl_model"
        output_path = os.path.join(checkpoints_dir, out_name)
        cmd = [
            'python', 'AltcoinRL_Modern/train.py',
            '--data', tmp_path,
            '--timesteps', str(args.timesteps),
            '--output', output_path
        ]
        print('Running:', ' '.join(cmd))
        try:
            subprocess.run(cmd, check=True)
        except subprocess.CalledProcessError as e:
            print(f"Training failed for {symbol}: {e}")
        finally:
            try:
                os.remove(tmp_path)
            except Exception:
                pass

if __name__ == '__main__':
    main()
