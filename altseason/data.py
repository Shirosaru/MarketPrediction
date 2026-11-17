"""Data loading helpers for AltSeason."""
from typing import Optional
import pandas as pd


def load_csv(path: str, date_col: Optional[str] = None) -> pd.DataFrame:
    """Load a CSV into a DataFrame and parse dates when provided.

    Expects columns like ['date','open','high','low','close','volume'] or similar.
    """
    if date_col:
        df = pd.read_csv(path, parse_dates=[date_col])
        df = df.set_index(date_col)
    else:
        df = pd.read_csv(path)
        if 'date' in df.columns:
            df['date'] = pd.to_datetime(df['date'])
            df = df.set_index('date')
    return df.sort_index()


def load_hdf(path: str, key: str = 'data') -> pd.DataFrame:
    """Load an HDF5 dataset using pandas.read_hdf."""
    return pd.read_hdf(path, key=key)


def fetch_yahoo_data(symbol: str) -> pd.DataFrame:
    """Fetch daily data from Yahoo Finance with Binance fallback."""
    import yfinance as yf
    import requests
    
    # Clean symbol for both sources
    raw_sym = symbol.replace('-USD', '').replace('USDT', '').upper()
    
    # 1. Try Yahoo Finance
    y_sym = f"{raw_sym}-USD"
    try:
        ticker = yf.Ticker(y_sym)
        df = ticker.history(period="max")
        if not df.empty:
            df.index = df.index.tz_localize(None)
            df.columns = [c.lower() for c in df.columns]
            cols = ['open', 'high', 'low', 'close', 'volume']
            existing_cols = [c for c in cols if c in df.columns]
            df = df[existing_cols]
            return df.sort_index()
    except Exception as e:
        print(f"Yahoo fetch failed for {y_sym}: {e}")

    # 2. Fallback to Binance (US)
    print(f"Attempting Binance fallback for {raw_sym}...")
    pair = f"{raw_sym}USDT"
    url = "https://api.binance.us/api/v3/klines"
    params = {'symbol': pair, 'interval': '1d', 'limit': 1000} 
    
    try:
        resp = requests.get(url, params=params, timeout=10)
        if resp.status_code == 200:
            data = resp.json()
            cols = ['timestamp', 'open', 'high', 'low', 'close', 'volume', 'close_time', 'q_vol', 'trades', 'tb_base', 'tb_quote', 'ignore']
            df = pd.DataFrame(data, columns=cols)
            df['date'] = pd.to_datetime(df['timestamp'], unit='ms')
            num_cols = ['open', 'high', 'low', 'close', 'volume']
            df[num_cols] = df[num_cols].apply(pd.to_numeric)
            df = df.set_index('date')
            return df[['open', 'high', 'low', 'close', 'volume']].sort_index()
    except Exception as e:
        print(f"Binance fallback failed for {raw_sym}: {e}")

    return pd.DataFrame()
