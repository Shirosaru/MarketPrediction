"""Feature engineering for altcoin long-horizon signals."""
from typing import Optional
import pandas as pd


def compute_features(df: pd.DataFrame, windows=(7, 30, 90)) -> pd.DataFrame:
    """Compute a small set of rolling features.

    Requires a `close` column.
    Returns a new DataFrame with feature columns.
    """
    df = df.copy()
    if 'close' not in df.columns:
        # try common alt names
        for c in ['Close', 'adj_close', 'price']:
            if c in df.columns:
                df['close'] = df[c]
                break
    df['return_1d'] = df['close'].pct_change()
    for w in windows:
        df[f'ma_{w}'] = df['close'].rolling(w).mean()
        df[f'mom_{w}'] = df['close'] / df['close'].shift(w) - 1.0
        df[f'vol_{w}'] = df['return_1d'].rolling(w).std()

    # MACD-like
    ema12 = df['close'].ewm(span=12).mean()
    ema26 = df['close'].ewm(span=26).mean()
    df['macd'] = ema12 - ema26

    # drop rows with NA
    return df.dropna()


def build_target(df: pd.DataFrame, horizon_days: int = 180) -> pd.Series:
    """Construct a forward return target at `horizon_days` ahead.

    Returns a series of future returns: (close_t+h / close_t) - 1
    """
    return df['close'].shift(-horizon_days) / df['close'] - 1.0
