
"""
foundation.normalization
-----------------------
Provides functions for feature normalization, log transforms, and z-score computation.

Responsibilities:
- Apply log transforms to skewed features
- Compute rolling/static/cross-sectional z-scores
"""

import pandas as pd
import numpy as np
from typing import List, Optional

def log_transform(df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
    """
    Apply log(1 + x) transformation to specified columns to handle skewness.
    Args:
        df (pd.DataFrame): Input DataFrame
        columns (List[str]): Columns to transform
    Returns:
        pd.DataFrame: Transformed DataFrame
    """
    df = df.copy()
    for col in columns:
        if col in df.columns:
            # Handle negative values if any (though mcap/vol should be positive)
            df[col] = np.log1p(df[col].clip(lower=0))
    return df

def compute_zscore(df: pd.DataFrame, columns: List[str], window: Optional[int] = None) -> pd.DataFrame:
    """
    Compute rolling or static Z-scores for specified columns.
    If window is None, computes Z-score over the entire provided historical period.
    Args:
        df (pd.DataFrame): Input DataFrame
        columns (List[str]): Columns to z-score
        window (int, optional): Rolling window size
    Returns:
        pd.DataFrame: DataFrame with z-score columns
    """
    df = df.copy()
    for col in columns:
        if col in df.columns:
            if window:
                rolling = df[col].rolling(window=window, min_periods=window//2)
                df[f'{col}_z'] = (df[col] - rolling.mean()) / rolling.std()
            else:
                df[f'{col}_z'] = (df[col] - df[col].mean()) / df[col].std()
    return df

def compute_cross_sectional_zscore(df_all: pd.DataFrame, date_col: str, columns: List[str]) -> pd.DataFrame:
    """
    Compute cross-sectional Z-scores for each timestamp.
    df_all should contain data for multiple symbols with a common date_col.
    """
    def zscore_func(x):
        return (x - x.mean()) / x.std() if x.std() > 0 else 0

    df_result = df_all.copy()
    for col in columns:
        if col in df_all.columns:
            df_result[f'{col}_cs_z'] = df_all.groupby(date_col)[col].transform(zscore_func)
            
    return df_result

def normalize_features(df: pd.DataFrame, feature_cols: List[str], window: int = 30) -> pd.DataFrame:
    """Standard pipeline: Log transform -> Rolling Z-score."""
    df = df.copy()
    
    # Identify skewed columns for log transform
    skewed_keywords = ['mcap', 'vol', 'volume', 'supply', 'fdv', 'twitter', 'reddit', 'commits']
    skewed_cols = [c for c in feature_cols if any(kw in c.lower() for kw in skewed_keywords)]
    
    df = log_transform(df, skewed_cols)
    
    # Compute rolling Z-scores for trend relative to own history
    df = compute_zscore(df, feature_cols, window=window)
    
    return df

def apply_cross_sectional_filters(df_all: pd.DataFrame, date_col: str, metric: str, top_p: float = 0.2) -> pd.DataFrame:
    """
    Filter for the top P percentile of a metric cross-sectionally.
    Useful for filtering the universe based on relative strength/growth.
    """
    df_all = df_all.copy()
    df_all[f'{metric}_rank'] = df_all.groupby(date_col)[metric].rank(pct=True)
    return df_all[df_all[f'{metric}_rank'] > (1 - top_p)]
