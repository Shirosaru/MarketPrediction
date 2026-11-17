
"""
foundation.signals
------------------
Provides functions to compute technical and fundamental signals for crypto assets.

Responsibilities:
- Compute on-chain momentum, supply dynamics, and other composite scores
- Provide features for ranking and modeling
"""

import pandas as pd
import numpy as np
from typing import Dict, List

def compute_onchain_momentum(df: pd.DataFrame) -> pd.Series:
    """
    Computes a composite 'On-Chain Momentum Score'.
    Uses volume acceleration, market cap growth, and turnover.
    Args:
        df (pd.DataFrame): DataFrame with columns ['close', 'vol', 'mcap']
    Returns:
        pd.Series: Momentum score (0-100 scale)
    """
    if df.empty or 'close' not in df.columns:
        return pd.Series()

    # 1. Price Momentum (short/medium term)
    ret_7d = df['close'].pct_change(7)
    ret_30d = df['close'].pct_change(30)
    
    # 2. Volume Acceleration
    vol_7d_avg = df['vol'].rolling(7).mean()
    vol_30d_avg = df['vol'].rolling(30).mean()
    vol_accel = vol_7d_avg / vol_30d_avg
    
    # 3. Turnover (Volume / Mcap)
    turnover = df['vol'] / df['mcap'].replace(0, np.nan)
    turnover_z = (turnover - turnover.rolling(30).mean()) / turnover.rolling(30).std()

    # Composite Score (normalized roughly 0-100)
    # Weighting: 40% Volume Accel, 30% Price Momentum, 30% Turnover Change
    score = (
        0.40 * np.clip(vol_accel, 0, 3) / 3 + 
        0.30 * np.clip(ret_7d, -0.2, 0.5) / 0.5 + 
        0.30 * np.clip(turnover_z, -2, 2) / 4 + 0.5
    ) * 100
    
    return score.fillna(0)

def classify_market_regime(btc_df: pd.DataFrame) -> Dict:
    """Classify BTC as 'trend_up', 'trend_down' or 'chop' from 30d net move vs. path length."""
    if btc_df is None or len(btc_df) < 31:
        return {'regime': 'unknown', 'efficiency': 0.0, 'ret_30d': 0.0}
    c = btc_df['close'].iloc[-31:]
    net = c.iloc[-1] / c.iloc[0] - 1
    path = c.pct_change().abs().sum()
    efficiency = abs(net) / path if path > 0 else 0.0  # Kaufman efficiency ratio
    if efficiency < 0.25 or abs(net) < 0.08:
        regime = 'chop'
    else:
        regime = 'trend_up' if net > 0 else 'trend_down'
    return {'regime': regime, 'efficiency': round(float(efficiency), 3), 'ret_30d': round(float(net), 4)}

def compute_supply_dynamics(market_df: pd.DataFrame, coin_details: Dict) -> Dict:
    """
    Analyzes inflation and dilution risk.
    """
    # 1. Annual Inflation (estimated from 30d circulating supply growth)
    inflation_rate = 0
    if 'est_supply' in market_df.columns and len(market_df) > 30:
        start_supply = market_df['est_supply'].iloc[-30]
        end_supply = market_df['est_supply'].iloc[-1]
        if start_supply > 0:
            growth_30d = (end_supply / start_supply) - 1
            inflation_rate = growth_30d * 12 # Annualized
            
    # 2. FDV/Mcap Ratio (proxy for future unlocks)
    fdv = coin_details.get('fdv', 0) or 0
    mcap = coin_details.get('mcap', 0) or 1
    fdv_mcap_ratio = fdv / mcap if mcap > 0 else 1
    
    return {
        'inflation_rate': round(inflation_rate, 4),
        'fdv_mcap_ratio': round(fdv_mcap_ratio, 2)
    }

def is_liquidity_viable(tickers: List[Dict]) -> Dict:
    """
    Checks if a coin has sufficient liquidity (low spread, active pairs).
    """
    if not tickers:
        return {'viable': False, 'avg_spread': 1.0, 'active_exchanges': 0}
        
    # Focus on 'trusted' tickers or filter by volume
    spreads = []
    exchanges = set()
    
    for t in tickers:
        if t.get('is_stale') or t.get('is_anomaly'):
            continue
        
        spread = t.get('bid_ask_spread_percentage', 0)
        if spread is not None:
            spreads.append(spread)
            exchanges.add(t.get('market', {}).get('name'))
            
    avg_spread = np.mean(spreads) if spreads else 1.0
    viable = avg_spread < 1.0 and len(exchanges) >= 3 # Strict threshold: <1% spread and 3+ exchanges
    
    return {
        'viable': viable,
        'avg_spread': round(avg_spread, 4),
        'active_exchanges': len(exchanges)
    }

def compute_technical_confirmation(df: pd.DataFrame) -> Dict:
    """
    Checks for technical trend alignment and momentum confirmation.
    """
    if df.empty or len(df) < 50:
        return {'confirmed': False, 'trend': 'unknown', 'rsi': 50}
        
    # 1. Trend Alignment (SMA 20, 50, 200)
    # Since we typically have 90 days, we'll use 20 and 50 mainly.
    # For weekly trend, we check if price > avg of last 30 days.
    sma_20 = df['close'].rolling(20).mean()
    sma_50 = df['close'].rolling(50).mean()
    
    current_price = df['close'].iloc[-1]
    curr_sma_20 = sma_20.iloc[-1]
    curr_sma_50 = sma_50.iloc[-1]
    
    # "Golden alignment" - Price > SMA20 > SMA50
    is_trending_up = current_price > curr_sma_20 > curr_sma_50
    
    # 2. RSI (14-period)
    delta = df['close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    current_rsi = rsi.iloc[-1]
    
    # RSI Confirmation: Between 45 and 75 (trending but not vertically overbought)
    rsi_confirmed = 45 < current_rsi < 75
    
    # 3. Volume Trend (Accumulation)
    # Is volume in the last 7 days higher than the 30 day average?
    vol_7d = df['vol'].rolling(7).mean().iloc[-1]
    vol_30d = df['vol'].rolling(30).mean().iloc[-1]
    volume_accumulation = vol_7d > vol_30d
    
    confirmed = is_trending_up and rsi_confirmed and volume_accumulation
    
    return {
        'confirmed': confirmed,
        'trend': 'bullish' if is_trending_up else 'neutral/bearish',
        'rsi': round(current_rsi, 2),
        'vol_accumulation': volume_accumulation,
        'sma_alignment': is_trending_up
    }

def compute_growth_regime(df: pd.DataFrame) -> Dict:
    """
    Detects transition into a growth regime using Volatility Contraction 
    followed by price/volume breakout markers.
    """
    if df.empty or len(df) < 30:
        return {'growth_regime': False, 'confidence': 0, 'state': 'neutral'}

    # 1. Volatility Contraction (Bollinger Band Width)
    std = df['close'].rolling(20).std()
    ma = df['close'].rolling(20).mean()
    bb_width = (std * 4) / ma
    
    # Is currently 'squeezing'? (Width in bottom 20% of last 30 days)
    width_rank = bb_width.rolling(30).rank(pct=True).iloc[-1]
    is_squeezing = width_rank < 0.25
    
    # 2. Volume Expansion
    vol_ma = df['vol'].rolling(20).mean()
    vol_spike = df['vol'].iloc[-1] > (vol_ma.iloc[-1] * 1.5)
    
    # 3. Price confirmation (Close > SMA20)
    price_breakout = df['close'].iloc[-1] > ma.iloc[-1]
    
    # Logic: If squeezing OR breaking out from a squeeze
    # Confidence is higher if we have volume + price together
    confidence = 0
    if is_squeezing: confidence += 30
    if vol_spike: confidence += 40
    if price_breakout and is_squeezing: confidence += 30
    
    regime = 'neutral'
    if is_squeezing and not price_breakout:
        regime = 'consolidation_squeeze'
    elif price_breakout and confidence > 50:
        regime = 'growth_expansion'
    elif not price_breakout and confidence > 30:
        regime = 'high_vol_neutral'
        
    return {
        'growth_regime': confidence > 60,
        'confidence': confidence,
        'state': regime,
        'is_squeezing': is_squeezing
    }

def compute_fundamental_score(market_df: pd.DataFrame, dev_stats: Dict, tvl_df: pd.DataFrame = None) -> float:
    """
    Computes 'Fundamental Growth Score'.
    Combines GitHub activity and TVL growth (if available).
    """
    # 1. Developer Activity (static for now from dev_stats)
    commits = dev_stats.get('commit_count_4w', 0)
    contributors = dev_stats.get('pull_request_contributors', 0)
    
    dev_score = (np.log1p(commits) * 0.7 + np.log1p(contributors) * 0.3)
    
    # 2. TVL Growth (if DeFi)
    tvl_growth = 0
    if tvl_df is not None and not tvl_df.empty and 'tvl' in tvl_df.columns:
        # 30d TVL growth
        if len(tvl_df) > 30:
            tvl_growth = (tvl_df['tvl'].iloc[-1] / tvl_df['tvl'].iloc[-30]) - 1
    
    # 3. Mcap / TVL (lower is better for value)
    ratio_score = 0
    if tvl_df is not None and not tvl_df.empty:
        current_mcap = market_df['mcap'].iloc[-1]
        current_tvl = tvl_df['tvl'].iloc[-1]
        if current_tvl > 0:
            mcap_tvl_ratio = current_mcap / current_tvl
            ratio_score = 10 / (1 + mcap_tvl_ratio) # Inverse ratio

    # Final Score
    # Base dev activity + TVL momentum
    final_score = (dev_score * 5) + (tvl_growth * 50) + (ratio_score * 2)
    
    # Penalize for bad supply dynamics
    supply_stats = compute_supply_dynamics(market_df, dev_stats) # dev_stats contains coin details too
    inf_penalty = np.clip(supply_stats['inflation_rate'] * 10, 0, 20)
    fdv_penalty = np.clip((supply_stats['fdv_mcap_ratio'] - 1) * 2, 0, 15)
    
    final_score = final_score - inf_penalty - fdv_penalty
    
    return float(np.clip(final_score, 0, 100))
