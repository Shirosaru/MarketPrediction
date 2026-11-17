"""
foundation.technical_indicators
-------------------------------
Core technical indicators for professional trading:
- RSI (Relative Strength Index)
- Stochastic RSI
- ATR (Average True Range)
- Bollinger Bands
- MACD

Used by risk_management module for dynamic exits and scaling.
"""

import pandas as pd
import numpy as np
from typing import Dict, Optional


def calculate_rsi(prices: pd.Series, period: int = 14) -> pd.Series:
    """
    Calculate Relative Strength Index (RSI).
    
    Identifies overbought (>70) and oversold (<30) conditions.
    
    Args:
        prices (pd.Series): Close prices
        period (int): RSI period (default 14)
        
    Returns:
        pd.Series: RSI values (0-100)
    """
    if len(prices) < period + 1:
        return pd.Series([np.nan] * len(prices), index=prices.index)
    
    delta = prices.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
    
    rs = gain / (loss + 1e-9)
    rsi = 100 - (100 / (1 + rs))
    
    return rsi


def calculate_stochastic_rsi(prices: pd.Series, period: int = 14, smooth_k: int = 3, smooth_d: int = 3) -> Dict:
    """
    Calculate Stochastic RSI (RSI of RSI).
    
    More sensitive overbought/oversold detector.
    
    Args:
        prices (pd.Series): Close prices
        period (int): RSI period
        smooth_k (int): K line smoothing
        smooth_d (int): D line smoothing
        
    Returns:
        dict: {
            'stoch_rsi': pd.Series (0-100),
            'k_line': pd.Series,
            'd_line': pd.Series,
            'extreme_overbought': bool (>80),
            'extreme_oversold': bool (<20)
        }
    """
    rsi = calculate_rsi(prices, period)
    
    rsi_low = rsi.rolling(window=period).min()
    rsi_high = rsi.rolling(window=period).max()
    
    stoch_rsi = ((rsi - rsi_low) / (rsi_high - rsi_low + 1e-9)) * 100
    k_line = stoch_rsi.rolling(window=smooth_k).mean()
    d_line = k_line.rolling(window=smooth_d).mean()
    
    current_stoch = stoch_rsi.iloc[-1] if len(stoch_rsi) > 0 else 50
    
    return {
        'stoch_rsi': stoch_rsi,
        'k_line': k_line,
        'd_line': d_line,
        'extreme_overbought': current_stoch > 80,
        'extreme_oversold': current_stoch < 20
    }


def calculate_atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    """
    Calculate Average True Range (ATR).
    
    Measures volatility for dynamic stop-loss and position sizing.
    
    Args:
        high (pd.Series): High prices
        low (pd.Series): Low prices
        close (pd.Series): Close prices
        period (int): ATR period (default 14)
        
    Returns:
        pd.Series: ATR values
    """
    tr1 = high - low
    tr2 = abs(high - close.shift(1))
    tr3 = abs(low - close.shift(1))
    
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(window=period).mean()
    
    return atr


def calculate_bollinger_bands(prices: pd.Series, period: int = 20, num_std: float = 2.0) -> Dict:
    """
    Calculate Bollinger Bands.
    
    Identifies overbought zones (above upper band) and oversold (below lower band).
    
    Args:
        prices (pd.Series): Close prices
        period (int): MA period (default 20)
        num_std (float): Number of standard deviations (default 2.0)
        
    Returns:
        dict: {
            'middle_band': pd.Series (SMA),
            'upper_band': pd.Series,
            'lower_band': pd.Series,
            'bandwidth': float (current),
            'bandwidth_percent': float (0-100 squeeze/expansion),
            'above_upper': bool (overbought),
            'below_lower': bool (oversold)
        }
    """
    sma = prices.rolling(window=period).mean()
    std = prices.rolling(window=period).std()
    
    upper = sma + (std * num_std)
    lower = sma - (std * num_std)
    
    bandwidth = (upper - lower).iloc[-1] if len(upper) > 0 else 0
    
    # Squeeze indicator: lower bandwidth% = more squeeze
    sma_long = prices.rolling(window=50).mean()
    std_long = prices.rolling(window=50).std()
    upper_long = sma_long + (std_long * num_std)
    lower_long = sma_long - (std_long * num_std)
    
    max_bandwidth = (upper_long - lower_long).max()
    min_bandwidth = (upper_long - lower_long).min()
    
    bandwidth_percent = 100 * (bandwidth - min_bandwidth) / (max_bandwidth - min_bandwidth + 1e-9) if max_bandwidth > 0 else 50
    
    current_price = prices.iloc[-1] if len(prices) > 0 else 0
    above_upper = current_price > upper.iloc[-1] if len(upper) > 0 else False
    below_lower = current_price < lower.iloc[-1] if len(lower) > 0 else False
    
    return {
        'middle_band': sma,
        'upper_band': upper,
        'lower_band': lower,
        'bandwidth': round(bandwidth, 8),
        'bandwidth_percent': round(bandwidth_percent, 1),
        'above_upper': above_upper,
        'below_lower': below_lower
    }


def calculate_macd(prices: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> Dict:
    """
    Calculate MACD (Moving Average Convergence Divergence).
    
    Detects momentum changes and divergences.
    
    Args:
        prices (pd.Series): Close prices
        fast (int): Fast EMA period
        slow (int): Slow EMA period
        signal (int): Signal line period
        
    Returns:
        dict: {
            'macd': pd.Series,
            'signal': pd.Series,
            'histogram': pd.Series,
            'momentum': str ('bullish', 'bearish', 'neutral'),
            'histogram_trend': str ('accelerating', 'decelerating', 'neutral')
        }
    """
    ema_fast = prices.ewm(span=fast).mean()
    ema_slow = prices.ewm(span=slow).mean()
    
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal).mean()
    histogram = macd_line - signal_line
    
    # Current momentum
    current_hist = histogram.iloc[-1] if len(histogram) > 0 else 0
    prev_hist = histogram.iloc[-2] if len(histogram) > 1 else 0
    
    if current_hist > 0:
        momentum = 'bullish'
    elif current_hist < 0:
        momentum = 'bearish'
    else:
        momentum = 'neutral'
    
    if current_hist > prev_hist:
        hist_trend = 'accelerating'
    elif current_hist < prev_hist:
        hist_trend = 'decelerating'
    else:
        hist_trend = 'neutral'
    
    return {
        'macd': macd_line,
        'signal': signal_line,
        'histogram': histogram,
        'momentum': momentum,
        'histogram_trend': hist_trend
    }


def score_technical_extremes(prices: pd.Series, high: pd.Series = None, low: pd.Series = None) -> Dict:
    """
    Unified technical extremes scorer.
    
    Combines RSI + Stochastic RSI + Bollinger Bands to assess:
    - Overbought probability
    - Oversold probability
    - Momentum exhaustion risk
    
    Args:
        prices (pd.Series): Close prices
        high (pd.Series): High prices (optional, for Bollinger Bands)
        low (pd.Series): Low prices (optional, for Bollinger Bands)
        
    Returns:
        dict: {
            'rsi_current': float,
            'overbought_probability': float (0-100),
            'oversold_probability': float (0-100),
            'momentum_exhaustion_risk': str ('low', 'medium', 'high'),
            'recommendation': str ('TRIM', 'HOLD', 'ADD', 'REDUCE')
        }
    """
    rsi = calculate_rsi(prices, 14)
    stoch = calculate_stochastic_rsi(prices, 14, 3, 3)
    bb = calculate_bollinger_bands(prices, 20, 2.0)
    
    rsi_current = rsi.iloc[-1] if len(rsi) > 0 else 50
    stoch_current = stoch['stoch_rsi'].iloc[-1] if len(stoch['stoch_rsi']) > 0 else 50
    
    # Calculate probabilities
    overbought_prob = 0
    if rsi_current > 70:
        overbought_prob += 40
    if stoch['extreme_overbought']:
        overbought_prob += 40
    if bb['above_upper']:
        overbought_prob += 20
    
    oversold_prob = 0
    if rsi_current < 30:
        oversold_prob += 40
    if stoch['extreme_oversold']:
        oversold_prob += 40
    if bb['below_lower']:
        oversold_prob += 20
    
    # Momentum exhaustion: high overbought + rising RSI deviation
    momentum_exhaustion = 'low'
    if overbought_prob > 70 and stoch_current > 85:
        momentum_exhaustion = 'high'
    elif overbought_prob > 60 or stoch_current > 75:
        momentum_exhaustion = 'medium'
    
    # Recommendation
    if overbought_prob > 70:
        recommendation = 'TRIM'
    elif oversold_prob > 70:
        recommendation = 'ADD'
    elif overbought_prob > 50:
        recommendation = 'HOLD'
    else:
        recommendation = 'HOLD'
    
    return {
        'rsi_current': round(rsi_current, 2),
        'rsi_threshold_overbought': 70,
        'rsi_threshold_oversold': 30,
        'stoch_rsi_current': round(stoch_current, 2),
        'overbought_probability': round(min(overbought_prob, 100), 1),
        'oversold_probability': round(min(oversold_prob, 100), 1),
        'momentum_exhaustion_risk': momentum_exhaustion,
        'bollinger_above_upper': bb['above_upper'],
        'bollinger_below_lower': bb['below_lower'],
        'recommendation': recommendation
    }
