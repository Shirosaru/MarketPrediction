"""
foundation.risk_management
--------------------------
Professional risk management for crypto trading:
- Dynamic stop-loss based on ATR and volatility
- Staggered exit scaling (partial profit-taking)
- Trailing stop implementation
- Position sizing based on risk tolerance

Core philosophy:
- Never risk more than 2% of portfolio per position
- Scale out in tranches (30%, 50%, 80% profit targets)
- Trail stops move only with confirmed trend continuation
- Adapt thresholds to market volatility
"""

import pandas as pd
import numpy as np
from typing import Dict, Optional, List
from foundation.technical_indicators import calculate_atr, calculate_rsi


def calculate_dynamic_stop_loss(
    entry_price: float,
    high_prices: pd.Series,
    low_prices: pd.Series,
    close_prices: pd.Series,
    atr_period: int = 14,
    atr_multiplier: float = 2.0
) -> Dict:
    """
    Calculate dynamic stop-loss based on ATR and recent volatility.
    
    Stop-loss moves up with price but never down (trailing behavior).
    
    Args:
        entry_price (float): Price at which position was entered
        high_prices (pd.Series): Historical high prices
        low_prices (pd.Series): Historical low prices
        close_prices (pd.Series): Historical close prices
        atr_period (int): ATR period (default 14)
        atr_multiplier (float): Multiplier for ATR (2.0 = conservative, 1.5 = tight)
        
    Returns:
        dict: {
            'stop_loss_price': float,
            'stop_loss_percent': float (negative for loss),
            'atr_current': float,
            'stop_type': str ('trend_following', 'static', 'tight'),
            'risk_per_trade_pct': float
        }
    """
    atr = calculate_atr(high_prices, low_prices, close_prices, atr_period)
    current_atr = atr.iloc[-1] if len(atr) > 0 else 0
    current_price = close_prices.iloc[-1] if len(close_prices) > 0 else entry_price
    
    # Base stop: entry price - (ATR × multiplier)
    atr_stop = entry_price - (current_atr * atr_multiplier)
    
    # Trailing stop: use recent swing low as dynamic support
    recent_low_20 = low_prices.iloc[-20:].min()
    trailing_stop = recent_low_20 - (current_atr * 0.5)  # Add small buffer below swing low
    
    # Choose stop: whichever is higher (tighter)
    stop_loss_price = max(atr_stop, trailing_stop)
    
    # Determine stop type
    if current_price > entry_price * 1.05:  # Up 5%+ from entry
        stop_type = 'trend_following'
        stop_loss_price = max(stop_loss_price, entry_price * 1.01)  # Never stop out with 1% profit
    else:
        stop_type = 'static'
    
    # Calculate risk metrics
    stop_distance = entry_price - stop_loss_price
    stop_loss_percent = (stop_distance / entry_price * 100) * -1  # Negative for loss
    risk_per_trade = (stop_distance / entry_price) * 100
    
    return {
        'stop_loss_price': round(stop_loss_price, 8),
        'stop_loss_percent': round(stop_loss_percent, 2),
        'entry_price': entry_price,
        'current_price': round(current_price, 8),
        'atr_current': round(current_atr, 8),
        'atr_multiplier': atr_multiplier,
        'trailing_low': round(recent_low_20, 8),
        'stop_type': stop_type,
        'risk_per_trade_pct': round(risk_per_trade, 2)
    }


def calculate_staggered_exits(
    entry_price: float,
    current_price: float,
    position_size: float = 1.0
) -> Dict:
    """
    Calculate staggered exit tranches for partial profit-taking.
    
    Classic institution strategy:
    - Sell 30% at +30% profit (lock in gains)
    - Sell 20% at +50% profit (secure core position)
    - Sell 30% at +80% profit (aggressive exit)
    - Trail remaining 20% (catch extended moves)
    
    Args:
        entry_price (float): Entry price
        current_price (float): Current price
        position_size (float): Total position size (default 1.0 = 100%)
        
    Returns:
        dict: {
            'target_30_price': float,
            'target_50_price': float,
            'target_80_price': float,
            'size_tranche_1': float (30% at +30%),
            'size_tranche_2': float (20% at +50%),
            'size_tranche_3': float (30% at +80%),
            'size_trailing': float (20% to trail),
            'current_profit_pct': float,
            'next_exit_target': str,
            'next_exit_price': float,
            'total_exit_action': str ('HOLD_AND_SCALE', 'FULL_EXIT', 'PARTIAL_EXIT')
        }
    """
    target_30 = entry_price * 1.30
    target_50 = entry_price * 1.50
    target_80 = entry_price * 1.80
    
    # Calculate current profit
    profit_pct = ((current_price - entry_price) / entry_price) * 100
    
    # Position sizing: split position across tranches
    size_1 = position_size * 0.30  # Sell 30% at +30%
    size_2 = position_size * 0.20  # Sell 20% at +50%
    size_3 = position_size * 0.30  # Sell 30% at +80%
    size_trail = position_size * 0.20  # Trail 20%
    
    # Determine action
    next_target = None
    next_price = None
    action = 'HOLD_AND_SCALE'
    
    if current_price >= target_80:
        action = 'FULL_EXIT'
        next_target = None
        next_price = None
    elif current_price >= target_50:
        action = 'PARTIAL_EXIT'
        next_target = '80%'
        next_price = target_80
    elif current_price >= target_30:
        action = 'PARTIAL_EXIT'
        next_target = '50%'
        next_price = target_50
    else:
        next_target = '30%'
        next_price = target_30
    
    return {
        'entry_price': entry_price,
        'current_price': round(current_price, 8),
        'current_profit_pct': round(profit_pct, 2),
        'target_30_price': round(target_30, 8),
        'target_50_price': round(target_50, 8),
        'target_80_price': round(target_80, 8),
        'size_tranche_30': round(size_1, 4),
        'size_tranche_50': round(size_2, 4),
        'size_tranche_80': round(size_3, 4),
        'size_trailing': round(size_trail, 4),
        'next_exit_target': next_target,
        'next_exit_price': round(next_price, 8) if next_price else None,
        'total_exit_action': action
    }


def calculate_time_based_stop(
    entry_date: pd.Timestamp,
    current_date: pd.Timestamp,
    entry_price: float,
    current_price: float,
    horizon_months: int = 3
) -> Dict:
    """
    Implement time-based stop for stagnant positions.
    
    If position hasn't moved significantly in expected timeframe, exit.
    Accounts for different horizons (1m, 3m, 6m).
    
    Args:
        entry_date (pd.Timestamp): Entry date
        current_date (pd.Timestamp): Current date
        entry_price (float): Entry price
        current_price (float): Current price
        horizon_months (int): Expected time horizon
        
    Returns:
        dict: {
            'days_held': int,
            'days_expected': int,
            'pct_time_elapsed': float (0-100),
            'profit_pct': float,
            'pct_progress_vs_time': float,
            'time_stop_triggered': bool,
            'recommendation': str ('HOLD', 'EXIT', 'MONITOR')
        }
    """
    days_held = (current_date - entry_date).days
    days_expected = horizon_months * 30  # Approximate
    
    pct_time_elapsed = min(100, (days_held / days_expected) * 100)
    profit_pct = ((current_price - entry_price) / entry_price) * 100
    
    # Progress ratio: how much profit relative to time spent?
    # If time > 80% but profit < 10%, position is stagnant
    pct_progress = profit_pct / (pct_time_elapsed + 1e-6)  # Avoid division by zero
    
    # Trigger if >80% of expected time has passed but <10% profit
    time_stop_triggered = (pct_time_elapsed > 80 and profit_pct < 10)
    
    if time_stop_triggered:
        recommendation = 'EXIT'
    elif pct_time_elapsed > 50 and profit_pct < 5:
        recommendation = 'MONITOR'
    else:
        recommendation = 'HOLD'
    
    return {
        'entry_date': entry_date,
        'current_date': current_date,
        'days_held': days_held,
        'days_expected': days_expected,
        'pct_time_elapsed': round(pct_time_elapsed, 1),
        'profit_pct': round(profit_pct, 2),
        'progress_ratio': round(pct_progress, 2),
        'time_stop_triggered': time_stop_triggered,
        'recommendation': recommendation
    }


def calculate_position_size(
    portfolio_value: float,
    entry_price: float,
    stop_loss_price: float,
    max_risk_pct: float = 2.0
) -> Dict:
    """
    Calculate position size based on risk tolerance (Kelly-like sizing).
    
    Rule: Risk only 2% of portfolio per position.
    
    Args:
        portfolio_value (float): Total portfolio value
        entry_price (float): Entry price
        stop_loss_price (float): Stop-loss price
        max_risk_pct (float): Max risk as % of portfolio (default 2%)
        
    Returns:
        dict: {
            'max_loss_amount': float,
            'position_size': float,
            'amount_to_invest': float,
            'position_pct_of_portfolio': float
        }
    """
    max_loss_allowed = portfolio_value * (max_risk_pct / 100)
    stop_distance = entry_price - stop_loss_price
    
    if stop_distance <= 0:
        # Invalid stop-loss
        position_size = 0
        amount_to_invest = 0
    else:
        position_size = max_loss_allowed / stop_distance
        amount_to_invest = position_size * entry_price
    
    position_pct = (amount_to_invest / portfolio_value) * 100 if portfolio_value > 0 else 0
    
    return {
        'portfolio_value': portfolio_value,
        'max_risk_pct': max_risk_pct,
        'max_loss_allowed': round(max_loss_allowed, 2),
        'entry_price': entry_price,
        'stop_loss_price': stop_loss_price,
        'stop_distance': round(stop_distance, 8),
        'position_size': round(position_size, 4),
        'amount_to_invest': round(amount_to_invest, 2),
        'position_pct_of_portfolio': round(position_pct, 2)
    }


def synthesize_exit_signal(
    conviction_score: float,
    momentum_exhaustion_risk: str,
    time_stop_triggered: bool,
    thesis_invalidation_flags: List[str],
    current_profit_pct: float,
    overbought_probability: float
) -> Dict:
    """
    Hierarchical exit decision logic combining all factors.
    
    Priority:
    1. Emergency (thesis invalidated) -> FULL EXIT
    2. Risk (time stop OR extreme overbought) -> SCALE OUT
    3. Profit taking (momentum exhaustion) -> PARTIAL EXIT
    4. Growth (strong conviction) -> HOLD AND TRAIL
    
    Args:
        conviction_score (float): 0-100 from conviction module
        momentum_exhaustion_risk (str): 'low', 'medium', 'high'
        time_stop_triggered (bool): Time-based stop
        thesis_invalidation_flags (list): Exit triggers from fundamentals
        current_profit_pct (float): Current profit %
        overbought_probability (float): 0-100 RSI/Stochastic probability
        
    Returns:
        dict: {
            'exit_priority': str ('EMERGENCY', 'RISK_MITIGATION', 'PROFIT_TAKING', 'HOLD_TRAIL'),
            'exit_action': str ('FULL_EXIT', 'SCALE_OUT_50', 'SCALE_OUT_30', 'PARTIAL_EXIT', 'HOLD_TRAIL'),
            'urgency': str ('IMMEDIATE', 'THIS_WEEK', 'MONITOR', 'NO_ACTION'),
            'reasoning': str,
            'alert_level': str ('RED', 'YELLOW', 'GREEN')
        }
    """
    
    # Priority 1: Emergency conditions
    if len(thesis_invalidation_flags) > 0:
        return {
            'exit_priority': 'EMERGENCY',
            'exit_action': 'FULL_EXIT',
            'urgency': 'IMMEDIATE',
            'reasoning': f"Thesis invalidated: {', '.join(thesis_invalidation_flags[:2])}",
            'alert_level': 'RED'
        }
    
    # Priority 2: Risk mitigation
    if time_stop_triggered or (overbought_probability > 85 and current_profit_pct > 10):
        return {
            'exit_priority': 'RISK_MITIGATION',
            'exit_action': 'SCALE_OUT_50',
            'urgency': 'THIS_WEEK',
            'reasoning': f"Risk escalation: Time stop={time_stop_triggered}, Overbought={overbought_probability}%",
            'alert_level': 'YELLOW'
        }
    
    # Priority 3: Profit taking
    if momentum_exhaustion_risk == 'high' and current_profit_pct > 30:
        return {
            'exit_priority': 'PROFIT_TAKING',
            'exit_action': 'PARTIAL_EXIT',
            'urgency': 'THIS_WEEK',
            'reasoning': f"Momentum exhaustion detected + {current_profit_pct}% profit",
            'alert_level': 'YELLOW'
        }
    elif overbought_probability > 70 and current_profit_pct > 20:
        return {
            'exit_priority': 'PROFIT_TAKING',
            'exit_action': 'PARTIAL_EXIT',
            'urgency': 'MONITOR',
            'reasoning': f"Overbought ({overbought_probability}%) with {current_profit_pct}% profit",
            'alert_level': 'YELLOW'
        }
    
    # Priority 4: Hold and trail
    if conviction_score > 60:
        return {
            'exit_priority': 'HOLD_TRAIL',
            'exit_action': 'HOLD_TRAIL',
            'urgency': 'NO_ACTION',
            'reasoning': f"Strong conviction ({conviction_score}) - trail stop and scale on targets",
            'alert_level': 'GREEN'
        }
    
    # Default: Hold with monitoring
    return {
        'exit_priority': 'MONITOR',
        'exit_action': 'HOLD_MONITOR',
        'urgency': 'MONITOR',
        'reasoning': f"Conviction {conviction_score} - hold position, monitor for exit signals",
        'alert_level': 'GREEN'
    }
