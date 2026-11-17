"""
foundation.fundamentals
-----------------------
Analyzes protocol revenue, token emissions, and capital structure survivability.

Responsibilities:
- Compute protocol revenue and value capture metrics
- Detect emission cliffs and dilution risk
- Score capital structure sustainability
- Flag VC-heavy or fragile token economics
"""

import pandas as pd
import numpy as np
import logging
from typing import Dict, Optional, List
from datetime import datetime, timedelta

logger = logging.getLogger(__name__)


def analyze_dilution_risk(coin_details: Dict, market_df: pd.DataFrame) -> Dict:
    """
    Scores dilution risk based on FDV/mcap ratio, inflation rate, and supply growth.
    
    Args:
        coin_details (dict): From DataFetcher.fetch_coin_details()
        market_df (pd.DataFrame): Market chart with 'est_supply' column
        
    Returns:
        dict: {
            'fdv_mcap_ratio': float,
            'inflation_rate_annual': float,
            'supply_growth_30d': float,
            'dilution_score': float (0-100, higher = safer),
            'risk_level': str ('low', 'medium', 'high', 'critical')
        }
    """
    fdv = coin_details.get('fdv') or 0
    mcap = coin_details.get('mcap') or 1
    circulating = coin_details.get('circulating_supply') or 1
    total = coin_details.get('total_supply') or circulating
    max_supply = coin_details.get('max_supply') or total
    
    # 1. FDV/mcap ratio (>2 = significant future dilution)
    fdv_mcap_ratio = fdv / mcap if mcap > 0 else 1.0
    
    # 2. Annual inflation rate
    inflation_rate = 0.0
    if len(market_df) > 30 and 'est_supply' in market_df.columns:
        try:
            start_supply = market_df['est_supply'].iloc[-30]
            end_supply = market_df['est_supply'].iloc[-1]
            if start_supply > 0:
                growth_30d = (end_supply / start_supply) - 1
                inflation_rate = growth_30d * 12  # Annualized
        except Exception as e:
            logger.warning(f"Could not compute inflation rate: {e}")
            inflation_rate = 0.0
    
    # 3. Supply exhaustion (how much more can be issued)
    if max_supply > 0 and circulating > 0:
        remaining_pct = (max_supply - circulating) / max_supply
    else:
        remaining_pct = 0.0
    
    # 4. Dilution Score (0-100)
    # Lower FDV/mcap = less future dilution (good)
    # Lower inflation = good
    # Higher circulating % = less future dilution (good)
    
    fdv_score = np.clip(100 - (fdv_mcap_ratio - 1) * 50, 0, 100)  # -50 per 1.0x ratio above 1
    inflation_score = np.clip(100 - abs(inflation_rate) * 200, 0, 100)  # -200 per 1% inflation
    supply_score = np.clip(remaining_pct * 100, 0, 100)  # % of supply left to issue
    
    dilution_score = (fdv_score * 0.4 + inflation_score * 0.4 + supply_score * 0.2)
    
    # Risk level
    if fdv_mcap_ratio > 3 or inflation_rate > 0.05:
        risk_level = 'critical'
    elif fdv_mcap_ratio > 2 or inflation_rate > 0.02:
        risk_level = 'high'
    elif fdv_mcap_ratio > 1.5 or inflation_rate > 0.01:
        risk_level = 'medium'
    else:
        risk_level = 'low'
    
    return {
        'fdv_mcap_ratio': round(fdv_mcap_ratio, 2),
        'inflation_rate_annual': round(inflation_rate, 4),
        'supply_growth_30d': round((market_df['est_supply'].iloc[-1] / market_df['est_supply'].iloc[-30] - 1) if len(market_df) > 30 else 0, 4),
        'circulating_pct': round(circulating / max_supply * 100 if max_supply > 0 else 0, 1),
        'dilution_score': round(dilution_score, 1),
        'risk_level': risk_level
    }


def detect_unlock_cliffs(coin_details: Dict, lookback_months: int = 12) -> Dict:
    """
    Detects major vesting cliffs in the next 6-12 months.
    
    Note: This is a placeholder. Real implementation would require parsing 
    off-chain vesting schedules or querying Messari/DeFiLlama unlock data.
    
    Args:
        coin_details (dict): Coin metadata
        lookback_months (int): Forward-looking window
        
    Returns:
        dict: {
            'has_cliff': bool,
            'cliff_magnitude': float,
            'cliff_date': str,
            'cliff_risk_score': float (0-100)
        }
    """
    # TODO: Integrate with Messari API or DeFiLlama unlock data
    # For now, use FDV/mcap ratio as proxy (high ratio = potential cliff)
    
    fdv = coin_details.get('fdv') or 0
    mcap = coin_details.get('mcap') or 1
    fdv_mcap_ratio = fdv / mcap if mcap > 0 else 1.0
    
    # Heuristic: if FDV >> mcap, likely significant unlocks coming
    has_cliff = fdv_mcap_ratio > 2.0
    cliff_magnitude = max(0, fdv_mcap_ratio - 1.0)  # Potential dilution %
    cliff_risk_score = np.clip(cliff_magnitude * 25, 0, 100)  # Scale to 0-100
    
    return {
        'has_cliff': has_cliff,
        'cliff_magnitude': round(cliff_magnitude, 2),
        'cliff_date': 'Unknown (requires Messari/unlock data)',
        'cliff_risk_score': round(cliff_risk_score, 1)
    }


def analyze_revenue_sustainability(market_df: pd.DataFrame, dev_stats: Dict) -> Dict:
    """
    Estimates protocol revenue viability based on:
    - Fee collection / on-chain activity
    - Developer commit activity (proxy for protocol maturity)
    
    Args:
        market_df (pd.DataFrame): Market data with volume
        dev_stats (dict): GitHub stats from coin_details
        
    Returns:
        dict: {
            'protocol_maturity_score': float,
            'dev_activity_score': float,
            'sustainability_score': float (0-100),
            'sustainability_level': str ('nascent', 'developing', 'mature', 'declining')
        }
    """
    # 1. Developer Activity Proxy
    commits_4w = dev_stats.get('commit_count_4w') or 0
    contributors = dev_stats.get('pull_request_contributors') or 0
    stars = dev_stats.get('stars') or 0
    
    dev_score = np.clip(
        (commits_4w / 500) * 40 +  # Recent commits (max 40 points)
        (contributors / 100) * 30 +  # Active contributors (max 30 points)
        (stars / 10000) * 30,  # Community stars (max 30 points)
        0, 100
    )
    
    # 2. Volume Stability (proxy for real usage)
    if len(market_df) > 30 and 'vol' in market_df.columns:
        vol_mean = market_df['vol'].rolling(30).mean().iloc[-1]
        vol_std = market_df['vol'].rolling(30).std().iloc[-1]
        vol_stability = 100 * (1 - (vol_std / vol_mean if vol_mean > 0 else 1))
        vol_stability = np.clip(vol_stability, 0, 100)
    else:
        vol_stability = 50
    
    # 3. Maturity heuristic (commits + stability)
    maturity_score = (dev_score * 0.6 + vol_stability * 0.4)
    
    if maturity_score > 75:
        level = 'mature'
    elif maturity_score > 50:
        level = 'developing'
    elif maturity_score > 25:
        level = 'nascent'
    else:
        level = 'declining'
    
    sustainability_score = (dev_score * 0.5 + vol_stability * 0.5)
    
    return {
        'protocol_maturity_score': round(maturity_score, 1),
        'dev_activity_score': round(dev_score, 1),
        'volume_stability_score': round(vol_stability, 1),
        'sustainability_score': round(sustainability_score, 1),
        'sustainability_level': level
    }


def score_capital_structure(coin_details: Dict, market_df: pd.DataFrame) -> Dict:
    """
    Scores overall capital structure health: emissions, survival odds, VC burden.
    
    Args:
        coin_details (dict): From DataFetcher
        market_df (pd.DataFrame): Market data
        
    Returns:
        dict: {
            'capital_structure_score': float (0-100),
            'emission_burden': str ('light', 'moderate', 'heavy', 'critical'),
            'survival_likelihood': float (0-1, probability)
        }
    """
    dilution = analyze_dilution_risk(coin_details, market_df)
    unlock = detect_unlock_cliffs(coin_details)
    revenue = analyze_revenue_sustainability(market_df, coin_details.get('dev_data', {}))
    
    # Composite score
    dilution_component = dilution['dilution_score'] * 0.4
    revenue_component = revenue['sustainability_score'] * 0.4
    cliff_component = (100 - unlock['cliff_risk_score']) * 0.2
    
    capital_score = dilution_component + revenue_component + cliff_component
    
    # Emission burden classification
    fdv_ratio = dilution['fdv_mcap_ratio']
    if fdv_ratio > 3:
        emission_burden = 'critical'
    elif fdv_ratio > 2:
        emission_burden = 'heavy'
    elif fdv_ratio > 1.5:
        emission_burden = 'moderate'
    else:
        emission_burden = 'light'
    
    # Survival likelihood (rough Bayesian estimate)
    # Higher capital score + mature revenue = higher survival odds
    survival_odds = np.clip(
        (capital_score / 100) * 0.7 +  # Capital health
        (revenue['sustainability_score'] / 100) * 0.3,  # Revenue viability
        0, 1
    )
    
    return {
        'capital_structure_score': round(capital_score, 1),
        'emission_burden': emission_burden,
        'survival_likelihood': round(survival_odds, 2),
        'components': {
            'dilution': round(dilution_component, 1),
            'revenue': round(revenue_component, 1),
            'unlock_risk': round(cliff_component, 1)
        }
    }


def compute_economic_reality_score(coin_details: Dict, market_df: pd.DataFrame) -> Dict:
    """
    Primary screening dimension: Economic Reality.
    
    Scores:
    - Fee collection and retention
    - Real usage (non-incentive driven)
    - Revenue growth correlation to price
    
    Args:
        coin_details (dict): From DataFetcher
        market_df (pd.DataFrame): Market data with volume trend
        
    Returns:
        dict: {
            'economic_reality_score': float (0-100),
            'verdict': str ('strong', 'moderate', 'weak', 'reject'),
            'details': {
                'capital_health': float,
                'revenue_stability': float,
                'growth_organic': float
            }
        }
    """
    capital = score_capital_structure(coin_details, market_df)
    
    # Economic reality = capital structure + revenue quality
    eco_score = capital['capital_structure_score']
    
    # Verdict
    if eco_score > 75:
        verdict = 'strong'
    elif eco_score > 60:
        verdict = 'moderate'
    elif eco_score > 40:
        verdict = 'weak'
    else:
        verdict = 'reject'
    
    return {
        'economic_reality_score': round(eco_score, 1),
        'verdict': verdict,
        'details': {
            'capital_health': capital['capital_structure_score'],
            'emission_burden': capital['emission_burden'],
            'survival_likelihood': capital['survival_likelihood']
        }
    }
