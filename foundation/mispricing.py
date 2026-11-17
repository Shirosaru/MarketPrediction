"""
foundation.mispricing
---------------------
Detects behavioral mispricing: narrative vs fundamentals divergence, 
undervalued but growing assets, sentiment anomalies.

Responsibilities:
- Compute sentiment scores (social followers, narrative presence)
- Track on-chain activity and usage metrics
- Identify divergence between narrative and fundamentals
- Score "boring but growing" opportunity premium
"""

import pandas as pd
import numpy as np
import logging
from typing import Dict, Optional
from datetime import datetime, timedelta

logger = logging.getLogger(__name__)


def compute_narrative_presence_score(coin_details: Dict) -> Dict:
    """
    Scores social/narrative presence based on:
    - Twitter followers (relative to mcap)
    - Reddit activity
    - Developer interest (GitHub stars, forks)
    
    Args:
        coin_details (dict): From DataFetcher.fetch_coin_details()
        
    Returns:
        dict: {
            'narrative_score': float (0-100),
            'narrative_intensity': str ('low', 'moderate', 'high', 'extreme'),
            'twitter_presence': float,
            'dev_interest': float,
            'reddit_presence': float
        }
    """
    mcap = coin_details.get('mcap') or 1
    twitter = coin_details.get('twitter_followers') or 0
    reddit = coin_details.get('reddit_subscribers') or 0
    stars = coin_details.get('stars') or 0
    forks = coin_details.get('forks') or 0
    
    # 1. Twitter presence (followers per $B mcap)
    # Typical range: 10k-100k followers for mid-cap
    twitter_per_mcap = twitter / (mcap / 1e9 if mcap > 0 else 1)
    twitter_score = np.clip((twitter_per_mcap / 100) * 100, 0, 100)  # Normalize to 0-100
    
    # 2. Dev interest (GitHub activity)
    # Stars and forks as proxy for developer mindshare
    dev_score = np.clip(
        (stars / 50000) * 50 +  # Stars (max 50 points)
        (forks / 5000) * 50,    # Forks (max 50 points)
        0, 100
    )
    
    # 3. Reddit presence
    reddit_score = np.clip((reddit / 100000) * 100, 0, 100)
    
    # Composite narrative score
    narrative_score = (twitter_score * 0.5 + dev_score * 0.3 + reddit_score * 0.2)
    
    # Intensity classification
    if narrative_score > 80:
        intensity = 'extreme'
    elif narrative_score > 60:
        intensity = 'high'
    elif narrative_score > 40:
        intensity = 'moderate'
    else:
        intensity = 'low'
    
    return {
        'narrative_score': round(narrative_score, 1),
        'narrative_intensity': intensity,
        'twitter_presence': round(twitter_score, 1),
        'dev_interest': round(dev_score, 1),
        'reddit_presence': round(reddit_score, 1)
    }


def compute_onchain_usage_score(market_df: pd.DataFrame) -> Dict:
    """
    Scores on-chain activity:
    - Volume growth
    - Velocity (turnover = vol / mcap)
    - Transaction intensity
    
    Args:
        market_df (pd.DataFrame): Market data with 'vol', 'mcap', 'close'
        
    Returns:
        dict: {
            'usage_score': float (0-100),
            'usage_level': str ('low', 'moderate', 'high', 'extreme'),
            'volume_growth_7d': float,
            'velocity': float,
            'recent_momentum': float
        }
    """
    if market_df.empty or 'vol' not in market_df.columns:
        return {
            'usage_score': 0,
            'usage_level': 'low',
            'volume_growth_7d': 0,
            'velocity': 0,
            'recent_momentum': 0
        }
    
    # 1. Volume growth (7d vs 30d average)
    vol_7d = market_df['vol'].tail(7).mean()
    vol_30d = market_df['vol'].tail(30).mean()
    vol_growth = (vol_7d / vol_30d - 1) if vol_30d > 0 else 0
    vol_growth_score = np.clip(vol_growth * 100, -50, 100)
    
    # 2. Velocity (volume / mcap ratio)
    if 'mcap' in market_df.columns:
        velocity = (market_df['vol'] / market_df['mcap']).iloc[-1]
        velocity_score = np.clip((velocity * 10000) / 10, 0, 100)  # Normalize
    else:
        velocity = 0
        velocity_score = 50
    
    # 3. Recent momentum (price + volume together)
    if len(market_df) > 7 and 'close' in market_df.columns:
        price_change_7d = (market_df['close'].iloc[-1] / market_df['close'].iloc[-7] - 1)
        momentum_score = np.clip(price_change_7d * 100, -50, 100)
    else:
        momentum_score = 50
    
    # Composite usage score
    usage_score = (vol_growth_score * 0.4 + velocity_score * 0.4 + momentum_score * 0.2)
    
    # Usage level
    if usage_score > 80:
        level = 'extreme'
    elif usage_score > 60:
        level = 'high'
    elif usage_score > 40:
        level = 'moderate'
    else:
        level = 'low'
    
    return {
        'usage_score': round(usage_score, 1),
        'usage_level': level,
        'volume_growth_7d': round(vol_growth, 4),
        'velocity': round(velocity, 6),
        'recent_momentum': round(momentum_score, 1)
    }


def compute_mispricing_divergence(coin_details: Dict, market_df: pd.DataFrame) -> Dict:
    """
    Detects narrative vs fundamentals divergence.
    
    High-conviction mispricings:
    - High usage + low narrative = UNDERVALUED
    - Low usage + high narrative = OVERVALUED (avoid)
    - High usage + high narrative = consensus (wait for pullback)
    - Low usage + low narrative = too early or dead (filter)
    
    Args:
        coin_details (dict): From DataFetcher
        market_df (pd.DataFrame): Market data
        
    Returns:
        dict: {
            'mispricing_score': float (-100 to +100, positive = undervalued),
            'mispricing_type': str ('undervalued', 'consensus', 'overvalued', 'dead'),
            'narrative_score': float,
            'usage_score': float,
            'divergence_magnitude': float
        }
    """
    narrative = compute_narrative_presence_score(coin_details)
    usage = compute_onchain_usage_score(market_df)
    
    narrative_score = narrative['narrative_score']
    usage_score = usage['usage_score']
    
    # Divergence = usage - narrative (positive = more fundamentals than hype)
    divergence = usage_score - narrative_score
    
    # Classify mispricing type
    high_usage = usage_score > 60
    high_narrative = narrative_score > 60
    
    if high_usage and not high_narrative:
        mispricing_type = 'undervalued'
        mispricing_score = min(100, divergence)  # Cap at 100
    elif high_narrative and not high_usage:
        mispricing_type = 'overvalued'
        mispricing_score = max(-100, divergence)  # Floor at -100
    elif high_usage and high_narrative:
        mispricing_type = 'consensus'
        mispricing_score = 0  # Consensus = fairly valued
    else:
        mispricing_type = 'dead'
        mispricing_score = 0  # Too early or dead
    
    return {
        'mispricing_score': round(mispricing_score, 1),
        'mispricing_type': mispricing_type,
        'narrative_score': round(narrative_score, 1),
        'usage_score': round(usage_score, 1),
        'divergence_magnitude': round(abs(divergence), 1)
    }


def compute_sentiment_vs_fundamentals_score(coin_details: Dict, market_df: pd.DataFrame) -> Dict:
    """
    Primary screening dimension: Behavioral Mispricing.
    
    Scores the "ignoring" opportunity: high usage with low narrative presence.
    
    Args:
        coin_details (dict): From DataFetcher
        market_df (pd.DataFrame): Market data
        
    Returns:
        dict: {
            'mispricing_opportunity_score': float (0-100, higher = more undervalued),
            'verdict': str ('strong_buy', 'buy', 'hold', 'sell', 'avoid'),
            'narrative_intensity': str,
            'onchain_activity': str,
            'divergence': float
        }
    """
    mispricing = compute_mispricing_divergence(coin_details, market_df)
    narrative = compute_narrative_presence_score(coin_details)
    usage = compute_onchain_usage_score(market_df)
    
    # Scoring: favor undervalued + low narrative (boring) + high usage
    if mispricing['mispricing_type'] == 'undervalued':
        # Boring but growing = ideal
        if narrative['narrative_intensity'] in ['low', 'moderate']:
            opp_score = min(100, 50 + mispricing['divergence_magnitude'] / 2)
            verdict = 'strong_buy'
        else:
            opp_score = 50 + mispricing['divergence_magnitude'] / 4
            verdict = 'buy'
    elif mispricing['mispricing_type'] == 'consensus':
        opp_score = 50
        verdict = 'hold'
    elif mispricing['mispricing_type'] == 'overvalued':
        opp_score = 30
        verdict = 'sell'
    else:  # dead
        opp_score = 20
        verdict = 'avoid'
    
    return {
        'mispricing_opportunity_score': round(opp_score, 1),
        'verdict': verdict,
        'narrative_intensity': narrative['narrative_intensity'],
        'onchain_activity': usage['usage_level'],
        'divergence': round(mispricing['divergence_magnitude'], 1),
        'details': {
            'narrative': round(narrative['narrative_score'], 1),
            'usage': round(usage['usage_score'], 1),
            'type': mispricing['mispricing_type']
        }
    }
