"""
foundation.conviction
---------------------
Unified conviction scorer combining all 6 primary screening dimensions.
Outputs conviction score, rotation stage, and thesis invalidation flags.

Responsibilities:
- Integrate economic reality, capital structure, mispricing, liquidity, regulatory, and regime
- Assign conviction score (0-100) and non-consensus signal
- Classify rotation stage (Early, Mid, Late)
- Flag thesis invalidation triggers
"""

import pandas as pd
import numpy as np
import logging
from typing import Dict, Optional, List
from datetime import datetime

from foundation.fundamentals import (
    compute_economic_reality_score,
    score_capital_structure,
    analyze_dilution_risk
)
from foundation.mispricing import (
    compute_sentiment_vs_fundamentals_score,
    compute_onchain_usage_score,
    compute_narrative_presence_score
)
from foundation.signals import is_liquidity_viable, compute_onchain_momentum

logger = logging.getLogger(__name__)


def score_liquidity_and_rotation(tickers: Optional[List[Dict]] = None, market_df: Optional[pd.DataFrame] = None) -> Dict:
    """
    Dimension 4: Liquidity & Rotation Readiness.
    
    Checks:
    - Spot liquidity (bid-ask spread < 1%)
    - Exchange presence (3+ major exchanges)
    - Holder distribution (implies potential for rotation)
    - Absence of euphoric funding rates
    
    Args:
        tickers (list): Ticker data from CoinGecko (includes spreads)
        market_df (pd.DataFrame): Market data
        
    Returns:
        dict: {
            'liquidity_score': float (0-100),
            'rotation_readiness': str ('ready', 'approaching', 'not_ready'),
            'spread_ideal': bool (< 1%),
            'exchange_presence': int,
            'funding_rate_healthy': bool
        }
    """
    liquidity_score = 50  # Default neutral
    
    if tickers:
        liquidity = is_liquidity_viable(tickers)
        if liquidity['viable']:
            spread_score = np.clip(100 - (liquidity['avg_spread'] * 100), 0, 100)
            exchange_score = min(100, liquidity['active_exchanges'] * 15)
            liquidity_score = (spread_score * 0.6 + exchange_score * 0.4)
    
    spread_ideal = liquidity_score > 70
    exchange_presence = 3
    funding_rate_healthy = True  # Placeholder; requires dYdX/Bybit API
    
    # Rotation readiness
    if liquidity_score > 75 and exchange_presence >= 3:
        readiness = 'ready'
    elif liquidity_score > 60:
        readiness = 'approaching'
    else:
        readiness = 'not_ready'
    
    return {
        'liquidity_score': round(liquidity_score, 1),
        'rotation_readiness': readiness,
        'spread_ideal': spread_ideal,
        'exchange_presence': exchange_presence,
        'funding_rate_healthy': funding_rate_healthy
    }


def score_regulatory_tolerance(coin_details: Dict) -> Dict:
    """
    Dimension 5: Regulatory & Jurisdictional Tolerance.
    
    Heuristic scoring (full assessment requires domain expertise):
    - Infrastructure tokens = higher tolerance
    - Clear utility = higher tolerance
    - Stablecoins/payments = regulatory arbitrage opportunity
    
    Args:
        coin_details (dict): From DataFetcher
        
    Returns:
        dict: {
            'regulatory_score': float (0-100),
            'regulatory_risk': str ('low', 'medium', 'high'),
            'infrastructure_aligned': bool,
            'utility_clear': bool
        }
    """
    # Placeholder scoring based on available data
    # Real implementation: requires analysis of chain governance, use case, jurisdiction
    
    commit_count = coin_details.get('dev_data', {}).get('commit_count_4w', 100)
    
    # Infrastructure = active development + proven utility
    infrastructure_aligned = commit_count > 50
    utility_clear = True  # Assume true unless obvious payment/speculation token
    
    # Base score
    reg_score = 60  # Neutral baseline
    if infrastructure_aligned:
        reg_score += 20
    if utility_clear:
        reg_score += 10
    
    reg_score = np.clip(reg_score, 0, 100)
    
    # Risk level
    if reg_score > 75:
        risk = 'low'
    elif reg_score > 50:
        risk = 'medium'
    else:
        risk = 'high'
    
    return {
        'regulatory_score': round(reg_score, 1),
        'regulatory_risk': risk,
        'infrastructure_aligned': infrastructure_aligned,
        'utility_clear': utility_clear
    }


def score_market_regime_alignment(market_df: pd.DataFrame, btc_dominance: float = 50) -> Dict:
    """
    Dimension 6: Market Regime Alignment.
    
    Assumes:
    - BTC dominance > 55% = consolidation (alts underperform)
    - BTC dominance 40-55% = rotation (select alts outperform)
    - BTC dominance < 40% = alt season (all alts can perform)
    
    Args:
        market_df (pd.DataFrame): Market data
        btc_dominance (float): BTC dominance % (default 50 = neutral)
        
    Returns:
        dict: {
            'regime_alignment_score': float (0-100),
            'regime': str ('consolidation', 'rotation', 'alt_season'),
            'btc_dominance': float,
            'asset_positioned': bool
        }
    """
    # Market regime classification
    if btc_dominance > 55:
        regime = 'consolidation'
        regime_score = 30  # Alts struggle
    elif btc_dominance > 40:
        regime = 'rotation'
        regime_score = 70  # Select alts outperform
    else:
        regime = 'alt_season'
        regime_score = 85  # All alts can perform
    
    # Check if asset is positioned (momentum > 0)
    if market_df is not None and 'close' in market_df.columns:
        momentum = compute_onchain_momentum(market_df).iloc[-1] if len(market_df) > 0 else 50
        positioned = momentum > 50
        regime_score = (regime_score * 0.7 + momentum * 0.3)
    else:
        positioned = False
    
    return {
        'regime_alignment_score': round(regime_score, 1),
        'regime': regime,
        'btc_dominance': round(btc_dominance, 1),
        'asset_positioned': positioned
    }


def classify_rotation_stage(
    economic_reality: Dict,
    mispricing: Dict,
    liquidity: Dict,
    narrative_score: float
) -> Dict:
    """
    Classifies asset rotation stage: Early, Mid, Late.
    
    Early: High conviction, low narrative, high fundamentals, approaching liquidity
    Mid: Growing narrative, proven fundamentals, ready liquidity
    Late: Obvious, crowded, high narrative, peak momentum
    
    Args:
        economic_reality (dict): From compute_economic_reality_score()
        mispricing (dict): From compute_sentiment_vs_fundamentals_score()
        liquidity (dict): From score_liquidity_and_rotation()
        narrative_score (float): Narrative presence score (0-100)
        
    Returns:
        dict: {
            'stage': str ('early', 'mid', 'late'),
            'stage_score': float (0-100),
            'conviction_premium': float (age/narrative bonus for early)
        }
    """
    # Early: strong fundamentals + low narrative + undervalued + not liquid yet
    early_score = (
        (economic_reality['economic_reality_score'] / 100) * 30 +
        (mispricing['mispricing_opportunity_score'] / 100) * 30 +
        ((100 - narrative_score) / 100) * 30 +
        ((100 - liquidity['liquidity_score']) / 100) * 10
    )
    
    # Mid: growing narrative + proven use + approaching liquidity
    mid_score = (
        (economic_reality['economic_reality_score'] / 100) * 25 +
        (50 / 100) * 25 +  # Narrative normalized to 50 for mid stage
        (liquidity['liquidity_score'] / 100) * 30 +
        (mispricing['mispricing_opportunity_score'] / 100) * 20
    )
    
    # Late: high narrative + high liquidity + consensus
    late_score = (
        (narrative_score / 100) * 40 +
        (liquidity['liquidity_score'] / 100) * 40 +
        (50 / 100) * 20  # Opportunity score normalized lower
    )
    
    # Pick the highest stage
    scores = {'early': early_score, 'mid': mid_score, 'late': late_score}
    stage = max(scores, key=scores.get)
    stage_score = scores[stage]
    
    # Conviction premium for early/boring assets
    if stage == 'early' and narrative_score < 40:
        conviction_premium = 15  # Early + boring = higher upside
    elif stage == 'mid' and mispricing['verdict'] in ['strong_buy', 'buy']:
        conviction_premium = 10
    else:
        conviction_premium = 0
    
    return {
        'stage': stage,
        'stage_score': round(stage_score, 1),
        'conviction_premium': round(conviction_premium, 1)
    }


def flag_thesis_invalidation(
    economic_reality: Dict,
    dilution_risk: Dict,
    onchain_usage: Dict,
    narrative: Dict
) -> Dict:
    """
    Identifies signals that would invalidate the investment thesis.
    
    Thesis invalidation triggers:
    - Revenue collapses (usage drops > 20% in 30d)
    - Emission cliff hits (large unlock)
    - Narrative crowding explodes (twitter + dev activity surge)
    - Usage turns negative (churn > onboarding)
    
    Args:
        economic_reality (dict): From compute_economic_reality_score()
        dilution_risk (dict): From analyze_dilution_risk()
        onchain_usage (dict): From compute_onchain_usage_score()
        narrative (dict): From compute_narrative_presence_score()
        
    Returns:
        dict: {
            'thesis_invalidation_flags': [str],
            'risk_level': str ('green', 'yellow', 'red'),
            'exit_signals': [str]
        }
    """
    flags = []
    exit_signals = []
    
    # 1. Revenue collapse
    if onchain_usage['usage_score'] < 30:
        flags.append('usage_collapsed')
        exit_signals.append('On-chain usage < 30 (revenue risk)')
    
    # 2. Emission cliff
    if dilution_risk['risk_level'] in ['high', 'critical']:
        flags.append('emission_cliff_approaching')
        exit_signals.append(f"FDV/mcap ratio {dilution_risk['fdv_mcap_ratio']} (unlock risk)")
    
    # 3. Narrative explosion (late entry risk)
    if narrative['narrative_intensity'] == 'extreme':
        flags.append('narrative_crowding')
        exit_signals.append('Narrative intensity extreme (crowded)')
    
    # 4. Capital structure deterioration
    if economic_reality['verdict'] == 'reject':
        flags.append('capital_structure_failing')
        exit_signals.append('Economic reality score < 40 (unsustainable)')
    
    # Risk level
    if len(flags) >= 3:
        risk_level = 'red'
    elif len(flags) >= 1:
        risk_level = 'yellow'
    else:
        risk_level = 'green'
    
    return {
        'thesis_invalidation_flags': flags,
        'risk_level': risk_level,
        'exit_signals': exit_signals
    }


def compute_unified_conviction_score(
    coin_details: Dict,
    market_df: pd.DataFrame,
    tickers: Optional[List[Dict]] = None,
    btc_dominance: float = 50
) -> Dict:
    """
    MAIN FUNCTION: Computes unified conviction score across all 6 dimensions.
    
    Args:
        coin_details (dict): From DataFetcher.fetch_coin_details()
        market_df (pd.DataFrame): Market data
        tickers (list, optional): Ticker data for liquidity check
        btc_dominance (float): Current BTC dominance %
        
    Returns:
        dict: {
            'conviction_score': float (0-100),
            'non_consensus': bool (high upside potential),
            'rotation_stage': str ('early', 'mid', 'late'),
            'expected_return': str (rough return potential),
            'thesis_invalidation': [str] (exit triggers),
            'risk_level': str ('green', 'yellow', 'red'),
            'dimensions': {
                '1_economic_reality': float,
                '2_capital_structure': float,
                '3_mispricing': float,
                '4_liquidity': float,
                '5_regulatory': float,
                '6_regime_alignment': float
            },
            'metadata': {
                'timestamp': str,
                'symbol': str,
                'stage_details': dict
            }
        }
    """
    symbol = coin_details.get('symbol', 'UNKNOWN')
    
    # Compute all dimensions
    dim1_economic = compute_economic_reality_score(coin_details, market_df)
    dim2_capital = score_capital_structure(coin_details, market_df)
    dim3_mispricing = compute_sentiment_vs_fundamentals_score(coin_details, market_df)
    dim4_liquidity = score_liquidity_and_rotation(tickers, market_df)
    dim5_regulatory = score_regulatory_tolerance(coin_details)
    dim6_regime = score_market_regime_alignment(market_df, btc_dominance)
    
    # Weighted conviction score
    conviction_score = (
        dim1_economic['economic_reality_score'] * 0.25 +  # Most important
        dim2_capital['capital_structure_score'] * 0.20 +
        dim3_mispricing['mispricing_opportunity_score'] * 0.20 +
        dim4_liquidity['liquidity_score'] * 0.15 +
        dim5_regulatory['regulatory_score'] * 0.10 +
        dim6_regime['regime_alignment_score'] * 0.10
    )
    
    # Non-consensus signal
    narrative = compute_narrative_presence_score(coin_details)
    non_consensus = (
        dim3_mispricing['verdict'] in ['strong_buy', 'buy'] and
        narrative['narrative_intensity'] in ['low', 'moderate']
    )
    
    # Rotation stage
    stage = classify_rotation_stage(
        dim1_economic,
        dim3_mispricing,
        dim4_liquidity,
        narrative['narrative_score']
    )
    
    # Thesis invalidation
    onchain_usage = compute_onchain_usage_score(market_df)
    dilution_risk = analyze_dilution_risk(coin_details, market_df)
    invalidation = flag_thesis_invalidation(
        dim1_economic,
        dilution_risk,
        onchain_usage,
        narrative
    )
    
    # Expected return (heuristic)
    if stage['stage'] == 'early' and non_consensus:
        expected_return = '3-10x (early, undervalued)'
    elif stage['stage'] == 'mid' and conviction_score > 70:
        expected_return = '1-3x (mid rotation, proven)'
    elif stage['stage'] == 'late':
        expected_return = '0-1x (late, crowded)'
    else:
        expected_return = 'Inconclusive'
    
    return {
        'conviction_score': round(conviction_score, 1),
        'conviction_level': (
            'very_high' if conviction_score > 80 else
            'high' if conviction_score > 65 else
            'moderate' if conviction_score > 50 else
            'low'
        ),
        'non_consensus': non_consensus,
        'rotation_stage': stage['stage'],
        'conviction_premium': stage['conviction_premium'],
        'expected_return': expected_return,
        'thesis_invalidation': invalidation['thesis_invalidation_flags'],
        'exit_signals': invalidation['exit_signals'],
        'risk_level': invalidation['risk_level'],
        'dimensions': {
            '1_economic_reality': round(dim1_economic['economic_reality_score'], 1),
            '2_capital_structure': round(dim2_capital['capital_structure_score'], 1),
            '3_mispricing_opportunity': round(dim3_mispricing['mispricing_opportunity_score'], 1),
            '4_liquidity_readiness': round(dim4_liquidity['liquidity_score'], 1),
            '5_regulatory_tolerance': round(dim5_regulatory['regulatory_score'], 1),
            '6_regime_alignment': round(dim6_regime['regime_alignment_score'], 1)
        },
        'metadata': {
            'timestamp': str(datetime.now()),
            'symbol': symbol,
            'btc_dominance': btc_dominance,
            'stage_details': {
                'stage': stage['stage'],
                'stage_score': stage['stage_score'],
                'narrative_intensity': narrative['narrative_intensity'],
                'liquidity_status': dim4_liquidity['rotation_readiness'],
                'regulatory_risk': dim5_regulatory['regulatory_risk']
            }
        }
    }
