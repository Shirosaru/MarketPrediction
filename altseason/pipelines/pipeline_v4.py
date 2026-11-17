import os
import sys
import json
import pandas as pd
import numpy as np
import time

# Add parent directories to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from foundation.universe import get_market_data, filter_universe
from foundation.fetchers import DataFetcher
from foundation.storage import FeatureStore
from foundation.signals import (
    compute_onchain_momentum, 
    compute_fundamental_score, 
    compute_supply_dynamics, 
    is_liquidity_viable,
    compute_technical_confirmation,
    compute_growth_regime,
    classify_market_regime
)
import requests
from foundation.clustering import cluster_tokens, rank_peer_relative
from foundation.conviction import compute_unified_conviction_score

def fetch_btc_dominance(default=50.0):
    try:
        r = requests.get("https://api.coingecko.com/api/v3/global", timeout=20)
        return float(r.json()['data']['market_cap_percentage']['btc'])
    except Exception:
        return default

BINANCE = "https://data-api.binance.vision/api/v3"

def binance_chart(symbol: str, days: int = 90) -> pd.DataFrame:
    """Daily close/volume from Binance public market data (no key, generous limits)."""
    try:
        r = requests.get(f"{BINANCE}/klines", params={"symbol": f"{symbol}USDT", "interval": "1d", "limit": days}, timeout=20)
        r.raise_for_status()
        k = r.json()
        if not k:
            return pd.DataFrame()
        df = pd.DataFrame({'close': [float(x[4]) for x in k], 'vol': [float(x[7]) for x in k]},
                          index=pd.to_datetime([x[0] for x in k], unit='ms').floor('D'))
        df.index.name = 'date'
        return df
    except Exception:
        return pd.DataFrame()

def lite_universe(limit: int):
    """One CoinGecko markets call (with backoff), keeping coins tradable on Binance USDT."""
    rows = []
    for attempt in range(6):
        r = requests.get("https://api.coingecko.com/api/v3/coins/markets",
                         params={'vs_currency': 'usd', 'order': 'market_cap_desc', 'per_page': 250, 'page': 1}, timeout=30)
        if r.status_code == 429:
            time.sleep(int(r.headers.get('retry-after', 60)) + 5)
            continue
        r.raise_for_status()
        rows = r.json()
        break
    from foundation.universe import STABLECOIN_KEYWORDS, EXCLUDE_LIST, MIN_MARKET_CAP, MIN_DAILY_VOLUME
    out = []
    for c in rows:
        sym = c['symbol'].upper()
        name = c['name'].lower()
        if (c.get('market_cap') or 0) < MIN_MARKET_CAP or (c.get('total_volume') or 0) < MIN_DAILY_VOLUME:
            continue
        if sym in EXCLUDE_LIST or any(kw in name or kw in sym.lower() for kw in STABLECOIN_KEYWORDS):
            continue
        out.append(c)
    return out[:limit]

def main():
    print("--- Starting Altcoin Explosion Pipeline V4 (Advanced Alpha) ---")
    lite = os.environ.get("PIPELINE_MODE", "lite") == "lite"
    t_start = time.time()
    # Wall-clock budget keeps us under the wrapper's step timeout so results are always written
    budget_sec = int(os.environ.get("PIPELINE_BUDGET_SEC", "1500"))
    
    # 1. Update Universe
    UNIVERSE_LIMIT = int(os.environ.get("PIPELINE_UNIVERSE", "250"))
    print(f"Step 1: Refreshing Universe (Top {UNIVERSE_LIMIT})...")
    if lite:
        universe = [{'id': c['id'], 'symbol': c['symbol'].upper(), 'row': c} for c in lite_universe(UNIVERSE_LIMIT)]
    else:
        universe = filter_universe(get_market_data(UNIVERSE_LIMIT))
    print(f"  Filtered Universe Size: {len(universe)}")
    
    # Initialize components
    fetcher = DataFetcher()
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
    store = FeatureStore(db_path=os.path.join(base_dir, "MarketData", "market_analysis_v4.duckdb"), 
                         data_dir=os.path.join(base_dir, "MarketData", "market_data_v4"))
    
    # Market regime context (BTC trend/chop + real dominance instead of the 50% default)
    btc_dominance = fetch_btc_dominance()
    btc_df = binance_chart('BTC') if lite else fetcher.fetch_market_chart('bitcoin', days=90)
    mkt = classify_market_regime(btc_df)
    btc_ret_30d = mkt['ret_30d']
    print(f"  BTC dominance: {btc_dominance:.1f}% | regime: {mkt['regime']} (eff {mkt['efficiency']}, 30d {btc_ret_30d:+.1%})")
    
    # Results container
    raw_results = []
    
    # 2. Fetch & Process
    test_limit = UNIVERSE_LIMIT
    print(f"Step 2: Processing Top {test_limit} tokens with Advanced Signals...")
    
    processed_count = 0
    for i, coin in enumerate(universe):
        if processed_count >= test_limit:
            break
        if time.time() - t_start > budget_sec:
            print(f"  Time budget {budget_sec}s reached; finalizing with {processed_count} tokens")
            break
            
        coin_id = coin['id']
        symbol = coin['symbol']
        print(f"  [{processed_count+1}/{test_limit}] Analyzing {symbol}...")
        
        try:
            # A. Phase 2: Liquidity Check
            if lite:
                row = coin['row']
                tickers = None
                liq_stats = {'viable': (row.get('total_volume') or 0) >= 5_000_000}
                market_df = binance_chart(symbol)
                if not market_df.empty:
                    supply = row.get('circulating_supply') or 0
                    market_df['mcap'] = market_df['close'] * supply
                    market_df['est_supply'] = supply
            else:
                tickers = fetcher.fetch_tickers(coin_id)
                liq_stats = is_liquidity_viable(tickers)
                market_df = fetcher.fetch_market_chart(coin_id, days=90)
            if market_df.empty:
                continue
                
            # C. Phase 2.2: Regime Detection
            regime_stats = compute_growth_regime(market_df)
            
            # D. Phase 3 & 1 Expansion
            tech_stats = compute_technical_confirmation(market_df)
            if lite:
                # Dev/social stats need per-coin CoinGecko calls; omitted in lite mode
                details = {'symbol': symbol, 'mcap': row.get('market_cap') or 0,
                           'circulating_supply': row.get('circulating_supply') or 0,
                           'total_supply': row.get('total_supply') or 0, 'max_supply': row.get('max_supply') or 0,
                           'fdv': row.get('fully_diluted_valuation') or 0}
            else:
                details = fetcher.fetch_coin_details(coin_id)
            if not details: continue
            
            momentum_score = compute_onchain_momentum(market_df)
            fundamental_score = compute_fundamental_score(market_df, details)
            supply_stats = compute_supply_dynamics(market_df, details)
            
            current_mom = momentum_score.iloc[-1] if not momentum_score.empty else 0
            
            # E. Conviction Scoring
            conviction_data = {'conviction_score': 'N/A', 'rotation_stage': 'N/A', 'non_consensus': False}
            try:
                details['dev_data'] = details
                conviction_result = compute_unified_conviction_score(
                    details, market_df, tickers=tickers, btc_dominance=btc_dominance)
                conviction_data = {
                    'conviction_score': conviction_result['conviction_score'],
                    'conviction_level': conviction_result['conviction_level'],
                    'rotation_stage': conviction_result['rotation_stage'],
                    'non_consensus': conviction_result['non_consensus']
                }
            except Exception as conv_e:
                pass
            
            # Relative strength vs BTC over 30d: in chop, only coins beating BTC are worth holding
            coin_ret_30d = float(market_df['close'].iloc[-1] / market_df['close'].iloc[-31] - 1) if len(market_df) > 31 else 0.0
            vol_30d = float(market_df['close'].pct_change().tail(30).std() or 0)
            
            raw_results.append({
                'symbol': symbol,
                'rel_strength_30d': round(coin_ret_30d - btc_ret_30d, 4),
                'vol_30d': round(vol_30d, 4),
                'market_regime': mkt['regime'],
                'id': coin_id,
                'mcap': details.get('mcap', 0),
                'momentum': round(current_mom, 2),
                'fundamentals': round(fundamental_score, 2),
                'total_score': round((current_mom + fundamental_score) / 2, 2),
                'conviction_score': conviction_data.get('conviction_score', 'N/A'),
                'conviction_level': conviction_data.get('conviction_level', 'N/A'),
                'rotation_stage': conviction_data.get('rotation_stage', 'N/A'),
                'non_consensus': conviction_data.get('non_consensus', False),
                'liq_viable': liq_stats['viable'],
                'growth_regime': regime_stats['growth_regime'],
                'regime_state': regime_stats['state'],
                'technical_confirmed': tech_stats['confirmed'],
                'rsi': tech_stats['rsi'],
                'inflation': supply_stats['inflation_rate'],
                'fdv_mcap_ratio': supply_stats['fdv_mcap_ratio']
            })
            
            # Store
            store.save_market_data(market_df, symbol)
            
            processed_count += 1
            
            # Incremental save every 10 coins
            if processed_count % 10 == 0:
                base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
                partial_file = os.path.join(base_dir, "Results", "pipeline_results_v4_partial.csv")
                pd.DataFrame(raw_results).to_csv(partial_file, index=False)
                print(f"    - Saved partial results ({processed_count} tokens) to {partial_file}")

            # Respect CG rate limit (demo version is quite strict)
            # 2.0s sleep + 3 calls per coin means ~6-8s per coin, safer for long runs.
            time.sleep(0.2 if lite else 2.0)
            
        except Exception as e:
            print(f"    - Error processing {symbol}: {e}")
            continue

    # 3. Post-Processing: Clustering & Peer Ranking
    df_results = pd.DataFrame(raw_results)
    if not df_results.empty:
        print("\nStep 3: Performing Archetype Clustering & Peer Ranking...")
        df_results = cluster_tokens(df_results, n_clusters=max(2, min(5, len(df_results)//10)))
        df_results = rank_peer_relative(df_results)

        # The absolute stage classifier labels everything 'early'; rank within the universe instead
        r30 = df_results['rel_strength_30d'].rank(pct=True)
        late = (r30 > 0.8) & (df_results['rsi'] > 65)
        early = (r30 > 0.5) & (df_results['rsi'] < 60) & ~late
        df_results['rotation_stage'] = np.where(late, 'late', np.where(early, 'early', 'mid'))
        df_results.loc[(r30 <= 0.3), 'rotation_stage'] = 'lagging'
        
        # Final Ranking Strategy:
        # Boost tokens in growth regime and high peer ranking
        df_results['final_alpha_score'] = df_results['total_score']
        # Squeeze/breakout flags only pay off in a trending market; in chop they are mostly false breakouts
        regime_w = 0.0 if mkt['regime'] == 'chop' else (0.5 if mkt['regime'] == 'trend_down' else 1.0)
        df_results.loc[df_results['growth_regime'], 'final_alpha_score'] += 10 * regime_w
        df_results.loc[df_results['peer_rank'] <= 3, 'final_alpha_score'] += 5
        # Reward relative strength vs BTC, penalize high realized volatility and unconfirmed trends
        df_results['final_alpha_score'] += (df_results['rel_strength_30d'].clip(-0.3, 0.3) * 50)
        df_results['final_alpha_score'] -= (df_results['vol_30d'].clip(0, 0.15) * 100)
        df_results.loc[~df_results['technical_confirmed'], 'final_alpha_score'] -= 5
        df_results.loc[~df_results['liq_viable'], 'final_alpha_score'] -= 10
        # In chop/downtrend, 'early' 3-10x labels are not supported by the data
        if mkt['regime'] != 'trend_up':
            df_results['conviction_level'] = df_results['conviction_level'].replace({'very_high': 'high'})
        
        # Walk-forward test (scripts/validate_signal.py): the relative-strength signal has IC ~0 and
        # top-quintile alts lagged BTC in chop/downtrend, so only trend_up carries a long-alt edge.
        df_results['recommendation'] = 'long_alt_ok' if mkt['regime'] == 'trend_up' else 'no_edge_prefer_btc_or_cash'
        # Go/no-go: every validated gate must pass. JEPA scores only count once scripts/jepa_gonogo.py validates out of sample.
        res_dir = os.path.join(os.path.dirname(__file__), '..', '..', 'Results')
        jv, js = os.path.join(res_dir, 'jepa_validation.json'), os.path.join(res_dir, 'jepa_scores.csv')
        jepa_ok = os.path.exists(jv) and json.load(open(jv)).get('validated', False)
        if os.path.exists(js):
            df_results = df_results.merge(pd.read_csv(js), on='symbol', how='left')
        else:
            df_results['jepa_p_go'] = np.nan
        df_results['jepa_validated'] = jepa_ok
        evp = os.path.join(res_dir, 'ev_decision.json')
        ev_go = os.path.exists(evp) and json.load(open(evp)).get('decision') == 'GO'
        df_results['go_nogo'] = np.where(
            (mkt['regime'] == 'trend_up') & ev_go & jepa_ok & (df_results['jepa_p_go'] > 0.55) & df_results['technical_confirmed'] & df_results['liq_viable'],
            'GO', 'NO-GO')
        df_results = df_results.sort_values(by='final_alpha_score', ascending=False)
        
        print("\n--- Final Advanced Screener Results V4 ---")
        cols = ['symbol', 'conviction_score', 'conviction_level', 'rotation_stage', 'non_consensus', 'total_score', 'final_alpha_score', 'peer_rank', 'regime_state']
        print(df_results[cols].head(25))
        
        base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
        output_file = os.path.join(base_dir, "Results", "pipeline_results_v4.csv")
        df_results.to_csv(output_file, index=False)
        print(f"\nAdvanced results saved to: {output_file}")
    
    store.close()
    print("\n--- Pipeline V4 Completed ---")

if __name__ == "__main__":
    main()
