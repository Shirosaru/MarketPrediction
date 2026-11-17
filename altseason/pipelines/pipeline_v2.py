import os
import sys
import json
import pandas as pd
import time

# Add parent directories to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from foundation.universe import get_market_data, filter_universe
from foundation.fetchers import DataFetcher
from foundation.storage import FeatureStore
from foundation.normalization import normalize_features
from foundation.signals import (
    compute_onchain_momentum, 
    compute_fundamental_score, 
    compute_supply_dynamics, 
    is_liquidity_viable
)

def main():
    print("--- Starting Altcoin Explosion Pipeline V2 ---")
    
    # 1. Update Universe (Phase 0.1)
    # Using existing universe.py logic
    UNIVERSE_LIMIT = 300 # Slightly larger for V2
    print(f"Step 1: Refreshing Universe (Top {UNIVERSE_LIMIT})...")
    raw_coins = get_market_data(UNIVERSE_LIMIT)
    universe = filter_universe(raw_coins)
    print(f"  Filtered Universe Size: {len(universe)}")
    
    # Initialize components
    fetcher = DataFetcher()
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
    store = FeatureStore(db_path=os.path.join(base_dir, "MarketData", "market_analysis_v2.duckdb"), 
                         data_dir=os.path.join(base_dir, "MarketData", "market_data_v2"))
    
    # Results container
    final_results = []
    
    # 2. Fetch & Process (Phase 0.2, 1, & 2)
    # We'll limit for testing to avoid rate limits, but enough to see diversity
    test_limit = 30
    print(f"Step 2: Processing Top {test_limit} tokens with Liquidity & Supply filters...")
    
    processed_count = 0
    for i, coin in enumerate(universe):
        if processed_count >= test_limit:
            break
            
        coin_id = coin['id']
        symbol = coin['symbol']
        print(f"  [{processed_count+1}/{test_limit}] Analyzing {symbol} ({coin_id})...")
        
        try:
            # A. Phase 2: Liquidity Viability Check (FAIL FAST)
            tickers = fetcher.fetch_tickers(coin_id)
            liq_stats = is_liquidity_viable(tickers)
            
            if not liq_stats['viable']:
                print(f"    - Skipping {symbol}: Insufficient Liquidity (Avg Spread: {liq_stats['avg_spread']}%)")
                continue
            
            # B. Fetch OHLCV & Supply estimation
            market_df = fetcher.fetch_market_chart(coin_id, days=90)
            if market_df.empty:
                continue
                
            # C. Fetch Dev & Social snapshot
            details = fetcher.fetch_coin_details(coin_id)
            
            # D. Compute Signals
            momentum_score = compute_onchain_momentum(market_df)
            fundamental_score = compute_fundamental_score(market_df, details)
            supply_stats = compute_supply_dynamics(market_df, details)
            
            current_mom = momentum_score.iloc[-1] if not momentum_score.empty else 0
            
            # Store metadata
            final_results.append({
                'symbol': symbol,
                'id': coin_id,
                'mcap': details.get('mcap', 0),
                'onchain_momentum': round(current_mom, 2),
                'fundamental_growth': round(fundamental_score, 2),
                'inflation_rate': supply_stats['inflation_rate'],
                'fdv_mcap_ratio': supply_stats['fdv_mcap_ratio'],
                'avg_spread': liq_stats['avg_spread'],
                'total_score': round((current_mom + fundamental_score) / 2, 2)
            })
            
            # Store in FeatureStore
            store.save_market_data(market_df, symbol)
            
            processed_count += 1
            
            # Respect CG rate limit (demo version is quite strict)
            time.sleep(1.5)
            
        except Exception as e:
            print(f"    - Error processing {symbol}: {e}")
            continue

    # 3. Output Results
    df_results = pd.DataFrame(final_results)
    if not df_results.empty:
        df_results = df_results.sort_values(by='total_score', ascending=False)
        print("\n--- Final Rankings V2 (Top Total Score) ---")
        print(df_results[['symbol', 'onchain_momentum', 'fundamental_growth', 'inflation_rate', 'total_score']].head(15))
        
        base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
        output_file = os.path.join(base_dir, "Results", "pipeline_results_v2.csv")
        df_results.to_csv(output_file, index=False)
        print(f"\nResults saved to: {output_file}")
    
    store.close()
    print("\n--- Pipeline V2 Completed ---")

if __name__ == "__main__":
    main()
