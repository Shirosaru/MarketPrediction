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
from foundation.signals import (
    compute_onchain_momentum, 
    compute_fundamental_score, 
    compute_supply_dynamics, 
    is_liquidity_viable,
    compute_technical_confirmation
)

def get_recommendation(row):
    """Refined decision logic for identifying explosive opportunities."""
    if not row['liq_viable']:
        return "AVOID (Liquidity Risk)"
    
    # Explosive Setup: Strong Momentum + Tech Confirmation + Good Fundamentals
    if row['tech_confirmed'] and row['momentum'] > 60 and row['fundamentals'] > 20:
        return "★ EXPLOSIVE BUY (Confirmed)"
    
    if row['tech_confirmed'] and row['total_score'] > 40:
        return "BUY (Technical + Quality)"
    
    if row['total_score'] > 45:
        return "ACCUMULATE (Fundamental Strength)"
    
    if row['tech_confirmed']:
        return "WATCH (Trend Alignment)"
        
    if row['momentum'] > 70:
        return "WATCH (Pure Momentum)"
        
    return "NEUTRAL"

def main():
    print("--- Starting Altcoin Explosion Pipeline V3 (Full Strategy) ---")
    
    # 1. Update Universe
    UNIVERSE_LIMIT = 400
    print(f"Step 1: Refreshing Universe (Top {UNIVERSE_LIMIT})...")
    raw_coins = get_market_data(UNIVERSE_LIMIT)
    universe = filter_universe(raw_coins)
    print(f"  Filtered Universe Size: {len(universe)}")
    
    # Initialize components
    fetcher = DataFetcher()
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
    store = FeatureStore(db_path=os.path.join(base_dir, "MarketData", "market_analysis_v3.duckdb"), 
                         data_dir=os.path.join(base_dir, "MarketData", "market_data_v3"))
    
    # Results container
    final_results = []
    
    # 2. Fetch & Process
    # limit for demo
    test_limit = 40
    print(f"Step 2: Processing Top {test_limit} tokens with Full Signal Stack...")
    
    processed_count = 0
    for i, coin in enumerate(universe):
        if processed_count >= test_limit:
            break
            
        coin_id = coin['id']
        symbol = coin['symbol']
        print(f"  [{processed_count+1}/{test_limit}] Analyzing {symbol}...")
        
        try:
            # A. Phase 2: Liquidity Check
            tickers = fetcher.fetch_tickers(coin_id)
            liq_stats = is_liquidity_viable(tickers)
            
            # B. Fetch Market Data (90d)
            market_df = fetcher.fetch_market_chart(coin_id, days=90)
            if market_df.empty:
                continue
                
            # C. Phase 3: Technical Confirmation
            tech_stats = compute_technical_confirmation(market_df)
            
            # D. Phase 1 Expansion: Fundamentals & Supply
            details = fetcher.fetch_coin_details(coin_id)
            if not details:
                print(f"    - Skipping {symbol}: Could not fetch coin details (Rate limit?)")
                time.sleep(10)
                continue
            momentum_score = compute_onchain_momentum(market_df)
            fundamental_score = compute_fundamental_score(market_df, details)
            supply_stats = compute_supply_dynamics(market_df, details)
            
            current_mom = momentum_score.iloc[-1] if not momentum_score.empty else 0
            
            # Combine into result
            res = {
                'symbol': symbol,
                'id': coin_id,
                'mcap': details.get('mcap', 0),
                'momentum': round(current_mom, 2),
                'fundamentals': round(fundamental_score, 2),
                'total_score': round((current_mom + fundamental_score) / 2, 2),
                'liq_viable': liq_stats['viable'],
                'avg_spread': liq_stats['avg_spread'],
                'tech_confirmed': tech_stats['confirmed'],
                'trend': tech_stats['trend'],
                'rsi': tech_stats['rsi'],
                'inflation': supply_stats['inflation_rate'],
                'fdv_mcap_ratio': supply_stats['fdv_mcap_ratio']
            }
            res['recommendation'] = get_recommendation(res)
            final_results.append(res)
            
            # Store
            store.save_market_data(market_df, symbol)
            
            processed_count += 1
            time.sleep(1.5) # Rate limit respect
            
        except Exception as e:
            print(f"    - Error processing {symbol}: {e}")
            continue

    # 3. Output Results
    df_results = pd.DataFrame(final_results)
    if not df_results.empty:
        # Sort by total score and recommendation priority
        df_results = df_results.sort_values(by=['total_score'], ascending=False)
        
        print("\n--- Final Screener Results V3 ---")
        cols = ['symbol', 'total_score', 'trend', 'rsi', 'recommendation']
        print(df_results[cols].head(20))
        
        base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
        output_file = os.path.join(base_dir, "Results", "pipeline_results_v3.csv")
        df_results.to_csv(output_file, index=False)
        print(f"\nDetailed results saved to: {output_file}")
    
    store.close()
    print("\n--- Pipeline V3 Completed ---")

if __name__ == "__main__":
    main()
