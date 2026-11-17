import os
import sys
import json
import pandas as pd

# Add parent directories to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from foundation.universe import get_market_data, filter_universe
from foundation.fetchers import DataFetcher
from foundation.storage import FeatureStore
from foundation.normalization import normalize_features
from foundation.signals import compute_onchain_momentum, compute_fundamental_score

def main():
    print("--- Starting Altcoin Explosion Pipeline V1 ---")
    
    # 1. Update Universe (Phase 0.1)
    # Using existing universe.py logic
    UNIVERSE_LIMIT = 500 # Keep it small for test
    print(f"Step 1: Refreshing Universe (Top {UNIVERSE_LIMIT})...")
    raw_coins = get_market_data(UNIVERSE_LIMIT)
    universe = filter_universe(raw_coins)
    print(f"  Filtered Universe Size: {len(universe)}")
    
    # Initialize components
    fetcher = DataFetcher()
    # Use paths relative to project root
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
    store = FeatureStore(db_path=os.path.join(base_dir, "MarketData", "market_analysis.duckdb"), 
                         data_dir=os.path.join(base_dir, "MarketData", "market_data"))
    
    # Results container
    final_results = []
    
    # 2. Fetch & Process (Phase 0.2 & 1)
    # For testing, we'll limit to top 20 tokens to avoid rate limits
    test_limit = 20
    print(f"Step 2: Processing Top {test_limit} tokens...")
    
    for i, coin in enumerate(universe[:test_limit]):
        coin_id = coin['id']
        symbol = coin['symbol']
        print(f"  [{i+1}/{test_limit}] Processing {symbol} ({coin_id})...")
        
        # A. Fetch OHLCV
        market_df = fetcher.fetch_ohlcv(coin_id, days=90)
        if market_df.empty:
            continue
            
        # B. Fetch Dev GitHub Stats
        dev_stats = fetcher.fetch_github_activity(coin_id)
        
        # C. Fetch TVL (Optional, if applicable)
        tvl_df = pd.DataFrame()
        # For certain known DeFi coins, we could fetch TVL
        # if symbol in ['AAVE', 'UNI', 'LDO', 'MKR']:
        #     tvl_df = fetcher.fetch_defillama_tvl(coin_id)
            
        # D. Store Raw Data
        store.save_market_data(market_df, symbol)
        
        # E. Compute Signals
        momentum_score = compute_onchain_momentum(market_df)
        fundamental_score = compute_fundamental_score(market_df, dev_stats, tvl_df)
        
        current_mom = momentum_score.iloc[-1] if not momentum_score.empty else 0
        
        final_results.append({
            'symbol': symbol,
            'id': coin_id,
            'mcap': coin['mcap'],
            'onchain_momentum': round(current_mom, 2),
            'fundamental_growth': round(fundamental_score, 2),
            'total_score': round((current_mom + fundamental_score) / 2, 2)
        })
        
        # Respect CG rate limit (demo version is quite strict)
        if (i+1) % 5 == 0:
            time.sleep(2)

    # 3. Output Results
    df_results = pd.DataFrame(final_results)
    if not df_results.empty:
        df_results = df_results.sort_values(by='total_score', ascending=False)
        print("\n--- Final Rankings (Top Total Score) ---")
        print(df_results[['symbol', 'onchain_momentum', 'fundamental_growth', 'total_score']].head(10))
        
        base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
        output_file = os.path.join(base_dir, "Results", "pipeline_results_v1.csv")
        df_results.to_csv(output_file, index=False)
        print(f"\nResults saved to: {output_file}")
    
    store.close()
    print("\n--- Pipeline Completed ---")

if __name__ == "__main__":
    import time
    main()
