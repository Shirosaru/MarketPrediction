import requests
import json
import time
import os
from foundation import load_config
from foundation.validation import validate_market_data


# Load config at module level
_config = load_config()
MIN_MARKET_CAP = _config["min_market_cap"]
MIN_DAILY_VOLUME = _config["min_daily_volume"]
UNIVERSE_LIMIT = _config["universe_limit"]
STABLECOIN_KEYWORDS = _config["stablecoin_keywords"]
EXCLUDE_LIST = set(_config["exclude_list"])

def get_market_data(limit=2000):
    """Fetch broad market data from CoinGecko."""
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
        raise ValueError("limit must be a nonnegative integer")
    url = "https://api.coingecko.com/api/v3/coins/markets"
    per_page = 250
    pages = (limit + per_page - 1) // per_page
    all_coins = []
    import logging
    logging.info(f"Fetching market data for top {limit} coins...")
    from foundation.cache import cache_api_call
    for page in range(1, pages + 1):
        params = {
            'vs_currency': 'usd',
            'order': 'market_cap_desc',
            'per_page': per_page,
            'page': page,
            'sparkline': 'false'
        }
        def fetch_page():
            max_retries = 3
            for attempt in range(max_retries):
                try:
                    resp = requests.get(url, params=params)
                    if resp.status_code == 429:
                        wait = 60 * (reveal := attempt + 1)
                        logging.warning(f"  Rate limit hit (429). Waiting {wait}s...")
                        time.sleep(wait)
                        continue
                    resp.raise_for_status()
                    return resp.json()
                except Exception as e:
                    logging.error(f"  Error fetching page {page} on attempt {attempt+1}: {e}")
                    if attempt == max_retries - 1:
                        logging.error(f"  Max retries reached for page {page}. Skipping.")
                        return []
                    time.sleep(5)
            return []
        data = cache_api_call(f"market_data_page_{page}", fetch_page)
        if not data:
            break
        all_coins.extend(data)
        logging.info(f"  Page {page}/{pages} fetched ({len(data)} coins)")
        time.sleep(2.0)
    return all_coins[:limit]

def filter_universe(coins):
    """Apply aggressive Phase 0.1 filters."""
    from foundation.fetchers import DataFetcher
    fetcher = DataFetcher()
    
    universe = []
    import logging
    logging.info(f"Applying filters and checking dev activity for {len(coins)} candidates...")
    
    # We only check dev activity for those that pass financial filters to save API calls
    for i, c in enumerate(coins):
        symbol = c['symbol'].upper()
        name = c['name'].lower()
        mcap = c.get('market_cap', 0) or 0
        vol = c.get('total_volume', 0) or 0
        
        # 1. Min Market Cap
        if mcap < MIN_MARKET_CAP:
            continue
            
        # 2. Min Daily Volume
        if vol < MIN_DAILY_VOLUME:
            continue
            
        # 3. Stablecoin / Wrapper Exclusion
        is_stable = any(kw in name or kw in symbol.lower() for kw in STABLECOIN_KEYWORDS)
        is_manual_exclude = symbol in EXCLUDE_LIST
        
        if is_stable or is_manual_exclude:
            continue
            
        # 4. Dead Repo / Abandoned check (Phase 0.1)
        # We check GitHub activity via CG for the survivors
        # To avoid being blocked, we'll only check the top candidates or limit the rate
        try:
            # Note: This is an expensive call in terms of rate limits. Use cache.
            from foundation.cache import cache_api_call
            def fetch_dev():
                return fetcher.fetch_github_activity(c['id'])
            dev_data = cache_api_call(f"github_activity_{c['id']}", fetch_dev)
            commit_count = dev_data.get('commit_count_4w', 0)
            if commit_count == 0:
                continue
        except Exception as e:
            logging.warning("Could not check developer activity for %s: %s", c['id'], e)
            continue

        universe.append({
            'symbol': symbol,
            'id': c['id'],
            'name': c['name'],
            'mcap': mcap,
            'vol': vol,
            'vol_to_mcap': vol / mcap if mcap > 0 else 0,
            'commit_count_4w': commit_count
        })
        
        if len(universe) % 10 == 0:
            logging.info(f"  Universe size: {len(universe)} (Processed {i+1}/{len(coins)})")
        
        # Rate limit safety for the per-coin calls
        # 1000 coins * 0.8s = 800s (~13 mins) just for universe filtering
        time.sleep(0.8)
        
    return universe

def main(run_backtest=False):
    from foundation.provenance import log_provenance
    raw_coins = get_market_data(UNIVERSE_LIMIT)
    log_provenance("universe_raw_fetched", {"count": len(raw_coins)})
    universe = filter_universe(raw_coins)
    import logging
    logging.info(f"\nUniversity filtering complete:")
    logging.info(f"  Total coins checked: {len(raw_coins)}")
    logging.info(f"  Final universe size: {len(universe)}")

    # Validate with Pandera
    import pandas as pd
    df = pd.DataFrame(universe)
    # Cast numeric columns to float for Pandera validation
    for col in ["mcap", "vol", "vol_to_mcap"]:
        if col in df:
            df[col] = df[col].astype(float)
    try:
        df_valid = validate_market_data(df)
        logging.info("  Data validation passed.")
    except Exception as e:
        logging.error(f"  Data validation failed: {e}")
        return

    # Save to file
    output_path = os.path.join(os.path.dirname(__file__), "universe_tickers.json")
    with open(output_path, "w") as f:
        json.dump(df_valid.to_dict(orient="records"), f, indent=4)
    logging.info(f"  Universe saved to: {output_path}")
    log_provenance("universe_saved", {"output_path": output_path, "count": len(df_valid)})

    # Backtesting hook
    if run_backtest:
        try:
            from altseason.backtest import run_backtest
            logging.info("Running backtest on universe...")
            run_backtest(df_valid)
        except ImportError:
            logging.warning("Backtest module not found. Skipping backtest.")
        except Exception as e:
            logging.error(f"Backtest failed: {e}")

if __name__ == "__main__":
    main()
