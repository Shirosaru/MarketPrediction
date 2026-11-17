import cachetools
import logging

# Simple disk cache using cachetools
from cachetools import TTLCache

# Global cache for expensive API calls (e.g., CoinGecko, DeFiLlama)
api_cache = TTLCache(maxsize=1000, ttl=3600)  # 1 hour TTL

def cache_api_call(key, fetch_fn, *args, **kwargs):
    if key in api_cache:
        logging.info(f"Cache hit for {key}")
        return api_cache[key]
    logging.info(f"Cache miss for {key}, fetching...")
    result = fetch_fn(*args, **kwargs)
    api_cache[key] = result
    return result
