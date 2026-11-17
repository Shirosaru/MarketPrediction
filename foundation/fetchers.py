
"""
foundation.fetchers
-------------------
Provides classes and functions to fetch market, on-chain, and fundamental data from external APIs (CoinGecko, DeFiLlama, etc.).

Responsibilities:
- Download historical and real-time data for assets
- Handle API rate limits and retries
- Provide a unified interface for data fetching
"""

import requests
import pandas as pd
import time
import logging
from datetime import datetime, timedelta
from typing import List, Dict, Optional
from foundation import load_config


class DataFetcher:
    """
    Fetches market, on-chain, and fundamental data from APIs.
    Handles rate limits and provides helper methods for various data types.
    """
    def __init__(self, cg_api_key: Optional[str] = None):
        """
        Args:
            cg_api_key (str, optional): CoinGecko API key for higher rate limits.
        """
        config = load_config()
        self.cg_base_url = config["coingecko_api_url"]
        self.dl_base_url = config["defillama_api_url"]
        self.headers = {"accept": "application/json"}
        if cg_api_key:
            self.headers["x-cg-demo-api-key"] = cg_api_key

    def _request(self, url: str, params: Dict = None) -> Optional[requests.Response]:
        """
        Internal helper with Exponential Backoff for 429 Errors.
        Args:
            url (str): API endpoint
            params (dict): Query parameters
        Returns:
            requests.Response or None
        """
        max_retries = 5
        for i in range(max_retries):
            try:
                resp = requests.get(url, params=params, headers=self.headers)
                if resp.status_code == 429:
                    wait_time = 70 * (i + 1) # Wait slightly over a minute
                    logging.warning(f"    - Rate limit (429) on {url}. Waiting {wait_time}s (Attempt {i+1})...")
                    time.sleep(wait_time)
                    continue
                resp.raise_for_status()
                return resp
            except Exception as e:
                if i == max_retries - 1:
                    logging.error(f"    - Request failed after {max_retries} attempts: {e}")
                time.sleep(5)
        return None

    def fetch_market_chart(self, coin_id: str, days: int = 90) -> pd.DataFrame:
        """Fetch historical market chart (price, mcap, volume) and supply data."""
        url = f"{self.cg_base_url}/coins/{coin_id}/market_chart"
        params = {
            "vs_currency": "usd",
            "days": days,
            "interval": "daily"
        }
        try:
            resp = self._request(url, params=params)
            if not resp: return pd.DataFrame()
            data = resp.json()
            
            p = pd.DataFrame(data['prices'], columns=['timestamp', 'close'])
            m = pd.DataFrame(data['market_caps'], columns=['timestamp', 'mcap'])
            v = pd.DataFrame(data['total_volumes'], columns=['timestamp', 'vol'])
            
            df = p.merge(m, on='timestamp').merge(v, on='timestamp')
            df['date'] = pd.to_datetime(df['timestamp'], unit='ms').dt.floor('D')
            
            # Estimate circulating supply from mcap and close price if not directly provided
            df['est_supply'] = df['mcap'] / df['close']
            
            df = df.drop(columns=['timestamp']).set_index('date')
            df = df[~df.index.duplicated(keep='last')]
            return df.sort_index()
        except Exception as e:
            print(f"  Error fetching OHLCV for {coin_id}: {e}")
            return pd.DataFrame()

    def fetch_coin_details(self, coin_id: str) -> Dict:
        """Fetch comprehensive coin details including supply and social stats."""
        url = f"{self.cg_base_url}/coins/{coin_id}"
        params = {
            "localization": "false",
            "tickers": "false",
            "market_data": "true",
            "community_data": "true",
            "developer_data": "true"
        }
        try:
            resp = self._request(url, params=params)
            if not resp: return {}
            data = resp.json()
            
            market = data.get('market_data', {})
            dev = data.get('developer_data', {})
            comm = data.get('community_data', {})
            
            return {
                'symbol': data.get('symbol', '').upper(),
                'mcap': market.get('market_cap', {}).get('usd', 0),
                'circulating_supply': market.get('circulating_supply', 0),
                'total_supply': market.get('total_supply', 0),
                'max_supply': market.get('max_supply', 0),
                'fdv': market.get('fully_diluted_valuation', {}).get('usd', 0),
                'twitter_followers': comm.get('twitter_followers', 0),
                'reddit_subscribers': comm.get('reddit_subscribers', 0),
                'forks': dev.get('forks', 0),
                'stars': dev.get('stars', 0),
                'pull_request_contributors': dev.get('pull_request_contributors', 0),
                'commit_count_4w': dev.get('commit_count_4_weeks', 0)
            }
        except Exception as e:
            print(f"  Error fetching details for {coin_id}: {e}")
            return {}

    def fetch_defillama_tvl(self, protocol_slug: str) -> pd.DataFrame:
        """Fetch historical TVL from DeFiLlama."""
        url = f"{self.dl_base_url}/historicalChainTvl/{protocol_slug}"
        try:
            resp = requests.get(url)
            resp.raise_for_status()
            data = resp.json()
            df = pd.DataFrame(data)
            df['date'] = pd.to_datetime(df['date'], unit='s').dt.floor('D')
            df = df.rename(columns={'tvl': 'tvl'}).set_index('date')
            return df.sort_index()
        except Exception as e:
            # Fallback to protocol endpoint if chain fails
            url = f"{self.dl_base_url}/protocol/{protocol_slug}"
            try:
                resp = requests.get(url)
                resp.raise_for_status()
                data = resp.json()
                if 'tvl' in data:
                    df = pd.DataFrame(data['tvl'])
                    df['date'] = pd.to_datetime(df['date'], unit='s').dt.floor('D')
                    df = df.rename(columns={'totalLiquidityUSD': 'tvl'}).set_index('date')
                    return df.sort_index()
            except:
                pass
            print(f"  Error fetching TVL for {protocol_slug}: {e}")
            return pd.DataFrame()

    def fetch_github_activity(self, cg_id: str) -> Dict:
        """Fetch GitHub stats specifically."""
        details = self.fetch_coin_details(cg_id)
        return {
            'forks': details.get('forks', 0),
            'stars': details.get('stars', 0),
            'pull_request_contributors': details.get('pull_request_contributors', 0),
            'commit_count_4w': details.get('commit_count_4w', 0)
        }

    def fetch_tickers(self, coin_id: str) -> List[Dict]:
        """Fetch exchange tickers for liquidity analysis (spread, depth)."""
        url = f"{self.cg_base_url}/coins/{coin_id}/tickers"
        try:
            resp = self._request(url)
            if not resp: return []
            data = resp.json()
            return data.get('tickers', [])
        except Exception as e:
            print(f"  Error fetching tickers for {coin_id}: {e}")
            return []
