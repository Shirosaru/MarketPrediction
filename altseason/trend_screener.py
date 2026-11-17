import pandas as pd
import yfinance as yf
import requests
import time
import sys
import os
import argparse
import numpy as np
from termcolor import colored

# Ensure import from package
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# from altseason.data import fetch_yahoo_data # Not used in batch mode
from AltcoinRL_Modern.inference import predict_single_coin

def format_yahoo_symbol(symbol):
    """Convert standard symbol to Yahoo format."""
    symbol = symbol.upper()
    if symbol == 'BTC': return 'BTC-USD'
    if symbol == 'ETH': return 'ETH-USD'
    if '-' not in symbol:
        return f"{symbol}-USD"
    return symbol
# We can reuse formatting but might need custom fetching for batching

def get_top_n_coins(limit=2000, currency='usd'):
    """Fetch top N coins from CoinGecko."""
    url = "https://api.coingecko.com/api/v3/coins/markets"
    per_page = 250
    pages = (limit // per_page) + 1
    
    all_coins = []
    print(f"Fetching top {limit} coins from CoinGecko...")
    
    for page in range(1, pages + 1):
        params = {
            'vs_currency': currency,
            'order': 'market_cap_desc',
            'per_page': per_page,
            'page': page,
            'sparkline': 'false'
        }
        try:
            resp = requests.get(url, params=params)
            resp.raise_for_status()
            data = resp.json()
            if not data:
                break
            all_coins.extend(data)
            print(f"  Page {page}/{pages} fetched ({len(data)} coins)")
            time.sleep(1.2) # Rate limit
        except Exception as e:
            print(f"  Error fetching page {page}: {e}")
            break
            
    return all_coins[:limit]

def batch_download_data(tickers, period="2y"):
    """
    Download data using ThreadPoolExecutor because yf.download batching 
    is failing in this environment. Using Ticker.history seems more robust.
    """
    import concurrent.futures
    
    # Remove duplicates and ensure valid strings
    tickers = list(set([t for t in tickers if isinstance(t, str)]))
    
    print(f"Downloading data for {len(tickers)} tickers using ThreadPool...")
    all_data = {}
    
    print(f"Downloading data for {len(tickers)} tickers using ThreadPool (Binance API)...")
    all_data = {}
    
    def fetch_one(t):
        # t is like "BTC-USD". We need "BTCUSDT" for Binance usually.
        # Clean the symbol
        raw_sym = t.replace('-USD', '').replace('=', '').upper()
        # Common peg mappings if needed, but for screener just try appending USDT
        pair = f"{raw_sym}USDT"
        
        try:
            # Binance API: Klines
            # limit=365 (1 year) is enough for 200 SMA
            # Use Binance.US since .com is geo-blocked (451)
            url = "https://api.binance.us/api/v3/klines"
            params = {'symbol': pair, 'interval': '1d', 'limit': 400} 
            
            resp = requests.get(url, params=params, timeout=5)
            
            if resp.status_code == 200:
                data = resp.json()
                # Binance columns: Open Time, Open, High, Low, Close, Volume, Close Time...
                # We need OHL C V
                cols = ['timestamp', 'open', 'high', 'low', 'close', 'volume', 'close_time', 'q_vol', 'trades', 'tb_base', 'tb_quote', 'ignore']
                df = pd.DataFrame(data, columns=cols)
                
                # Convert types
                df['date'] = pd.to_datetime(df['timestamp'], unit='ms')
                num_cols = ['open', 'high', 'low', 'close', 'volume']
                df[num_cols] = df[num_cols].apply(pd.to_numeric)
                
                df = df.set_index('date')
                return t, df
            else:
                 # print(f"Failed {pair}: {resp.status_code} {resp.reason}")
                 pass
        except Exception as e:
            # print(f"Exc {pair}: {e}")
            pass
        return t, None

    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as executor:
        futures = {executor.submit(fetch_one, t): t for t in tickers}
        completed = 0
        for future in concurrent.futures.as_completed(futures):
            t, df = future.result()
            if df is not None and not df.empty:
                all_data[t] = df
            completed += 1
            if completed % 50 == 0:
                print(f"  {completed}/{len(tickers)}...")
            
    return all_data

def compute_indicators(df):
    """
    Compute SMAs, RS, and other metrics needed for Minervini.
    """
    if len(df) < 260: # Need at least 200 days + some buffer
        return None
        
    df = df.copy()
    # Ensure cols lower
    df.columns = [c.lower() for c in df.columns]
    if 'adj close' in df.columns:
        df['price'] = df['adj close']
    elif 'close' in df.columns:
        df['price'] = df['close']
    else:
        return None
        
    # SMAs
    df['sma_50'] = df['price'].rolling(window=50).mean()
    df['sma_150'] = df['price'].rolling(window=150).mean()
    df['sma_200'] = df['price'].rolling(window=200).mean()
    
    # 52 Week High/Low
    df['year_high'] = df['price'].rolling(window=260).max()
    df['year_low'] = df['price'].rolling(window=260).min()
    
    # RSI (14)
    delta = df['price'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    df['rsi'] = 100 - (100 / (1 + rs))
    
    # Volume MA
    if 'volume' in df.columns:
        df['vol_ma_20'] = df['volume'].rolling(window=20).mean()
    
    return df

def check_minervini(df, ticker):
    """
    Run the strict Minervini Trend Template checks.
    Returns dict of details if Pass, else None.
    """
    if df is None or df.empty:
        return None
        
    curr = df.iloc[-1]
    
    price = curr['price']
    sma_50 = curr['sma_50']
    sma_150 = curr['sma_150']
    sma_200 = curr['sma_200']
    year_low = curr['year_low']
    year_high = curr['year_high']
    
    # Check 1: Price > 150 SMA and > 200 SMA
    c1 = price > sma_150 and price > sma_200
    
    # Check 2: 150 SMA > 200 SMA
    c2 = sma_150 > sma_200
    
    # Check 3: 200 SMA trending up (look back 20 days)
    # Using iloc[-22] vs [-1] roughly 1 month
    prev_sma_200 = df.iloc[-22]['sma_200'] if len(df) > 22 else sma_200
    c3 = sma_200 > prev_sma_200
    
    # Check 4: 50 SMA > 150 SMA and > 200 SMA
    c4 = sma_50 > sma_150 and sma_50 > sma_200
    
    # Check 5: Price > 50 SMA
    c5 = price > sma_50
    
    # Check 6: Price >= 1.3 * 52-week low (30% above low)
    c6 = price >= (1.3 * year_low)
    
    # Check 7: Price >= 0.75 * 52-week high (Within 25% of high)
    c7 = price >= (0.75 * year_high)
    
    # Bonus: Volume Spike
    vol_spike = False
    if 'vol_ma_20' in curr and curr['vol_ma_20'] > 0:
        vol_spike = curr['volume'] > (1.5 * curr['vol_ma_20'])
    
    # Tier 1: Strict Minervini
    pass_strict = c1 and c2 and c3 and c4 and c5 and c6 and c7
    
    # Tier 2: Moderate / Recovery Setup
    # Must be above 200 SMA and 50 SMA (Trend is Up)
    # But filters on 150SMA alignment or High proximity are relaxed
    pass_tier2 = (price > sma_200) and (price > sma_50) and (price > 1.2 * year_low)
    
    tier = None
    if pass_strict:
        tier = "Strict"
    elif pass_tier2:
        tier = "Tier 2"
    
    if tier:
        return {
            'Symbol': ticker,
            'Price': price,
            'Tier': tier,
            'SMA_50': sma_50,
            'SMA_200': sma_200,
            '%_Above_Low': (price / year_low) - 1.0,
            '%_Below_High': (price / year_high) - 1.0,
            'RSI': curr['rsi'],
            'Vol_Spike': vol_spike
        }
    return None

# from altseason.run_gmma import run_pipeline_gmma

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--limit', type=int, default=1000, help='Number of coins to screen (100-2000)')
    parser.add_argument('--models-dir', default='models', help='Models directory')
    parser.add_argument('--predict', action='store_true', default=True, help='Run ML predictions for hits')
    parser.add_argument('--no-predict', action='store_false', dest='predict', help='Skip ML predictions')
    parser.add_argument('--threads', type=int, default=1, help='Not used in current batch logic but good to have')
    args = parser.parse_args()
    
    # 1. Get List
    coins = get_top_n_coins(args.limit)
    tickers_map = {c['symbol'].upper(): c['symbol'].upper() for c in coins} # Simpler map for now
    # We still need format_yahoo_symbol? No we do custom clean in fetch_one.
    # Just pass the symbols.
    yf_tickers = list(tickers_map.values())
    
    # 2. Download Data
    data_map = batch_download_data(yf_tickers)
    
    results = []
    print(f"\nScanning {len(data_map)} downloaded tickers for Trend Template...")
    
    for ticker, df in data_map.items():
        # Compute Indicators
        try:
            df_ind = compute_indicators(df)
            res = check_minervini(df_ind, ticker)
            if res:
                # Find original symbol name if possible
                sym = ticker.replace('-USD', '').replace('USDT', '')
                res['Symbol'] = sym
                
                # Run ML Prediction if requested
                if args.predict:
                    # We need to ensure models exist. If not, it will return error or try to train (which might fail if no history)
                    # We use 3m and 6m as requested
                    # Modern RL Prediction
                    model_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "AltcoinRL_Modern", "altcoin_rl_agent.zip")
                    action = predict_single_coin(df_ind, model_path)
                    
                    if action is not None:
                        action_map = {0: 'HOLD', 1: 'BUY', 2: 'SELL'}
                        act_str = action_map.get(action, 'UNKNOWN')
                        res['RL_Action'] = act_str
                        res['RL_Score'] = 1 if action == 1 else (-1 if action == 2 else 0)
                        # Use a colored output for action
                        if action == 1:
                            pred_str = f"| RL: {colored(act_str, 'green', attrs=['bold'])}"
                        elif action == 2:
                             pred_str = f"| RL: {colored(act_str, 'red')}"
                        else:
                             pred_str = f"| RL: {act_str}"
                    else:
                        pred_str = "| RL: N/A"
                        res['RL_Action'] = "N/A"
                        res['RL_Score'] = -99
                    
                    # Backwards compatibility
                    res['Pred_3m'] = np.nan
                    res['Pred_6m'] = np.nan
                else:
                    pred_str = ""
                    res['Pred_3m'] = np.nan
                    res['Pred_6m'] = np.nan

                results.append(res)
                
                tier = res['Tier']
                color = "green" if tier == "Strict" else "yellow"
                print(colored(f"[FOUND] {sym} ({tier}) - RSI: {res['RSI']:.1f} {pred_str}", color))
        except Exception as e:
            # print(f"Err {ticker}: {e}")
            pass
            
    # 3. Output
    print(f"\nTotal Found: {len(results)}")
    
    if results:
        res_df = pd.DataFrame(results)
        # Sort by Tier, then RL_Score (descending)
        res_df['TierRank'] = res_df['Tier'].map({'Strict': 1, 'Tier 2': 2})
        res_df = res_df.sort_values(by=['TierRank', 'RL_Score'], ascending=[True, False])
        res_df = res_df.drop(columns=['TierRank'])
        
        filename = f"trend_screener_results_{int(time.time())}.csv"
        res_df.to_csv(filename, index=False)
        print(f"Saved results to {filename}")
        cols_to_show = ['Symbol', 'Tier', 'Price', 'RSI', 'RL_Action', '%_Below_High']
        print(res_df[cols_to_show].head(20).to_string())
    else:
        print("No coins met the criteria.")

if __name__ == "__main__":
    main()
