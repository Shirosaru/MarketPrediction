import argparse
import pandas as pd
import requests
import time
import json
from datetime import datetime
from typing import Dict
import sys
import os

# Ensure we can import from the package root
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from altseason.run_gmma import run_pipeline_gmma as run_pipeline
from altseason.data import fetch_yahoo_data
from AltcoinRL_Modern.inference import predict_single_coin
from foundation.fetchers import DataFetcher
from foundation.conviction import compute_unified_conviction_score
from foundation.technical_indicators import score_technical_extremes, calculate_rsi, calculate_atr, calculate_macd
from foundation.risk_management import (
    calculate_dynamic_stop_loss,
    calculate_staggered_exits,
    calculate_time_based_stop,
    synthesize_exit_signal
)


# Default focus list
PRED_CAP = 1.0  # max |predicted return| (100%) accepted from GMMA
MIN_MODEL_ACC = 75.0
_summary = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'Results', 'gmma_trained_summary.csv')
MODEL_ACC = dict(pd.read_csv(_summary)[['symbol', '1m_acc_pct']].values) if os.path.exists(_summary) else {}
# Purged out-of-sample test (scripts/validate_gmma.py): GMMA must beat the naive-direction baseline by a margin
_val = os.path.join(os.path.dirname(_summary), 'gmma_validation.csv')
MIN_EDGE = 0.05
GMMA_EDGE = float(pd.read_csv(_val).query("horizon == '1m'")['edge'].mean()) if os.path.exists(_val) else 0.0
FOCUS_COINS = ['BTC', 'ETH', 'ARB', 'POL', 'AVAX']

def price_stage(df):
    """Stage from 30d move and RSI; the conviction scorer's absolute classifier labels nearly everything 'early'."""
    close = df['close']
    if len(close) < 31:
        return 'N/A'
    ret30 = close.iloc[-1] / close.iloc[-31] - 1
    rsi = float(calculate_rsi(close).iloc[-1])
    if ret30 < -0.10:
        return 'lagging'
    if ret30 > 0.20 and rsi > 65:
        return 'late'
    return 'early' if (ret30 > 0 and rsi < 60) else 'mid'


def calculate_comprehensive_exit_signals(df: pd.DataFrame, symbol: str, conviction_data: dict) -> Dict:
    """
    Calculate all exit signals: RSI, ATR stops, staggered exits, time stops.
    
    Returns dict with all risk management signals for output CSV.
    """
    if df.empty or len(df) < 30:
        return {
            'rsi_current': 'N/A',
            'technical_recommendation': 'N/A',
            'overbought_probability': 'N/A',
            'staggered_exit_30': 'N/A',
            'staggered_exit_50': 'N/A',
            'staggered_exit_80': 'N/A',
            'trail_stop': 'N/A',
            'suggested_tp': 'N/A',
            'suggested_sl': 'N/A',
            'thesis_invalid': conviction_data.get('exit_signals', 'None')
        }
    
    try:
        # Extract OHLC
        close = df['close']
        high = df['high'] if 'high' in df.columns else close
        low = df['low'] if 'low' in df.columns else close
        
        # 1. Technical extremes (RSI, Stochastic, Bollinger)
        tech_scores = score_technical_extremes(close, high, low)
        rsi_current = tech_scores['rsi_current']
        overbought_prob = tech_scores['overbought_probability']
        tech_recommendation = tech_scores['recommendation']
        
        # 2. ATR and dynamic stops
        entry_price = close.iloc[-20]  # Entry 20 days ago (roughly 1 month)
        current_price = close.iloc[-1]
        
        stops = calculate_dynamic_stop_loss(entry_price, high, low, close, atr_period=14, atr_multiplier=2.0)
        suggested_sl = stops['stop_loss_price']
        
        # 3. Staggered exits at profit targets
        scaling = calculate_staggered_exits(entry_price, current_price, position_size=1.0)
        stag_30 = scaling['target_30_price']
        stag_50 = scaling['target_50_price']
        stag_80 = scaling['target_80_price']
        suggested_tp = stag_80  # Most aggressive profit target
        
        # 4. Trailing stop (recent swing low + buffer)
        recent_low = low.iloc[-20:].min()
        atr_val = calculate_atr(high, low, close, 14).iloc[-1]
        trail_stop = recent_low - (atr_val * 0.5) if atr_val > 0 else 'N/A'
        
        # 5. Thesis invalidation from conviction
        thesis_invalid = conviction_data.get('exit_signals', 'None')
        
        return {
            'rsi_current': round(rsi_current, 2),
            'technical_recommendation': tech_recommendation,
            'overbought_probability': round(overbought_prob, 1),
            'staggered_exit_30': round(stag_30, 8),
            'staggered_exit_50': round(stag_50, 8),
            'staggered_exit_80': round(stag_80, 8),
            'trail_stop': round(trail_stop, 8) if isinstance(trail_stop, float) else 'N/A',
            'suggested_tp': round(suggested_tp, 8),
            'suggested_sl': round(suggested_sl, 8),
            'thesis_invalid': thesis_invalid
        }
    except Exception as e:
        print(f"  Exit signal error for {symbol}: {e}")
        return {
            'rsi_current': 'ERR',
            'technical_recommendation': 'N/A',
            'overbought_probability': 'N/A',
            'staggered_exit_30': 'N/A',
            'staggered_exit_50': 'N/A',
            'staggered_exit_80': 'N/A',
            'trail_stop': 'N/A',
            'suggested_tp': 'N/A',
            'suggested_sl': 'N/A',
            'thesis_invalid': 'N/A'
        }


def get_top_1000_coins(currency='usd'):
    """Fetch top 1000 coins from CoinGecko by market cap."""
    url = "https://api.coingecko.com/api/v3/coins/markets"
    params = {
        'vs_currency': currency,
        'order': 'market_cap_desc',
        'per_page': 250,
        'page': 1,
        'sparkline': 'false'
    }
    
    all_coins = []
    for page in range(1, 5): # 4 pages of 250 = 1000
        params['page'] = page
        try:
            print(f"Fetching page {page} from CoinGecko...")
            resp = requests.get(url, params=params)
            resp.raise_for_status()
            data = resp.json()
            if not data:
                break
            all_coins.extend(data)
            time.sleep(1.5) # rate limit respect
        except Exception as e:
            print(f"Error fetching page {page}: {e}")
            break
            
    return all_coins

def format_yahoo_symbol(symbol):
    """Convert standard symbol to Yahoo format."""
    symbol = symbol.upper()
    # Manual corrections for common issues if needed
    if symbol == 'BTC': return 'BTC-USD'
    if symbol == 'ETH': return 'ETH-USD'
    return f"{symbol}-USD"

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['focus', 'screen'], default='focus', help='Run on focus list or screen top 1000')
    parser.add_argument('--horizons', default="1,3,6,9,12,18", help="Comma separated months")
    parser.add_argument('--limit', type=int, default=1000, help='Limit number of coins to screen')
    parser.add_argument('--models-dir', default='models', help='Directory to load pre-trained models from')
    parser.add_argument('--checkpoints-dir', default='checkpoints', help='Directory containing per-coin RL checkpoints (default: checkpoints)')
    parser.add_argument('--symbols-csv', type=str, default=None, help='Path to CSV file with a symbol column to use as the screening list')
    args = parser.parse_args()

    horizons = [int(h) if '.' not in h else float(h) for h in args.horizons.split(',')]

    symbols_to_run = []
    results = []  # <-- Fix: initialize results list

    if args.symbols_csv:
        # Load symbols from provided CSV file (expects a 'symbol' column)
        df_symbols = pd.read_csv(args.symbols_csv)
        if 'symbol' not in df_symbols.columns:
            raise ValueError(f"CSV file {args.symbols_csv} must contain a 'symbol' column.")
        symbols_to_run = [str(s).upper() for s in df_symbols['symbol'].tolist()]
        print(f"Loaded {len(symbols_to_run)} symbols from {args.symbols_csv}")
    elif args.mode == 'focus':
        symbols_to_run = FOCUS_COINS
    else:
        print("Fetching Top 1000 list...")
        coins_data = get_top_1000_coins()
        # sort by market cap just in case
        coins_data.sort(key=lambda x: x.get('market_cap', 0) or 0, reverse=True)
        # take top N
        coins_data = coins_data[:args.limit]
        symbols_to_run = [c['symbol'].upper() for c in coins_data]
    
    print(f"Starting analysis for {len(symbols_to_run)} coins: {symbols_to_run[:10]}...")
    
    rl_model_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "AltcoinRL_Modern", "altcoin_rl_agent.zip")
    
    for i, symbol in enumerate(symbols_to_run):
        y_sym = format_yahoo_symbol(symbol)
        try:
            print(f"[{i+1}/{len(symbols_to_run)}] Analyze {y_sym}...")
            df = fetch_yahoo_data(y_sym)
            if df.empty:
                print(f"No data for {y_sym}")
                continue

            # 1. GMMA ML Predictions (Next months)
            res = run_pipeline(df, horizons_months=horizons, models_dir=args.models_dir)
            
            # 2. Modern RL Predictions (Current and Historical)
            # To provide "RL scores for each month", we evaluate the agent on current and past data points
            # 1m RL = RL signal from 30 days ago, etc.
            rl_results = {}
            action_map = {0: 'HOLD', 1: 'BUY', 2: 'SELL'}

            # Choose per-coin model if available, otherwise fall back to default global model
            # Prefer `AltcoinRL_Modern/checkpoints` (where new trainings write), then user-specified top-level dir
            base_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            alt_mod_checkpoints = os.path.join(base_root, "AltcoinRL_Modern", "checkpoints")
            top_checkpoints = os.path.join(base_root, args.checkpoints_dir)
            if os.path.exists(alt_mod_checkpoints):
                checkpoints_dir = alt_mod_checkpoints
            elif os.path.exists(top_checkpoints):
                checkpoints_dir = top_checkpoints
            else:
                checkpoints_dir = alt_mod_checkpoints
            per_coin_model = os.path.join(checkpoints_dir, f"{symbol}_rl_model.zip")
            if os.path.exists(per_coin_model):
                model_to_use = per_coin_model
                print(f"Using per-coin RL model for {symbol}: {per_coin_model}")
            elif os.path.exists(rl_model_path):
                model_to_use = rl_model_path
            else:
                model_to_use = None
                print(f"No RL model found for {symbol}; RL predictions will be skipped.")

            # Current RL
            rl_act_curr = None
            if model_to_use is not None:
                rl_act_curr = predict_single_coin(df, model_to_use)
            rl_results['current'] = action_map.get(rl_act_curr, 'N/A')
            
            for h in horizons:
                # RL score from H months ago
                lookback = int(h * 30)
                if len(df) > lookback + 100: # Ensure enough data for lookback + env window
                    df_past = df.iloc[:-lookback]
                    act_past = None
                    if model_to_use is not None:
                        act_past = predict_single_coin(df_past, model_to_use)
                    rl_results[f'{h}m_ago'] = action_map.get(act_past, 'N/A')
                else:
                    rl_results[f'{h}m_ago'] = 'N/A'

            # 3. Fundamental Analysis & Conviction Scoring
            conviction_data = {'conviction_score': 'N/A', 'rotation_stage': 'N/A', 'non_consensus': False}
            try:
                fetcher = DataFetcher()
                # Map symbol to CoinGecko coin ID
                coin_id_map = {
                    'BTC': 'bitcoin', 'ETH': 'ethereum', 'ARB': 'arbitrum',
                    'POL': 'matic-network', 'MATIC': 'matic-network', 'AVAX': 'avalanche-2', 'SOL': 'solana',
                    'SUI': 'sui', 'NEAR': 'near', 'DOGE': 'dogecoin', 'XRP': 'ripple'
                }
                coin_id = coin_id_map.get(symbol, symbol.lower())
                coin_details = fetcher.fetch_coin_details(coin_id)
                conviction_source = 'coingecko'
                if not coin_details or not coin_details.get('symbol'):
                    # CoinGecko rate-limited: score from price history only so the row isn't dropped
                    coin_details = {'symbol': symbol}
                    conviction_source = 'price_only'
                if coin_details and coin_details.get('symbol'):
                    coin_details['dev_data'] = coin_details
                    cdf = df.copy()
                    if 'vol' not in cdf.columns:
                        cdf['vol'] = cdf['volume'] if 'volume' in cdf.columns else 0.0
                    if 'mcap' not in cdf.columns:
                        cdf['mcap'] = (coin_details.get('mcap') or 0) or cdf['close'] * 1e6  # placeholder scale
                    if 'est_supply' not in cdf.columns:
                        cdf['est_supply'] = cdf['mcap'] / cdf['close']
                    conviction_result = compute_unified_conviction_score(coin_details, cdf)
                    conviction_data = {
                        'conviction_score': conviction_result['conviction_score'],
                        'conviction_level': conviction_result['conviction_level'],
                        'rotation_stage': price_stage(df),
                        'non_consensus': conviction_result['non_consensus'],
                        'conviction_source': conviction_source,
                        'expected_return': conviction_result['expected_return'],
                        'risk_level': conviction_result['risk_level'],
                        'exit_signals': ' | '.join(conviction_result['exit_signals']) if conviction_result['exit_signals'] else 'None'
                    }
            except Exception as e:
                pass  # Silently skip conviction scoring on error

            # 4. Risk Management & Exit Signals
            exit_signals_data = calculate_comprehensive_exit_signals(df, symbol, conviction_data)

            # Flatten structure for CSV output
            row = {
                'symbol': symbol, 
                'processed_at': str(datetime.now()),
                'RL_Action': rl_results['current'],
                'RL_Score': 1 if rl_act_curr == 1 else (-1 if rl_act_curr == 2 else 0),
                'conviction_score': conviction_data.get('conviction_score', 'N/A'),
                'conviction_source': conviction_data.get('conviction_source', 'none'),
                'conviction_level': conviction_data.get('conviction_level', 'N/A'),
                'rotation_stage': conviction_data.get('rotation_stage', 'N/A'),
                'non_consensus': conviction_data.get('non_consensus', False),
                'expected_return': conviction_data.get('expected_return', 'N/A'),
                'risk_level': conviction_data.get('risk_level', 'N/A'),
                'exit_signals': conviction_data.get('exit_signals', 'None'),
                'rsi_current': exit_signals_data.get('rsi_current', 'N/A'),
                'technical_recommendation': exit_signals_data.get('technical_recommendation', 'N/A'),
                'overbought_probability': exit_signals_data.get('overbought_probability', 'N/A'),
                'staggered_exit_30': exit_signals_data.get('staggered_exit_30', 'N/A'),
                'staggered_exit_50': exit_signals_data.get('staggered_exit_50', 'N/A'),
                'staggered_exit_80': exit_signals_data.get('staggered_exit_80', 'N/A'),
                'trail_stop': exit_signals_data.get('trail_stop', 'N/A'),
                'suggested_tp': exit_signals_data.get('suggested_tp', 'N/A'),
                'suggested_sl': exit_signals_data.get('suggested_sl', 'N/A'),
                'thesis_invalid': exit_signals_data.get('thesis_invalid', 'None')
            }
            
            # Extract 12m return specifically for sorting
            if '12m' in res and 'predicted_return' in res['12m']:
                 row['pred_12m'] = res['12m']['predicted_return']
            else:
                 row['pred_12m'] = -999.0
            
            for h, data in res.items():
                h_num = h.replace('m', '')
                if 'error' in data:
                    row[f'pred_{h}'] = 'ERR'
                    row[f'act_{h}'] = 'ERR'
                else:
                    row[f'pred_{h}'] = data['predicted_return']
                    row[f'act_{h}'] = data['action']
                # Attach the historical RL signal
                row[f'rl_{h}_ago'] = rl_results.get(f'{h_num}m_ago', 'N/A')

            # Raw GMMA output was producing +1700% / -60% 12m calls; clamp to a plausible band and flag it
            row['pred_unreliable'] = False
            for k in [k for k in row if k.startswith('pred_') and isinstance(row[k], (int, float)) and not isinstance(row[k], bool)]:
                if abs(row[k]) > PRED_CAP:
                    row['pred_unreliable'] = True
                    row[k] = max(-PRED_CAP, min(PRED_CAP, row[k]))
            rl_dir = row['RL_Score']
            gm_dir = 1 if row['pred_12m'] > 0 else -1
            # 1m accuracy in the training summary comes from ~12 test points (SE ~14%), so require a high bar
            acc = MODEL_ACC.get(symbol)
            row['model_1m_acc'] = acc if acc is not None else 'N/A'
            row['model_validated'] = acc is not None and acc >= MIN_MODEL_ACC and GMMA_EDGE >= MIN_EDGE
            row['signal_agree'] = bool(rl_dir != 0 and rl_dir == gm_dir) and not row['pred_unreliable'] and row['model_validated']
            
            results.append(row)
            
            print(f"  RL: {rl_results['current']} | GMMA 12m: {row.get('pred_12m', 0.0):.2%} | Conviction: {conviction_data.get('conviction_score', 'N/A')} ({conviction_data.get('rotation_stage', 'N/A')})")
            
        except Exception as e:
            print(f"Failed {symbol}: {e}")
            # traceback.print_exc() # Keep console clean for 1000 coins
    
    # Convert to DataFrame
    final_df = pd.DataFrame(results)

    if not final_df.empty:
        # Drop rows with ERR or missing data in any horizon
        err_cols = [c for c in final_df.columns if c.startswith('pred_') or c.startswith('act_')]
        for c in err_cols:
            final_df = final_df[~final_df[c].isin(['ERR', None, 'N/A'])]

        # Liquidity filter: volume/mcap check (if available)
        if 'volume' in final_df.columns and 'mcap' in final_df.columns:
            final_df = final_df[(final_df['volume'] / final_df['mcap']) > 0.01]  # Example threshold

        # Trend confirmation: require 50d > 200d MA (if available)
        if 'sma_50' in final_df.columns and 'sma_200' in final_df.columns:
            final_df = final_df[final_df['sma_50'] > final_df['sma_200']]

        # Sort by conviction score descending (primary), then pred_12m
        if 'conviction_score' in final_df.columns:
            valid = final_df[final_df['conviction_score'] != 'N/A'].copy()
            valid['conviction_score_num'] = pd.to_numeric(valid['conviction_score'], errors='coerce')
            valid = valid.dropna(subset=['conviction_score_num'])
            valid = valid.sort_values(['conviction_score_num', 'pred_12m'], ascending=[False, False])

            # Filter for high conviction + non-consensus
            high_conviction = valid[
                (valid['conviction_score_num'] > 65) & 
                (valid['non_consensus'] == True)
            ]
            
            # Show consensus picks as secondary tier
            consensus = valid[
                (valid['conviction_score_num'] > 60) & 
                (valid['rotation_stage'].isin(['mid', 'late']))
            ]

            # Display high-conviction, non-consensus picks
            cols_to_show = [
                'symbol', 'conviction_score', 'conviction_level', 'rotation_stage', 
                'non_consensus', 'expected_return', 'risk_level', 'exit_signals',
                'RL_Action', 'pred_12m'
            ]
            cols_to_show = [c for c in cols_to_show if c in valid.columns]
            
            print("\n=== HIGH CONVICTION, NON-CONSENSUS PICKS (Early Rotation) ===")
            if len(high_conviction) > 0:
                print(high_conviction[cols_to_show].head(20).to_string(index=False))
            else:
                print("No high-conviction, non-consensus picks found.")
            
            print("\n=== CONSENSUS ROTATION PICKS (Mid/Late Stage) ===")
            if len(consensus) > 0:
                print(consensus[cols_to_show].head(20).to_string(index=False))
            else:
                print("No consensus picks found.")

            # Save to CSV in Results directory
            results_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "Results")
            os.makedirs(results_dir, exist_ok=True)
            filename = os.path.join(results_dir, f"screen_results_{args.mode}_{int(time.time())}.csv")
            final_df.to_csv(filename, index=False)
            print(f"\nSaved full results for {len(final_df)} coins to {filename}")

            # Summary stats
            print(f"\n=== SCREENING SUMMARY ===")
            print(f"Total coins analyzed: {len(final_df)}")
            print(f"Coins with conviction scores: {len(valid)}")
            if len(valid) > 0:
                print(f"Avg conviction score: {valid['conviction_score_num'].mean():.1f}")
                print(f"High conviction (>65): {len(high_conviction)}")
                print(f"Consensus picks (>60): {len(consensus)}")
        else:
            print("No conviction scores computed.")
    else:
        print("No results generated.")

if __name__ == '__main__':
    main()
