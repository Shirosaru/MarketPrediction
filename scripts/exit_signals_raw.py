#!/usr/bin/env python3
"""Generate unfiltered exit signals CSV for a list of coins.

Usage:
  python scripts/exit_signals_raw.py /tmp/coins_for_screening.csv

Writes: Results/exit_signals_raw.csv and Results/exit_signals_raw.log (if run with nohup)
"""
import sys
import csv
import os
from typing import List

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from altseason.data import fetch_yahoo_data
from altseason.screen import calculate_comprehensive_exit_signals
import pandas as pd


def load_coin_list(path: str) -> List[str]:
    coins = []
    with open(path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.lower().startswith('symbol'):
                continue
            coins.append(line.split(',')[0].strip())
    return coins


def main():
    if len(sys.argv) < 2:
        print('Usage: python scripts/exit_signals_raw.py /path/to/coins.csv')
        sys.exit(1)

    coins_csv = sys.argv[1]
    coins = load_coin_list(coins_csv)
    out_path = os.path.join('Results', 'exit_signals_raw.csv')

    header = ['symbol', 'rsi_current', 'technical_recommendation', 'overbought_probability',
              'staggered_exit_30', 'staggered_exit_50', 'staggered_exit_80',
              'trail_stop', 'suggested_tp', 'suggested_sl', 'thesis_invalid']

    os.makedirs('Results', exist_ok=True)

    with open(out_path, 'w', newline='') as outf:
        writer = csv.writer(outf)
        writer.writerow(header)
        for s in coins:
            y_sym = s if s.upper().endswith('-USD') else f"{s}-USD"
            try:
                df = fetch_yahoo_data(y_sym)
            except Exception:
                df = pd.DataFrame()
            try:
                row = calculate_comprehensive_exit_signals(df, y_sym, {'exit_signals': 'None'})
                writer.writerow([
                    s,
                    row.get('rsi_current', 'N/A'),
                    row.get('technical_recommendation', 'N/A'),
                    row.get('overbought_probability', 'N/A'),
                    row.get('staggered_exit_30', 'N/A'),
                    row.get('staggered_exit_50', 'N/A'),
                    row.get('staggered_exit_80', 'N/A'),
                    row.get('trail_stop', 'N/A'),
                    row.get('suggested_tp', 'N/A'),
                    row.get('suggested_sl', 'N/A'),
                    row.get('thesis_invalid', 'N/A')
                ])
            except Exception as e:
                writer.writerow([s] + ['ERR'] * (len(header) - 1))
    print('WROTE', out_path)


if __name__ == '__main__':
    main()
