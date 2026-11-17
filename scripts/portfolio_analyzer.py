#!/usr/bin/env python3
"""
Portfolio Analyzer: Compare holdings against pipeline_results_v4.csv
Outputs hold/trim/add recommendations with conviction scores.
"""
import sys
import pandas as pd
from pathlib import Path

def load_pipeline(pipeline_csv='Results/pipeline_results_v4.csv'):
    """Load pipeline results and normalize columns."""
    try:
        df = pd.read_csv(pipeline_csv)
        df['symbol'] = df['symbol'].str.upper().str.strip()
        return df
    except Exception as e:
        print(f"Error loading pipeline: {e}")
        return None

def load_portfolio(portfolio_csv):
    """Load portfolio CSV (expects Coin, Token, Value in USD columns)."""
    try:
        df = pd.read_csv(portfolio_csv)
        # Normalize column names
        df.columns = [c.lower().strip() for c in df.columns]
        # Handle variants
        if 'coin' in df.columns:
            df['symbol'] = df['coin'].str.upper().str.strip()
        else:
            df['symbol'] = df.iloc[:, 0].str.upper().str.strip()
        
        # Find value column (various names possible)
        value_col = None
        for col in ['value in usd', 'value', 'usd', 'amount']:
            if col in df.columns:
                value_col = col
                break
        if value_col:
            df['value_usd'] = pd.to_numeric(df[value_col], errors='coerce')
        else:
            df['value_usd'] = pd.to_numeric(df.iloc[:, -1], errors='coerce')
        
        return df[['symbol', 'value_usd']].dropna()
    except Exception as e:
        print(f"Error loading portfolio: {e}")
        return None

def analyze_portfolio(portfolio_csv, pipeline_csv='Results/pipeline_results_v4.csv', output_csv=None):
    """Generate portfolio analysis report."""
    portfolio = load_portfolio(portfolio_csv)
    pipeline = load_pipeline(pipeline_csv)
    
    if portfolio is None or pipeline is None:
        return
    
    # Merge portfolio with pipeline
    analysis = portfolio.merge(
        pipeline[['symbol', 'conviction_score', 'conviction_level', 'rotation_stage', 
                  'non_consensus', 'fundamentals', 'fdv_mcap_ratio', 'mcap', 'peer_rank', 
                  'archetype', 'technical_confirmed']],
        on='symbol',
        how='left'
    )
    
    # Generate recommendations
    def get_recommendation(row):
        if pd.isna(row['conviction_score']):
            return 'UNKNOWN', 'Missing from pipeline; verify coin ID and availability'
        
        conviction = row['conviction_score']
        non_consensus = row['non_consensus']
        rotation = row['rotation_stage']
        fundamentals = row['fundamentals']
        
        if conviction > 60 and non_consensus:
            return 'STRONG BUY', f'High conviction ({conviction:.1f}), non-consensus, early rotation'
        elif conviction > 55:
            return 'BUY', f'Good conviction ({conviction:.1f}), moderate fundamentals'
        elif conviction > 50:
            return 'HOLD', f'Moderate conviction ({conviction:.1f}), monitor fundamentals'
        elif conviction >= 45:
            return 'TRIM', f'Low conviction ({conviction:.1f}), consider reducing position'
        else:
            return 'SELL', f'Very low conviction ({conviction:.1f}), weak fundamentals ({fundamentals:.1f})'
    
    analysis[['action', 'reason']] = analysis.apply(
        lambda row: pd.Series(get_recommendation(row)),
        axis=1
    )
    
    # Sort by conviction descending, missing first
    analysis['sort_key'] = analysis['conviction_score'].isna().astype(int) * 1000 - analysis['conviction_score'].fillna(0)
    analysis = analysis.sort_values('sort_key').drop('sort_key', axis=1)
    
    # Console output
    print("\n" + "="*120)
    print("PORTFOLIO ANALYSIS vs PIPELINE RESULTS")
    print("="*120)
    
    total_value = analysis['value_usd'].sum()
    print(f"\nTotal Portfolio Value: ${total_value:,.2f}\n")
    
    # Summary by action
    for action in ['STRONG BUY', 'BUY', 'HOLD', 'TRIM', 'SELL', 'UNKNOWN']:
        subset = analysis[analysis['action'] == action]
        if len(subset) > 0:
            print(f"\n--- {action} ({len(subset)} coin{'s' if len(subset) != 1 else ''}) ---")
            for idx, row in subset.iterrows():
                conviction_str = f"{row['conviction_score']:.1f}" if pd.notna(row['conviction_score']) else "N/A"
                value_pct = (row['value_usd'] / total_value * 100) if total_value > 0 else 0
                print(f"  {row['symbol']:8s} ${row['value_usd']:>10,.2f}  ({value_pct:>5.1f}%)  "
                      f"Conviction: {conviction_str:>5s}  {row['reason']}")
    
    # Aggregated stats
    strong_buy = analysis[analysis['action'] == 'STRONG BUY']['value_usd'].sum()
    buy = analysis[analysis['action'] == 'BUY']['value_usd'].sum()
    hold = analysis[analysis['action'] == 'HOLD']['value_usd'].sum()
    trim_sell = analysis[analysis['action'].isin(['TRIM', 'SELL'])]['value_usd'].sum()
    
    print(f"\n--- PORTFOLIO ALLOCATION BY ACTION ---")
    print(f"  STRONG BUY / BUY:  ${strong_buy + buy:>12,.2f}  ({(strong_buy+buy)/total_value*100:>5.1f}%)")
    print(f"  HOLD:              ${hold:>12,.2f}  ({hold/total_value*100:>5.1f}%)")
    print(f"  TRIM / SELL:       ${trim_sell:>12,.2f}  ({trim_sell/total_value*100:>5.1f}%)")
    
    # CSV output
    if output_csv:
        cols_to_save = ['symbol', 'value_usd', 'action', 'conviction_score', 'conviction_level',
                       'rotation_stage', 'non_consensus', 'fundamentals', 'peer_rank', 'archetype', 'reason']
        analysis[cols_to_save].to_csv(output_csv, index=False)
        print(f"\n✓ Saved detailed analysis to {output_csv}")
    
    print("\n" + "="*120 + "\n")
    
    return analysis

if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: portfolio_analyzer.py <portfolio_csv> [output_csv]")
        print("Example: python scripts/portfolio_analyzer.py Results/input/example_portfolio.csv Results/portfolio_analysis.csv")
        sys.exit(1)
    
    portfolio_csv = sys.argv[1]
    output_csv = sys.argv[2] if len(sys.argv) > 2 else None
    
    if not Path(portfolio_csv).exists():
        print(f"Error: Portfolio file not found: {portfolio_csv}")
        sys.exit(1)
    
    analyze_portfolio(portfolio_csv, output_csv=output_csv)
