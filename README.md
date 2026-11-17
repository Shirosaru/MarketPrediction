# MarketAnalysis - Cryptocurrency Prediction & Trading System

A public example project: financial examples are fictional, and personal portfolio records and generated outputs are excluded. The scheduled research runner fetches real market data locally; it does not publish that data automatically. See [Model Mathematics](docs/MODEL_MATH.md) for formulas and dummy examples.

A comprehensive cryptocurrency analysis system combining GMMA (Guppy Multiple Moving Average) strategies, Reinforcement Learning, and fundamental analysis for altcoin prediction and trading signals.

## Project Structure

```
MarketAnalysis/
├── AltcoinRL_Modern/       # Reinforcement Learning trading agents
│   ├── env.py              # Trading environment
│   ├── train.py            # RL model training
│   ├── predict.py          # RL predictions
│   └── checkpoints/        # Trained RL models
│
├── altseason/              # Main prediction engine
│   ├── models/             # Trained GMMA models (18+ horizons)
│   ├── pipelines/          # Data processing pipelines
│   ├── features_gmma.py    # GMMA feature engineering
│   ├── train_gmma.py       # Train GMMA models
│   ├── screen.py           # Screen cryptocurrencies
│   ├── run_gmma.py         # Single coin predictions
│   └── trend_screener.py   # Trend-based screening
│
├── foundation/             # Core utilities
│   ├── universe.py         # Cryptocurrency universe management
│   ├── fetchers.py         # Data fetching (CoinGecko, DeFiLlama, etc.)
│   ├── storage.py          # DuckDB storage layer
│   ├── signals.py          # Technical & fundamental signals
│   ├── clustering.py       # Token clustering & peer analysis
│   └── normalization.py    # Feature normalization
│
├── MarketData/             # Data storage
│   ├── market_analysis*.duckdb  # Database files
│   └── market_data*/       # Raw market data
│
├── Results/                # All output files
│   ├── pipeline_results_*.csv
│   ├── screen_results_*.csv
│   └── *.log files
│
└── archive/                # Archived/old code
    └── OLD/
```

## Quick Start

### 1. Setup Environment

```bash
conda create -n altseason python=3.10 -y
conda activate altseason
conda install -c conda-forge ta-lib -y
pip install -r requirements.txt
```

### 2. Run Predictions


**Screen Top Coins (Focus List):**
```bash
python -m altseason.screen --mode focus --horizons 1,3,6,9,12,18 --models-dir altseason/models
```

This command generates a CSV file named `screen_results_focus_<timestamp>.csv` in the `Results/` folder. The file contains screening results for the default focus list of coins (BTC, ETH, ARB, POL, AVAX) with GMMA and RL predictions for each specified horizon. The timestamp in the filename ensures uniqueness for each run.

**Output Location:**
- The generated `screen_results_focus_<timestamp>.csv` file is saved to `Results/` automatically.

**File Naming:**
- `screen_results_focus_<timestamp>.csv` (e.g., `Results/screen_results_focus_1769061928.csv`)

**Notes:**
- You do **not** need to run the trend screener to generate these files. The screening step is fully handled by `altseason/screen.py` with `--mode focus` or `--symbols-csv <path>`.
- You can feed the ranked list from `Results/pipeline_results_v4.csv` directly into screening:
    ```bash
    python -m altseason.screen --symbols-csv Results/pipeline_results_v4.csv --horizons 1,3,6,9,12,18 --models-dir altseason/models
    ```

**Screen Top 1000 Cryptos:**
```bash
python -m altseason.screen --mode screen --limit 1000 --horizons 3,6,12 --models-dir altseason/models
```

**Single Coin Prediction:**
```bash
python -m altseason.run_gmma --data BTC-USD --horizons 1,3,6,12 --models-dir altseason/models
```

### 3. Run Pipelines

```bash
# Run advanced pipeline with clustering
python -m altseason.pipelines.pipeline_v4
```

## Features

- **GMMA Technical Analysis**: Guppy Multiple Moving Average strategy with 18 prediction horizons
- **Reinforcement Learning**: Deep RL agents trained on historical price action
- **Fundamental Analysis**: GitHub activity, TVL, supply dynamics, on-chain metrics
- **Clustering & Peer Ranking**: Identify token archetypes and peer-relative performance
- **Multi-Horizon Predictions**: 0.5 to 18 months forward-looking predictions

## Output

All results are saved to the `Results/` folder:
- CSV files with predictions and recommendations
- Log files with execution details
- Timestamped screening results

## Documentation

- [INSTRUCTIONS.md](INSTRUCTIONS.md) - Detailed usage guide
- [SERVER_SETUP.md](SERVER_SETUP.md) - Server configuration
- [altseason/pipelines/README.md](altseason/pipelines/README.md) - Pipeline documentation

## Key Modules

### altseason
Main prediction engine with GMMA models, screening tools, and ensemble methods.

### AltcoinRL_Modern
Reinforcement Learning agents for automated trading using RecurrentPPO (sb3-contrib).

### foundation
Core infrastructure for data fetching, storage, signal computation, and universe management.


## Actionable Screening & Profit-Taking Workflow

To maximize your odds of catching selective altseasons and avoid classic basket trades, use this workflow:

### 1. Screening & Filtering

- Run the advanced pipeline to rank coins:
    ```bash
    python -m altseason.pipelines.pipeline_v4
    ```
- Feed the ranked list into screening:
    ```bash
    python -m altseason.screen --symbols-csv Results/pipeline_results_v4.csv --horizons 1,3,6,9,12,18 --models-dir altseason/models
    ```
- In the screening output, prioritize:
    - Coins with high `pred_12m` and consistent BUY signals across `act_1m`, `act_3m`, `act_6m`
    - RL_Action = BUY/HOLD
    - Liquidity: Only trade coins with `liq_viable` True (from pipeline_v4.csv)
    - Trend confirmation: Favor coins where 50d > 200d MA (can be computed from price data)
    - Drop coins with `ERR` or missing data in any horizon

### 2. Take-Profit & Risk Management

- Staggered exits: Take partial profits at +50–80%, trail remainder with a stop (e.g., previous swing low or 2× ATR(14))
- Time-based stop: If a position hasn’t moved up in 4–6 weeks (for 1–3m horizon) or 3–4 months (for 6–12m horizon), consider exiting
- Thesis invalidation: If `act_1m` or RL_Action flips to SELL on a refresh, tighten stops or exit

### 3. Trend Screener (Optional)

- Add trend signals for actionable recommendations:
    ```bash
    PYTHONPATH=. python altseason/trend_screener.py --input Results/screen_results_focus_XXXX.csv --output Results/trend_screener_results_XXXX.csv
    ```
- Combine RL, GMMA, and trend signals for final decision

---

**Data Sources:**

- **CoinGecko API**: Market data, prices, market cap
- **DeFiLlama**: TVL (Total Value Locked) for DeFi protocols
- **GitHub API**: Developer activity metrics
- **Yahoo Finance**: Alternative price data source

## License

See individual components for licensing information.

## Altcoin Selection & Results Interpretation

After running `pipeline_v4.py`, the system analyzes up to 1000 coins and selects the top 64 based on the highest `final_alpha_score` (advanced ranking combining momentum, fundamentals, clustering, and peer ranking).

### What Each Column Means
- **symbol**: Ticker symbol of the altcoin
- **id**: Unique identifier
- **mcap**: Market capitalization
- **momentum**: Recent price action strength
- **fundamentals**: Project quality score
- **total_score**: Combined momentum + fundamentals
- **liq_viable**: True if liquidity is sufficient for trading
- **growth_regime**: True if in a strong growth phase
- **regime_state**: Market regime (bullish/bearish/etc.)
- **technical_rsi**: RSI value (overbought/oversold)
- **inflation**: Token inflation rate
- **fdv_mcap**: Fully diluted valuation vs. market cap
- **log_mcap**: Log-transformed market cap
- **turnover**: Trading volume relative to market cap
- **cluster**: Peer group assignment
- **archetype**: Coin archetype (growth/value/meme/etc.)
- **peer_rank**: Rank within cluster (lower is better)
- **final_alpha_score**: Final ranking score (higher is better)

### How to Use Results
- Focus on coins with high `final_alpha_score` and `growth_regime` True
- Avoid coins with `liq_viable` False (liquidity risk)
- Top 3 `peer_rank` in each cluster are strong candidates
- Review `archetype` and `regime_state` for context

### Output Location
- Results are saved to `Results/pipeline_results_v4.csv`

---

## Trend Screener Workflow

You can use the focus screening CSV as input for the trend screener to add trend analysis columns:

**Step 1: Run Focus Screening**
- Generates a file like `Results/screen_results_focus_*.csv` with RL and GMMA predictions.

**Step 2: Run Trend Screener**
- Use the focus CSV as input:

```bash
PYTHONPATH=. python altseason/trend_screener.py --input Results/screen_results_focus_XXXX.csv --output Results/trend_screener_results_XXXX.csv
```
- This produces a trend screener results CSV for the same coins, adding trend signals and recommendations.

**Output:**
- Trend screener results are saved to `Results/trend_screener_results_XXXX.csv`

**Use Case:**
- Combine RL, GMMA, and trend signals for a comprehensive screening and actionable recommendations.
