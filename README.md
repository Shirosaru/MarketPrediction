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

## Paper-only walk-forward evaluation

Evaluate the BTC-relative logistic model on a CSV containing `date`, `symbol`, and `close`
(one UTC daily bar per symbol and date):

```bash
python -m altseason.walk_forward prices.csv SOL --as-of 2026-01-01 --holdout-start 2025-07-01 --horizon 30
```

Choose the holdout date before testing ideas; do not tune against its results. Each
calendar fold fits on earlier matured labels only and freezes the model for that fold.
Development outcomes reaching the holdout are excluded. Later holdout folds may train
on earlier holdout outcomes once they have matured; keep the evaluation settings fixed.
Results report Brier score,
directional accuracy, and calibration bins for the model, training base rate, and a
hard 30-day relative-momentum prediction (0 or 1). Folds without enough data are
reported rather than silently omitted. Use `--min-train` and `--fold-days` to set the
minimum training size and retraining interval.

Test outcomes overlap when the horizon exceeds one day, so sample counts are not
independent. The `non_overlapping` section also scores a chronologically selected
subset whose outcome windows do not share dates; these samples can still be dependent,
and results may vary with the starting date. Historical results, especially a repeatedly inspected holdout, do not
establish calibration, profitability, or future performance. This evaluates forecasts,
not trades: fees and slippage are not modeled, and no existing signal or trading gate
is changed.

For separate long/flat strategy experiments, `altseason.backtest.backtest_signals_detailed`
accepts dated close prices and -1/0/1 sell/hold/buy signals. Set `execution_delay=1`
to execute a signal at the next available price bar and set `fee_rate` and `slippage`
to per-side fractions, for example 0.001 for 0.1%. It reports an equity curve, trades,
fees, maximum drawdown, and traded notional divided by initial cash. Open positions are
marked at the last close without a hypothetical exit fee. This is a simple close-price
simulation, not an order-book or liquidity model. Signals must themselves be generated
out of sample; the walk-forward evaluator does not currently generate trading signals.
The older `backtest_signals` return shape and zero-cost, same-close defaults are preserved;
same-close execution is optimistic for signals derived from that close.

```python
from altseason.backtest import backtest_signals_detailed

# prices and signals are pandas Series with matching dates.
result = backtest_signals_detailed(prices, signals, initial_cash=1000,
                                   fee_rate=0.001, slippage=0.001, execution_delay=1)
print(result["return"], result["max_drawdown"], result["trade_count"])
```

### Simple Bitcoin trend research

The `long_term` command compares a fixed 200-day simple moving average with buying and
holding Bitcoin. A close above its average sets a risk-on position for the **next** daily
close; at or below the average sets risk-off. The strategy starts in cash, trades only
when the position changes, and assumes no yield on cash. Both strategies use 0.1%
per-side fees and 0.1% per-side slippage by default. The buy-and-hold baseline enters
at the first evaluation close. The strategy also reports the latest completed close's
position for the next bar, not a next-year price prediction.

```bash
python -m altseason.long_term archive/OLD/bitstamp-btcusd-minute-data/data/btcusd_daily.csv \
  --start 2013-01-01 --end 2025-12-31 --holdout-start 2024-01-01
```

The CSV must have `date` or `timestamp` and `close` columns and consecutive daily closes;
at least 200 prior closes are required. The local sample above ends January 25, 2026,
and its last date is a partial day, so the example deliberately evaluates only completed
calendar years through 2025. For a newer data source, set `--end` to the latest completed
UTC close. Use `--date-column` or `--close-column` if the CSV names differ. `--holdout-start`
reports a separately initialized comparison without changing the fixed rule; `--window`,
`--fee-rate`, and `--slippage` are explicit overrides. The output includes full and
holdout returns, maximum drawdowns, trade counts, turnover, and complete calendar-year
returns. It does not model stock prices, taxes, funding, or live liquidity, and historical
results do not guarantee a gain next year.

### Original future-EMA idea, restored as a paper-only experiment

`future_ema` predicts whether the close will be **strictly above its own EMA** a specified
number of bars later; a tie is zero. The default is the next bar and a 5-period EMA, as
in the original minute-bar notebook. It does not forecast the exact future EMA value or
generate trades. The EMA uses the first full window's mean as its seed, matching TA-Lib's
convention. The model uses current EMA relationships and recent returns; it is compared
with today's close-above-EMA condition and the training-set majority. The default split
is chronological (70/30), with a `horizon_bars` gap; `--holdout-start` sets an explicit
test date. The model is frozen at that split. The sampled scores reduce overlap but do
not make observations independent, and the latest probability is not a guarantee.

```bash
python -m altseason.future_ema archive/OLD/bitstamp-btcusd-minute-data/data/btcusd_daily.csv \
  --horizon-bars 1 --ema-period 5 --holdout-start 2025-01-01
```

The example uses **daily** bars to demonstrate the restored target, not to validate the
original minute strategy. To reproduce that research, use a timestamped CSV with
completed, consecutive **minute** closes and select a later holdout date. The horizon
counts input rows, so gaps change its meaning. Use `--date-column` and `--close-column`
for other CSV column names; numeric Unix timestamps are inferred or can be set with
`--date-unit s|ms|us|ns`. The command prints accuracy and Brier score (lower is better)
for the model and baselines, plus the latest probability; it does not alter existing
GMMA or RL models.

Add `--backtest` to compare the model's future-EMA signal, today's close-above-EMA
condition, and buy-and-hold. The two filters start in cash, buy or sell at the next
available bar (`--horizon-bars` if changed), and assume no yield while in cash.
Buy-and-hold enters at the first test bar. Both use 0.1% per-side fees and 0.1%
per-side slippage by default; override them with `--fee-rate` and `--slippage`.
The report includes return, maximum drawdown from initial capital, trade count,
turnover, total fees, and time in the market. It marks an open position at the last
close without an exit fee. `--end` can exclude an unfinished last bar. The model
is trained before the holdout, and the last `horizon_bars` outcomes are not scored
but their closes can still mark open positions. This is a paper-only close-price
simulation; it cannot guarantee protection from losses.

```bash
python -m altseason.future_ema archive/OLD/bitstamp-btcusd-minute-data/data/btcusd_daily.csv \
  --horizon-bars 1 --ema-period 200 --holdout-start 2024-01-01 --end 2025-12-31 \
  --min-train 500 --backtest
```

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
