# AltSeason Prediction Engine - Setup & Usage Guide

This guide describes how to set up the environment using Conda and run the prediction engine for Bitcoin, Ethereum, and altcoins.

## 1. Environment Setup (Conda)

It is highly recommended to use a fresh Conda environment to avoid dependency conflicts, especially for specific libraries like `ta-lib`.

### Prerequisites
-   Anaconda or Miniconda installed on your system.

### Create Environment

Run the following commands in your terminal:

```bash
# 1. Create a new environment named 'altseason' with Python 3.10
conda create -n altseason python=3.10 -y

# 2. Activate the environment
conda activate altseason

# 3. Install TA-Lib (Technical Analysis Library) via Conda-Forge
# This is the easiest way to get the C dependencies installed.
conda install -c conda-forge ta-lib -y

# 4. Install other required Python packages
pip install pandas numpy==1.26.4 scikit-learn yfinance xgboost lightgbm requests matplotlib seaborn termcolor requests-cache

# 5. Install Modern RL dependencies
pip install stable-baselines3[extra] sb3-contrib gymnasium shimmy
```

## 8. Exit Signals & Risk Management (Phase 1)

The project now includes institutional-grade exit-signal calculations (RSI, Stochastic RSI, ATR, Bollinger Bands), staggered profit-taking tranches, dynamic trailing stops, and hierarchical exit logic.

Per-asset exit signals are added to the regular screening CSV output as these columns:
- `rsi_current`
- `technical_recommendation`
- `overbought_probability`
- `staggered_exit_30`, `staggered_exit_50`, `staggered_exit_80`
- `trail_stop`, `suggested_tp`, `suggested_sl`
- `thesis_invalid` (conviction-based invalidation flags)

Generate an unfiltered CSV (every coin from a list) with the helper script which writes `Results/exit_signals_raw.csv`:

```bash
conda run -n altseason python scripts/exit_signals_raw.py /tmp/coins_for_screening.csv
```

Logs for that run will be written to `Results/exit_signals_raw.log`.

If you started background runs and want to tidy up logs and processes, run:

```bash
bash scripts/cleanup_exit_signals.sh
```

Notes:
- Phase 1 implements core technical indicators and staggered exits. Portfolio-level correlation, event/anomaly detection and VaR are planned next.
- If an asset shows `N/A` in exit fields, the OHLCV history was too short or the data fetch failed; try re-running later or checking the symbol.

---

End of guide.

> [!NOTE]
> **Numpy version**: The modern RL module (Stable-Baselines3) requires `numpy < 2.0.0`. Version `1.26.4` is recommended.

## 2. Running Predictions

Navigate to the project directory:

```bash
cd /home2/MarketAnalysis
```

### Option A: Focus List (BTC, ETH, ARB, POL, AVAX)

To generate predictions for the specific coins of interest across multiple time horizons (1 to 18 months):

```bash
python -m altseason.screen --mode focus --horizons 1,3,6,9,12,18 --models-dir altseason/models
```

**Output:**
-   Detailed predictions printed to the console.
-   Action recommendations (Buy/Sell) based on the GMMA features and ensemble model.
-   CSV file: `screen_results_focus_<timestamp>.csv`

### Option B: Screen Top 1000 Cryptos

To screen the top 1000 cryptocurrencies by market cap and find potential winners:

```bash
python -m altseason.screen --mode screen --limit 1000 --horizons 3,6,12 --models-dir altseason/models
```

**Output:**
-   A CSV file named `screen_results_screen_<timestamp>.csv` containing the results (saved in Results/).
-   A printed list of the Top 20 gems with the highest predicted returns.

### Option C: Single Coin Prediction

To get predictions for a single cryptocurrency:

```bash
# Predict BTC for multiple horizons
python -m altseason.run_gmma --data BTC-USD --horizons 1,3,6,9,12,18 --models-dir altseason/models

# Predict ETH for 3, 6, and 12 months
python -m altseason.run_gmma --data ETH-USD --horizons 3,6,12 --models-dir altseason/models
```

**Note:** Always use `python -m` (module mode) to run scripts, not `python altseason/script.py`, to avoid import errors.

## 3. Train Models (Optional)

If you want to retrain models on your own historical data:

```bash
python -m altseason.train_gmma --data archive/OLD/bitstamp-btcusd-minute-data/data/btcusd_combined.csv
```

**Options:**
-   **Default**: Trains models for **1-18 months** (all monthly horizons).
-   **Custom**: Use `--horizons 3,6,12` to train specific horizons only.
-   **Output**: Models saved to `altseason/models/gmma_model_Nm.pkl`.

**Example - Train only 3, 6, and 12 month models:**
```bash
python -m altseason.train_gmma --data archive/OLD/bitstamp-btcusd-minute-data/data/btcusd_combined.csv --horizons 3,6,12
```

Once trained, `altseason/screen.py` and `altseason/run_gmma.py` will automatically detect and use these models for predictions.

## 4. Trend Template Screener (Minervini)

To find "explosive" setups using the Minervini Trend Template (Price > SMAs, Near Highs):

```bash
# Screen top 1000 coins with ML predictions
python -m altseason.trend_screener --limit 1000 --models-dir models

# Screen without ML predictions (faster)
python -m altseason.trend_screener --limit 1000 --no-predict
```

**Output:**
-   Console list of matches with color coding (Green = Strict, Yellow = Tier 2)
-   CSV file: `trend_screener_results_<timestamp>.csv`
-   **Modern RL Action**: Each match will show an RL recommendation (BUY, SELL, or HOLD) based on the trained agent.

**Note on RL Model**: The screener expects the trained agent at `AltcoinRL_Modern/altcoin_rl_agent.zip`. If not found, it will skip RL predictions.

**Tier Definitions:**
-   **Strict (Tier 1)**: Full Minervini criteria - Price > 150/200 SMA, perfect alignment, near 52-week highs
-   **Tier 2**: Strong uptrend (Price > 200 & 50 SMA) but relaxed on alignment or high proximity

**Features:**
-   Filters for strong uptrends (Price > 150/200 SMA)
-   RS strength and consolidation near highs
-   Optional ML predictions for 3m and 6m horizons
-   **Modern RL Signal**: Integrates state-of-the-art Recurrent PPO (LSTM) predictions.
-   Volume spike detection

## 5. Modern RL Prediction (Recurrent PPO)

The project includes a modern Reinforcement Learning module using **Stable Baselines3** and **Gymnasium**. It uses a **Recurrent PPO (LSTM)** agent, which is superior for time-series data as it maintains an internal "memory" of market states.

### A. Training the RL Agent
To train the agent on historical BTC data (recommended for high-quality signals):

```bash
cd AltcoinRL_Modern
python train.py --data "../bitstamp-btcusd-minute-data/data/btcusd_combined.csv" --timesteps 100000 --output altcoin_rl_agent
```
-   **Timesteps**: Default is 100,000. Increase for better results, decrease for testing.
-   **Output**: Saves a `.zip` model file.

### B. Running RL Predictions
To generate a trading report using a trained agent:

```bash
python predict.py --model altcoin_rl_agent.zip --data "../bitstamp-btcusd-minute-data/data/btcusd_combined.csv" --out rl_results.csv
```

### C. Architecture
-   **Env**: `AltcoinTradingEnv` (defined in `env.py`) uses GMMA features to simulate a long-only portfolio.
-   **Features**: Leverages the full suite of indicators from `altseason/features_gmma.py`.
-   **Inference**: Integrated directly into `trend_screener.py` via `inference.py`.

## 6. Customization

-   **Modify Focus List:** Edit `altseason/screen.py` and change the `FOCUS_COINS` list.
-   **Change Model Thresholds:** Edit `altseason/run_gmma.py` to adjust `threshold_buy` (currently 0.15) or `threshold_sell`.
-   **Adjust Trend Screener Criteria:** Edit `altseason/trend_screener.py` to modify the Minervini filters or add custom logic.
-   **RL Hyperparameters**: Adjust the LSTM size or learning rate in `AltcoinRL_Modern/train.py`.

## 7. Available Horizons

The system supports predictions for **1-18 months**. You can specify any combination:

```bash
# Short-term (1-3 months)
--horizons 1,2,3

# Medium-term (6-12 months)
--horizons 6,9,12

# Long-term (12-18 months)
--horizons 12,15,18

# All monthly horizons
--horizons 1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18
```

## Troubleshooting

-   **"TA-Lib not found"**: Ensure you ran `conda install -c conda-forge ta-lib`. If you used pip, you might be missing the underlying C library.
-   **"No data found"**: This usually happens if Yahoo Finance rate limits your IP or if the coin symbol is incorrect. The Trend Screener uses Binance.US API as a fallback.
-   **"ImportError: attempted relative import"**: Always use `python -m altseason.script_name` instead of `python altseason/script_name.py`.
-   **"Model not found"**: Make sure you've trained the models first using `train_gmma.py` or that the `models/` directory exists with the required `.pkl` files.

## Quick Reference

| Task | Command |
|------|---------|
| Screen focus coins | `python -m altseason.screen --mode focus --horizons 3,6,12 --models-dir models` |
| Screen top 1000 | `python -m altseason.screen --mode screen --limit 1000 --horizons 12 --models-dir models` |
| Single coin prediction | `python -m altseason.run_gmma --data BTC-USD --horizons 1,3,6,12,18 --models-dir models` |
| Train all GMMA models | `python -m altseason.train_gmma --data ...` |
| Train Modern RL agent | `cd AltcoinRL_Modern && python train.py --data ...` |
| Trend screener (w/ RL) | `python -m altseason.trend_screener --limit 1000` |
| Run RL Prediction Report | `python AltcoinRL_Modern/predict.py --model ... --data ...` |

