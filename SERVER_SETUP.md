# Server Setup & Usage Guide

This guide describes how to set up a high-performance environment (Linux/Windows Server) using Conda and GPU acceleration for RL training and large-scale screening.

## 1. Environment Setup (Conda)

It is highly recommended to use a dedicated Conda environment to manage complex dependencies like `ta-lib` and `stable-baselines3`.

### Step 1: Install Miniconda
If not already installed, download and install [Miniconda](https://docs.anaconda.com/miniconda/).

### Step 2: Create Environment
Open your terminal (or Anaconda Prompt) and run:

```bash
# Create a new environment with Python 3.10
conda create -n altseason python=3.10 -y

# Activate the environment
conda activate altseason

# Install TA-Lib (Technical Analysis Library) via Conda-Forge
conda install -c conda-forge ta-lib -y

# Install Core ML and Data libraries
pip install pandas numpy==1.26.4 scikit-learn yfinance xgboost lightgbm requests matplotlib seaborn termcolor requests-cache joblib
```

### Step 3: Install RL & GPU Support
For GPU acceleration, ensure you have appropriate NVIDIA drivers installed.

```bash
# Install PyTorch with CUDA support (e.g., CUDA 11.8)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Install Reinforcement Learning dependencies
pip install stable-baselines3[extra] sb3-contrib gymnasium shimmy
```

## 2. Training with GPU

To train the RL agent using your GPU for faster iterations:

```bash
cd AltcoinRL_Modern
python train.py --data "../bitstamp-btcusd-minute-data/data/btcusd_daily.csv" --timesteps 100000 --output altcoin_rl_agent --device cuda
```
- `--device cuda`: Explicitly forces the use of the GPU.
- `--timesteps`: Increase to 200,000+ for production models.

## 3. 1000-Coin screening

Run the automated screening for the top 1000 cryptocurrencies. The script will perform GMMA ML predictions and RL inference (Current & Historical) for every coin.

```bash
# Run 1000 coin screen with multiple horizons
python -m altseason.screen --mode screen --limit 1000 --horizons 1,3,6,12 --models-dir models
```

### Output:
1.  **Console**: Displays the **Top 20 Gems** based on predicted 12-month returns.
2.  **CSV File**: A detailed report `screen_results_screen_<timestamp>.csv` is saved in the root directory containing all columns (GMMA predictions, RL actions, and historical signals).

## 4. Maintenance

- **Update Data**: Run the data update script periodically.
- **Retrain**: Retrain the GMMA models (`train_gmma.py`) and RL agent regularly to adapt to new market regimes.
