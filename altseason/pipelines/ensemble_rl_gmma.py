import sys
import os
import pandas as pd
import numpy as np
import json
import torch
from typing import Dict, List

# Add parent dirs to sys.path to import local modules
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, '..', '..'))
sys.path.insert(0, PROJECT_ROOT)

# RL Imports
from AltcoinRL_Modern.env import AltcoinTradingEnv
from sb3_contrib import RecurrentPPO

# GMMA Imports
from altseason.features_gmma import compute_gmma_features
from altseason.run import Ensemble as GMMAEnsemble

class MetaEnsemble:
    def __init__(self, rl_model_path: str, gmma_model_dir: str):
        print(f"Loading RL Model: {rl_model_path}")
        self.rl_model = RecurrentPPO.load(rl_model_path)
        
        self.gmma_model_dir = gmma_model_dir
        self.gmma_models = {}
        self._load_gmma_models()

    def _load_gmma_models(self):
        import joblib
        # Load a subset of horizons for ensemble, e.g., 1m, 3m, 6m
        for h in [1, 3, 6]:
            path = os.path.join(self.gmma_model_dir, f"gmma_model_{h}m.pkl")
            if os.path.exists(path):
                print(f"Loading GMMA {h}m Model...")
                self.gmma_models[f"{h}m"] = joblib.load(path)

    def predict_coin(self, df: pd.DataFrame) -> Dict:
        """
        Combines predictions from RL and GMMA.
        """
        if df.empty or len(df) < 50:
            return {"error": "Insufficient data"}

        df = df.copy()
        # Add dummy OHLC for GMMA if missing (CG data often only has Close/Vol/Mcap)
        for col in ['open', 'high', 'low']:
            if col not in df.columns:
                df[col] = df['close']

        # 1. Compute Features (GMMA used by both)
        try:
            df_feats = compute_gmma_features(df).dropna()
        except Exception as e:
            return {"error": f"Feature computation error: {e}"}
            
        if df_feats.empty:
            return {"error": "Feature computation failed (empty)"}

        # 2. RL Prediction
        # Need window for RL
        window_size = 30
        if len(df_feats) < window_size:
            return {"error": f"Data too short for RL (needs {window_size})"}
            
        recent_obs = df_feats.tail(window_size)
        
        # Explicitly select the EXACT features in the EXACT order the RL model was trained with
        # Based on results.csv headers: ['', timestamp, open, high, low, close, volume, date, EMA2, aboveEMA2, ...]
        # Note: the training data had an unnamed index column as the first column.
        # We must include it to reach 62 features.
        core_cols = ['unnamed_index', 'open', 'high', 'low', 'close', 'volume']
        ema_periods = [2, 3, 4, 5, 10, 15, 20, 30, 40, 50, 60, 70, 80, 90, 100, 150, 200]
        ema_cols = []
        for p in ema_periods:
            ema_cols.extend([f'EMA{p}', f'aboveEMA{p}'])
        
        indicator_cols = [
            'upperBB', 'middleBB', 'lowerBB', 'aboveUpperBB', 'belowLowerBB', 
            'SAR', 'aboveSAR', 'RSI', 'oversoldRSI', 'overboughtRSI'
        ]
        
        pattern_cols = [
            'CDL2CROWS', 'CDL3BLACKCROWS', 'CDL3WHITESOLDIERS', 'CDLDOJI', 
            'CDLENGULFING', 'CDLHAMMER', 'CDLHANGINGMAN', 'CDLHARAMI', 
            'CDLMAUBOZU', 'CDLMORNINGSTAR', 'CDLEVENINGSTAR', 'CDLSHOOTINGSTAR', 
            'CDLSPINNINGTOP'
        ]
        
        rl_feature_cols = core_cols + ema_cols + indicator_cols + pattern_cols
        
        # Verify columns exist
        recent_obs = recent_obs.copy()
        recent_obs['unnamed_index'] = np.arange(len(recent_obs)) # Dummy index
        
        missing = [c for c in rl_feature_cols if c not in recent_obs.columns]
        if missing:
            return {"error": f"Missing RL features: {missing}"}
            
        obs = recent_obs[rl_feature_cols].values.astype(np.float32)
        
        # Debug shape
        print(f"  - RL Obs Shape: {obs.shape}") 
        
        action_rl, _ = self.rl_model.predict(obs, deterministic=True)
        # Action RL: 0: Hold, 1: Buy, 2: Sell
        rl_signal = "HOLD"
        if action_rl == 1: rl_signal = "BUY"
        elif action_rl == 2: rl_signal = "SELL"

        # 3. GMMA Predictions
        gmma_results = {}
        X_last = df_feats[rl_feature_cols].iloc[[-1]]
        
        meta_score = 0
        for h, model in self.gmma_models.items():
            pred = model.predict(X_last)[0]
            gmma_results[h] = float(pred)
            meta_score += pred
            
        avg_gmma_return = meta_score / len(self.gmma_models) if self.gmma_models else 0

        # 4. Ensemble Logic (Decision Layer)
        recommendation = "NEUTRAL"
        if rl_signal == "BUY" and avg_gmma_return > 0.1:
            recommendation = "★ STRONG CONVICTION BUY (RL + GMMA)"
        elif rl_signal == "BUY":
            recommendation = "BUY (RL Momentum)"
        elif avg_gmma_return > 0.15:
            recommendation = "BUY (GMMA Trend)"
        elif rl_signal == "SELL" or avg_gmma_return < -0.05:
            recommendation = "SELL / AVOID"

        return {
            "rl_action": rl_signal,
            "gmma_avg_pred": round(avg_gmma_return, 4),
            "recommendation": recommendation,
            "details": gmma_results
        }

def run_ensemble():
    # Use best known models
    RL_MODEL = "AltcoinRL_Modern/checkpoints/rl_model_130000_steps.zip"
    GMMA_DIR = "models"
    
    ensemble = MetaEnsemble(RL_MODEL, GMMA_DIR)
    
    # Process market_data tokens
    results = []
    data_dir = "market_data"
    files = [f for f in os.listdir(data_dir) if f.endswith(".parquet")][:15] # limit for test
    
    for f in files:
        symbol = f.split("_")[0]
        path = os.path.join(data_dir, f)
        df = pd.read_parquet(path)
        
        print(f"Analysing {symbol}...")
        res = ensemble.predict_coin(df)
        if "error" in res:
            print(f"  - Error: {res['error']}")
            continue
            
        res['symbol'] = symbol
        results.append(res)

    if not results:
        print("No valid results were generated.")
        return

    df_final = pd.DataFrame(results)
    print("\n--- Meta Ensemble Strategy Results ---")
    cols_to_print = ['symbol', 'rl_action', 'gmma_avg_pred', 'recommendation']
    avail_cols = [c for c in cols_to_print if c in df_final.columns]
    print(df_final[avail_cols])
    
    df_final.to_csv("ensemble_strategy_results.csv", index=False)

if __name__ == "__main__":
    run_ensemble()
