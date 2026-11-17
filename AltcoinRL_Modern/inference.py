import os
import sys
import pandas as pd
import numpy as np
from sb3_contrib import RecurrentPPO
from stable_baselines3.common.vec_env import DummyVecEnv

# Ensure we can import the environment
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from env import AltcoinTradingEnv
from data_loader import compute_gmma_features

RL_FEATURES = [
    'open', 'high', 'low', 'close', 'volume', 'EMA2', 'aboveEMA2', 'EMA3', 'aboveEMA3', 
    'EMA4', 'aboveEMA4', 'EMA5', 'aboveEMA5', 'EMA10', 'aboveEMA10', 'EMA15', 'aboveEMA15', 
    'EMA20', 'aboveEMA20', 'EMA30', 'aboveEMA30', 'EMA40', 'aboveEMA40', 'EMA50', 'aboveEMA50', 
    'EMA60', 'aboveEMA60', 'EMA70', 'aboveEMA70', 'EMA80', 'aboveEMA80', 'EMA90', 'aboveEMA90', 
    'EMA100', 'aboveEMA100', 'EMA150', 'aboveEMA150', 'EMA200', 'aboveEMA200', 'upperBB', 
    'middleBB', 'lowerBB', 'aboveUpperBB', 'belowLowerBB', 'SAR', 'aboveSAR', 'RSI', 
    'oversoldRSI', 'overboughtRSI', 'CDL2CROWS', 'CDL3BLACKCROWS', 'CDL3WHITESOLDIERS', 
    'CDLDOJI', 'CDLENGULFING', 'CDLHAMMER', 'CDLHANGINGMAN', 'CDLHARAMI', 'CDLMAUBOZU', 
    'CDLMORNINGSTAR', 'CDLEVENINGSTAR', 'CDLSHOOTINGSTAR', 'CDLSPINNINGTOP'
]

_MODEL = None
_MODEL_PATH = None

def load_model(model_path):
    global _MODEL, _MODEL_PATH
    if _MODEL is None or _MODEL_PATH != model_path:
        print(f"Loading RL model from {model_path}...")
        try:
            _MODEL = RecurrentPPO.load(model_path)
            _MODEL_PATH = model_path
        except Exception as e:
            print(f"Failed to load model: {e}")
            return None
    return _MODEL

def predict_single_coin(df_ohlcv, model_path, lookback=100):
    """
    Run RL prediction on a single coin's DataFrame.
    
    Args:
        df_ohlcv: DataFrame with Open, High, Low, Close, Volume.
        model_path: Path to the .zip model file.
        lookback: Number of recent candles to use for context (though LSTM has internal state, 
                  we usually need to feed a sequence if we want to warm it up, 
                  or just the latest observation if we rely on state=None which implies start of episode).
                  
    Returns:
        float: Predicted action/sentiment (this model returns discrete actions 0,1,2).
               We might return the action and maybe a 'confidence' if we can access logits,
               but for now just the action.
    """
    model = load_model(model_path)
    if model is None:
        return None
        
    # 1. Compute Features
    # ensure columns lower
    df = df_ohlcv.copy()
    df.columns = [c.lower() for c in df.columns]
    
    # Needs to handle potentially small dataframes or missing columns?
    # trend_screener usually has >260 points.
    
    try:
        df_features = compute_gmma_features(df)
        df_features = df_features.dropna()
        
        if len(df_features) == 0:
            return None
            
        # 2. Select only the features the model was trained on
        # Ensure all required columns exist, fill missing with 0 if necessary
        for col in RL_FEATURES:
            if col not in df_features.columns:
                df_features[col] = 0.0
        
        df_for_env = df_features[RL_FEATURES].copy()
            
        # 3. Setup Env for valid observation construction
        # We only need the latest observation?
        # But RecurrentPPO works best with sequences. 
        # Ideally we run the model on the last 'lookback' steps
        
        if len(df_for_env) > lookback:
            df_recent = df_for_env.iloc[-lookback:]
        else:
            df_recent = df_for_env
            
        env = AltcoinTradingEnv(df_recent)
        obs, _ = env.reset()
        
        lstm_states = None
        episode_starts = np.ones((1,), dtype=bool)
        
        action = 0
        done = False
        
        # Run through the sequence to update LSTM state
        # (This simulates playing through the recent history so the agent "knows" what happened)
        # Note: This is computationally expensive to do for every coin if lookback is huge.
        # But for 100 steps it's fast.
        
        current_step_idx = 0
        
        # We can iterate until the end
        # The env starts at window_size.
        # If df_recent is small (e.g. just window_size + 1), we get 1 step.
        
        # Actually, AltcoinTradingEnv step() iterates internally.
        # We need to manually drive the model.
        
        # Let's just predict on the very last step?
        # No, LSTM needs context.
        # We simulate the episode from start of df_recent.
        
        while True:
            # SB3 models expect (n_envs, ...) shape. 
            # RecurrentPPO also expects the temporal dimension if not using VecEnv?
            # Actually, standard predict() handles the batch dim if we pass it correctly.
            obs_input = np.expand_dims(obs, axis=0) # (1, time, features)

            # Compatibility layer: ensure obs_input matches model.observation_space
            try:
                obs_space_shape = model.observation_space.shape  # e.g. (30, 65)
            except Exception:
                obs_space_shape = None

            if obs_space_shape is not None:
                # support shapes like (time, features) or (n_envs, time, features)
                if len(obs_space_shape) == 2:
                    exp_time, exp_feat = obs_space_shape
                elif len(obs_space_shape) >= 2:
                    exp_time, exp_feat = obs_space_shape[-2], obs_space_shape[-1]
                else:
                    exp_time, exp_feat = obs_input.shape[1], obs_input.shape[2]

                cur_time, cur_feat = obs_input.shape[1], obs_input.shape[2]

                # Adjust time dimension: truncate or pad at the front with zeros
                if cur_time < exp_time:
                    pad_time = exp_time - cur_time
                    pad_arr = np.zeros((obs_input.shape[0], pad_time, cur_feat), dtype=obs_input.dtype)
                    obs_input = np.concatenate([pad_arr, obs_input], axis=1)
                elif cur_time > exp_time:
                    obs_input = obs_input[:, -exp_time:, :]

                # Adjust feature dimension: truncate or pad with zeros at the end
                if cur_feat < exp_feat:
                    pad_feat = exp_feat - cur_feat
                    pad_arr = np.zeros((obs_input.shape[0], exp_time, pad_feat), dtype=obs_input.dtype)
                    obs_input = np.concatenate([obs_input, pad_arr], axis=2)
                elif cur_feat > exp_feat:
                    obs_input = obs_input[:, :, :exp_feat]

            # Ensure float32
            obs_input = obs_input.astype(np.float32)
            
            action, lstm_states = model.predict(obs_input, state=lstm_states, episode_start=episode_starts, deterministic=True)
            
            # Use the underlying action (it returns an array of actions for n_envs)
            if isinstance(action, np.ndarray):
                act_to_env = action[0]
            else:
                act_to_env = action
                
            obs, reward, done, truncated, info = env.step(act_to_env)
            episode_starts = np.array([done])
            
            if done:
                break
                
        # The last action taken is what we want
        return int(act_to_env)
        
    except Exception as e:
        print(f"Prediction error: {e}")
        return None
