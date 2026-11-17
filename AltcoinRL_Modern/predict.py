import argparse
import pandas as pd
import numpy as np
from sb3_contrib import RecurrentPPO
from env import AltcoinTradingEnv
from data_loader import load_and_preprocess_data

def predict(model_path, data_path):
    # Load Model
    print(f"Loading model from {model_path}...")
    model = RecurrentPPO.load(model_path)
    
    # Load Data
    df = load_and_preprocess_data(data_path)
    
    # Create Env (Non-vectorized for simple loop)
    # We need the environment to normalize/prepare observations consistent with training
    # But usually we just pass the raw observation if we didn't use VecNormalize.
    # We implemented raw observations in env.py, so it's consistent.
    env = AltcoinTradingEnv(df)
    
    obs, _ = env.reset()
    
    # LSTM states
    lstm_states = None
    num_envs = 1
    # Episode start signals are used to reset the lstm states
    episode_starts = np.ones((num_envs,), dtype=bool)
    
    actions = []
    rewards = []
    net_worths = []
    
    print("Running prediction loop...")
    done = False
    
    while not done:
        action, lstm_states = model.predict(obs, state=lstm_states, episode_start=episode_starts, deterministic=True)
        obs, reward, done, truncated, info = env.step(action)
        episode_starts = done
        
        actions.append(action)
        rewards.append(reward)
        net_worths.append(info['net_worth'])
        
    # Stats
    df_res = df.iloc[env.window_size:].copy()
    # Adjust length if truncated
    df_res = df_res.iloc[:len(actions)]
    
    df_res['action'] = actions
    df_res['net_worth'] = net_worths
    
    print("Prediction complete.")
    final_val = net_worths[-1]
    print(f"Final Net Worth: {final_val:.2f} (Initial: {env.initial_balance})")
    print(f"Return: {((final_val/env.initial_balance)-1)*100:.2f}%")
    
    return df_res

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, required=True)
    parser.add_argument('--data', type=str, required=True)
    parser.add_argument('--out', type=str, default='prediction_results.csv')
    args = parser.parse_args()
    
    results = predict(args.model, args.data)
    results.to_csv(args.out)
    print(f"Results saved to {args.out}")
