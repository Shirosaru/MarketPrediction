import sys
import os
import pandas as pd
import numpy as np

# Verify path to access altseason module
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from altseason.features_gmma import compute_gmma_features

def load_and_preprocess_data(csv_path):
    """
    Loads CSV data and computes GMMA features.
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Data file not found: {csv_path}")
        
    print(f"Loading data from {csv_path}...")
    df = pd.read_csv(csv_path)
    
    # Ensure standard names
    df.columns = [c.lower() for c in df.columns]
    
    # Needs Date/Timestamp as index or column? features_gmma expects 'close', etc.
    if 'timestamp' in df.columns:
        df['date'] = pd.to_datetime(df['timestamp'])
    
    print("Computing GMMA features...")
    df_features = compute_gmma_features(df)
    
    # Drop rows with NaNs (created by indicators)
    df_features = df_features.dropna()
    
    # Select only numeric columns for RL observation, but keep Price/Date for Env
    # The Env determines 'close' using column name.
    
    print(f"Data ready: {len(df_features)} rows.")
    return df_features
