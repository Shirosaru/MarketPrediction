
"""
foundation.clustering
---------------------
Provides functions for clustering tokens into archetypes using KMeans.

Responsibilities:
- Cluster tokens by market cap, momentum, and fundamentals
- Assign readable archetype names to clusters
"""

import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from typing import List, Dict

def cluster_tokens(df_results: pd.DataFrame, n_clusters: int = 4) -> pd.DataFrame:
    """
    Groups tokens into archetypes based on behavior:
    - Size (Market Cap)
    - Volatility (Standard deviation of returns)
    - Momentum (Recent score)
    - Turnover (Vol/Mcap)
    Args:
        df_results (pd.DataFrame): DataFrame with features for clustering
        n_clusters (int): Number of clusters
    Returns:
        pd.DataFrame: DataFrame with 'cluster' and 'archetype' columns
    """
    if df_results.empty or len(df_results) < n_clusters:
        df_results['cluster'] = 0
        df_results['archetype'] = 'General'
        return df_results

    df = df_results.copy()
    
    # Features for clustering
    # Log transform size/mcap to handle scales
    df['log_mcap'] = np.log1p(df['mcap'])
    df['turnover'] = df['momentum'] # Using momentum as proxy if turnover isn't available, but it should be.
    # Actually, let's use what we have in df_results
    
    features = ['log_mcap', 'momentum', 'fundamentals']
    
    scaler = StandardScaler()
    X = scaler.fit_transform(df[features].fillna(0))
    
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    df['cluster'] = kmeans.fit_predict(X)
    
    # Assign readable names to clusters based on centroids
    centroids = kmeans.cluster_centers_
    # Simple mapping logic (can be refined)
    cluster_map = {}
    for i in range(n_clusters):
        # High Mcap, Moderate Momentum -> 'Blue Chip'
        # Low Mcap, High Momentum -> 'Explosion Candidate'
        c = centroids[i]
        mcap_val = c[0]
        mom_val = c[1]
        fund_val = c[2]
        
        if mcap_val > 0.5:
            cluster_map[i] = "Large Cap / Established"
        elif mom_val > 0.5:
            cluster_map[i] = "Momentum Leader"
        elif fund_val > 0.5:
            cluster_map[i] = "Protocol Growth / Value"
        else:
            cluster_map[i] = "Small Cap / Speculative"
            
    df['archetype'] = df['cluster'].map(cluster_map)
    return df

def rank_peer_relative(df_results: pd.DataFrame) -> pd.DataFrame:
    """Ranks tokens within their own clusters."""
    if 'cluster' not in df_results.columns:
        return df_results
        
    df = df_results.copy()
    df['peer_rank'] = df.groupby('cluster')['total_score'].rank(ascending=False)
    return df
