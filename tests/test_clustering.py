import pytest
import pandas as pd
from foundation.clustering import cluster_tokens

def test_cluster_tokens():
    df = pd.DataFrame({
        'mcap': [1e7, 2e7, 3e7, 4e7],
        'momentum': [0.1, 0.2, 0.3, 0.4],
        'fundamentals': [0.5, 0.6, 0.7, 0.8]
    })
    out = cluster_tokens(df, n_clusters=2)
    assert 'cluster' in out.columns
    assert 'archetype' in out.columns
