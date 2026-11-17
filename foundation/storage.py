
"""
foundation.storage
------------------
Provides the FeatureStore class for efficient storage and retrieval of market and feature data using DuckDB and Parquet.

Responsibilities:
- Store and retrieve OHLCV and feature data
- Use Parquet for efficient disk storage
- Use DuckDB for fast analytics and queries
"""

import duckdb
import pandas as pd
import os
from typing import Optional, List


class FeatureStore:
    """
    Stores and retrieves market and feature data using DuckDB and Parquet files.
    """
    def __init__(self, db_path: str = "features.duckdb", data_dir: str = "data"):
        """
        Args:
            db_path (str): Path to DuckDB database file.
            data_dir (str): Directory for Parquet files.
        """
        self.db_path = db_path
        self.data_dir = data_dir
        if not os.path.exists(self.data_dir):
            os.makedirs(self.data_dir)
        self.conn = duckdb.connect(self.db_path)
        self._initialize_db()

    def _initialize_db(self):
        """
        Initialize the database schema (if needed).
        """
        # Create a table for market data if it doesn't exist
        # We'll use Parquet files for the actual storage and DuckDB as the query engine
        pass

    def save_market_data(self, df: pd.DataFrame, symbol: str):
        """Save OHLCV data for a specific symbol to a Parquet file."""
        import logging
        if df.empty:
            return
        df = df.copy()
        if 'symbol' not in df.columns:
            df['symbol'] = symbol
        file_path = os.path.join(self.data_dir, f"{symbol}_market.parquet")
        df.to_parquet(file_path, index=True)
        logging.info(f"  Saved {symbol} market data to {file_path}")

    def save_features(self, df: pd.DataFrame, symbol: str, feature_type: str = "zscores"):
        """Save computed features/scores to a Parquet file."""
        import logging
        if df.empty:
            return
        file_path = os.path.join(self.data_dir, f"{symbol}_{feature_type}.parquet")
        df.to_parquet(file_path, index=True)
        logging.info(f"  Saved {symbol} {feature_type} to {file_path}")

    def get_market_data(self, symbol: str) -> pd.DataFrame:
        """Retrieve market data for a symbol."""
        file_path = os.path.join(self.data_dir, f"{symbol}_market.parquet")
        if os.path.exists(file_path):
            return pd.read_parquet(file_path)
        return pd.DataFrame()

    def get_all_symbols_at_date(self, date_str: str, feature_type: str = "market") -> pd.DataFrame:
        """Query all symbols for a specific date across all parquet files."""
        # Use DuckDB to query across the parity folder
        query = f"""
        SELECT * FROM read_parquet('{self.data_dir}/*_{feature_type}.parquet')
        WHERE date = '{date_str}'
        """
        try:
            return self.conn.execute(query).df()
        except Exception as e:
            print(f"Error querying date {date_str}: {e}")
            return pd.DataFrame()

    def close(self):
        self.conn.close()

if __name__ == "__main__":
    # Quick test
    fs = FeatureStore(db_path="test_features.duckdb", data_dir="test_data")
    # Clean up test files if needed
    fs.close()
