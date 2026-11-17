import pandas as pd
import os

# Get paths relative to project root
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
HISTORICAL_PATH = os.path.join(BASE_DIR, "archive", "OLD", "bitstamp-btcusd-minute-data", "data", "historical", "btcusd_bitstamp_1min_2012-2025.csv.gz")
UPDATES_PATH = os.path.join(BASE_DIR, "archive", "OLD", "bitstamp-btcusd-minute-data", "data", "updates", "btcusd_bitstamp_1min_latest.csv")
OUTPUT_PATH = os.path.join(BASE_DIR, "archive", "OLD", "bitstamp-btcusd-minute-data", "data", "btcusd_combined.csv")

def main():
    print(f"Reading historical data from {HISTORICAL_PATH}...")
    # Historical is likely large, read with chunking or just load if memory permits (2GB file might be huge in memory, but 94MB gz is likely ~500MB csv)
    # 94MB gz is probably manageable.
    df_hist = pd.read_csv(HISTORICAL_PATH, compression='gzip')
    print(f"Historical rows: {len(df_hist)}")
    
    print(f"Reading updates data from {UPDATES_PATH}...")
    df_updates = pd.read_csv(UPDATES_PATH)
    print(f"Update rows: {len(df_updates)}")
    
    # Normalize columns
    df_hist.columns = [c.lower() for c in df_hist.columns]
    df_updates.columns = [c.lower() for c in df_updates.columns]
    
    # Ensure timestamps are datetime
    # Assuming 'timestamp' column exists
    time_col = 'timestamp' if 'timestamp' in df_hist.columns else 'date'
    
    if time_col not in df_hist.columns:
        print(f"Error: Could not find timestamp column. Columns: {df_hist.columns}")
        return

    df_hist[time_col] = pd.to_datetime(df_hist[time_col], unit='s' if df_hist[time_col].dtype in ['int64', 'float64'] else None)
    df_updates[time_col] = pd.to_datetime(df_updates[time_col], unit='s' if df_updates[time_col].dtype in ['int64', 'float64'] else None)
    
    print("Concatenating...")
    df_combined = pd.concat([df_hist, df_updates])
    
    print("Dropping duplicates...")
    df_combined = df_combined.drop_duplicates(subset=[time_col])
    
    print("Sorting by date...")
    df_combined = df_combined.sort_values(by=time_col)
    
    print(f"Saving to {OUTPUT_PATH}...")
    df_combined.to_csv(OUTPUT_PATH, index=False)
    print("Done!")

if __name__ == "__main__":
    main()
