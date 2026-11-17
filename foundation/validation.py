import pandera as pa
import pandas as pd

market_data_schema = pa.DataFrameSchema({
    "symbol": pa.Column(pa.String),
    "id": pa.Column(pa.String),
    "name": pa.Column(pa.String),
    "mcap": pa.Column(pa.Float),
    "vol": pa.Column(pa.Float),
    "vol_to_mcap": pa.Column(pa.Float),
    "commit_count_4w": pa.Column(pa.Int),
})

def validate_market_data(df: pd.DataFrame) -> pd.DataFrame:
    return market_data_schema.validate(df)
