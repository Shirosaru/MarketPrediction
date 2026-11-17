"""Daily, paper-only forecast runner using the existing outcome journal."""

import argparse
import fcntl
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

from altseason.decision_research import MODEL_VERSION, apply_feedback, evaluate_prices, journal_forecast, review_journal


ROOT = Path(__file__).resolve().parent.parent
SYMBOLS = ("BTC", "ETH", "SOL", "AAVE")
HORIZONS = (30, 90, 180)
API = "https://data-api.binance.vision/api/v3/klines"


def earliest_journal_date(journal, as_of):
    journal = Path(journal)
    if not journal.exists():
        return None
    with journal.open(encoding="utf-8") as source:
        dates = [pd.to_datetime(json.loads(line)["forecast"]["feature_date"], utc=True, errors="raise")
                 for line in source if line.strip()]
    dates = [date for date in dates if date < pd.Timestamp(as_of).normalize()]
    return min(dates) if dates else None


def fetch_prices(as_of, session=requests, earliest=None):
    frames = []
    for symbol in SYMBOLS:
        pages = []
        end_time = None
        while True:
            params = {"symbol": symbol + "USDT", "interval": "1d", "limit": 1000}
            if end_time is not None:
                params["endTime"] = end_time
            response = session.get(API, params=params, timeout=30)
            response.raise_for_status()
            bars = response.json()
            if not bars:
                break
            oldest = min(int(bar[0]) for bar in bars)
            if end_time is not None and oldest > end_time:
                raise ValueError(f"non-advancing price history for {symbol}")
            pages.extend(bars)
            if earliest is None or pd.Timestamp(oldest, unit="ms", tz="UTC") <= earliest or len(bars) < 1000:
                break
            end_time = oldest - 1
        frame = pd.DataFrame({"date": pd.to_datetime([bar[0] for bar in pages], unit="ms", utc=True),
                              "symbol": symbol, "close": [float(bar[4]) for bar in pages]})
        completed = frame[frame["date"] < pd.Timestamp(as_of).normalize()]
        if completed.empty or completed["date"].max() != pd.Timestamp(as_of).normalize() - pd.Timedelta(days=1):
            raise ValueError(f"missing latest completed daily bar for {symbol}")
        frames.append(completed)
    return pd.concat(frames, ignore_index=True)


def run_once(prices, as_of, journal):
    journal = Path(journal)
    if not journal.exists():
        journal.touch(exist_ok=True)
    review = review_journal(journal, prices, as_of)
    with journal.open(encoding="utf-8") as source:
        records = [json.loads(line) for line in source if line.strip()]
    existing = {(entry["forecast"].get("symbol"), entry["forecast"].get("horizon_days"),
                 entry["forecast"].get("feature_date"), entry["forecast"].get("model_version")) for entry in records}
    results = []
    for symbol in SYMBOLS[1:]:
        for horizon in HORIZONS:
            result = evaluate_prices(prices, symbol, as_of, horizon)
            result = apply_feedback(result, journal, prices, as_of)
            key = (symbol, horizon, result.get("feature_date"), MODEL_VERSION)
            if result.get("status") == "evaluated" and "probability_outperform_btc" in result and key not in existing:
                journal_forecast(journal, result)
                existing.add(key)
            results.append(result)
    return {"as_of": pd.Timestamp(as_of).isoformat(), "source": API, "quote_currency": "USDT",
            "mode": "paper_only", "prior_forecast_review": review, "forecasts": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--journal", type=Path, default=ROOT / "Results" / "forecasts.jsonl")
    parser.add_argument("--output", type=Path, default=ROOT / "Results" / "periodic_forecasts.json")
    args = parser.parse_args()
    as_of = datetime.now(timezone.utc)
    lock_path = args.journal.with_name(args.journal.name + ".lock")
    with lock_path.open("a", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        prices = fetch_prices(as_of, earliest=earliest_journal_date(args.journal, as_of))
        result = run_once(prices, as_of, args.journal)
        temporary = args.output.with_name(args.output.name + ".tmp")
        with temporary.open("w", encoding="utf-8") as output:
            json.dump(result, output, indent=2, allow_nan=False)
            output.write("\n")
        os.replace(temporary, args.output)
    print(json.dumps({"as_of": result["as_of"], "output": str(args.output), "mode": result["mode"]}))


if __name__ == "__main__":
    main()