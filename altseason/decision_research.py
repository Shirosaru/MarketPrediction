"""Offline, paper-only research on whether an altcoin can outperform BTC."""

import argparse
import hashlib
import json
import math
import os
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression


FEATURES = ["asset_5d", "asset_30d", "btc_5d", "btc_30d"]
MODEL_VERSION = "relative-logit-v1"
JEV_MODEL = "jev-1.14.0"
JEV_QUESTIONS = {
    "reported_exploit": {"type": "noul", "instructions": "Does the text report an actual security exploit or theft affecting a crypto protocol or exchange?"},
    "reported_regulatory_action": {"type": "noul", "instructions": "Does the text report an actual regulatory enforcement action against a crypto project or exchange?"},
}


def review_news_with_jev(text):
    """Send explicitly provided text to TypeSafe for human-reviewed research only."""
    if not isinstance(text, str) or not text.strip() or len(text) > 12000:
        raise ValueError("news text must be nonempty and at most 12000 characters")
    api_key = os.environ.get("TYPESAFE_API_KEY")
    if not api_key:
        raise ValueError("TYPESAFE_API_KEY is required for the opt-in Jev review")
    import requests

    response = requests.post("https://api.typesafe.ai/v1/systemone",
                             headers={"Authorization": f"Bearer {api_key}"},
                             json={"model": JEV_MODEL, "state": text, "questions": JEV_QUESTIONS}, timeout=15)
    response.raise_for_status()
    payload = response.json()
    if payload.get("model") != JEV_MODEL:
        raise ValueError("Jev response model does not match the pinned version")
    answers = payload.get("answers")
    if not isinstance(answers, dict) or set(answers) != set(JEV_QUESTIONS):
        raise ValueError("invalid Jev response questions")
    probabilities = {}
    for name in JEV_QUESTIONS:
        answer = answers[name]
        if not isinstance(answer, dict) or answer.get("type") != "noul":
            raise ValueError("invalid Jev response type")
        probability = answer.get("noul")
        if isinstance(probability, bool) or not isinstance(probability, (int, float)) or not math.isfinite(probability) or not 0 <= probability <= 1:
            raise ValueError("invalid Jev probability")
        probabilities[name] = float(probability)
    return {"model": JEV_MODEL, "question_version": "news-risk-v1", "reviewed_at": datetime.now(timezone.utc).isoformat(),
            "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "probabilities": probabilities, "disposition": "HUMAN_REVIEW", "validated_for_trading": False}


def learn_feedback(outcomes, min_train=10, min_test=5):
    """Select a fixed shrinkage policy on older outcomes and test it on later ones."""
    if len(outcomes) < min_train + min_test:
        return {"status": "insufficient_feedback", "weight": 0.0, "samples": len(outcomes)}
    split = max(min_train, int(len(outcomes) * 0.7))
    if len(outcomes) - split < min_test:
        return {"status": "insufficient_feedback", "weight": 0.0, "samples": len(outcomes)}
    probabilities = np.array([item["probability"] for item in outcomes], dtype=float)
    labels = np.array([item["outcome"] for item in outcomes], dtype=float)
    weights = (0.0, 0.25, 0.5, 0.75, 1.0)
    train_errors = [float(np.mean((0.5 + weight * (probabilities[:split] - 0.5) - labels[:split]) ** 2))
                    for weight in weights]
    selected = weights[int(np.argmin(train_errors))]
    test_errors = float(np.mean((0.5 + selected * (probabilities[split:] - 0.5) - labels[split:]) ** 2))
    baseline = float(np.mean((0.5 - labels[split:]) ** 2))
    accepted = selected > 0 and test_errors < baseline
    return {"status": "validated" if accepted else "feedback_not_validated",
            "weight": selected if accepted else 0.0, "selected_weight": selected,
            "samples": len(outcomes), "train_samples": split, "test_samples": len(outcomes) - split,
            "test_brier": test_errors, "baseline_brier": baseline}


def prepare_price_features(prices, symbol, as_of, horizon):
    """Build point-in-time features and matured BTC-relative labels."""
    if horizon < 1:
        raise ValueError("horizon must be positive")
    data = prices.copy()
    data["date"] = pd.to_datetime(data["date"], utc=True, errors="raise")
    data["symbol"] = data["symbol"].astype(str).str.upper()
    data["close"] = pd.to_numeric(data["close"], errors="raise")
    if data.duplicated(["date", "symbol"]).any():
        raise ValueError("duplicate date and symbol")
    if not np.isfinite(data["close"]).all() or (data["close"] <= 0).any():
        raise ValueError("prices must be finite and positive")
    if (data["date"] != data["date"].dt.normalize()).any():
        raise ValueError("dates must identify UTC daily bars at midnight")
    cutoff = pd.Timestamp(as_of)
    cutoff = cutoff.tz_localize("UTC") if cutoff.tzinfo is None else cutoff.tz_convert("UTC")
    data = data[data["date"] < cutoff.normalize()]
    symbol = symbol.upper()
    if symbol == "BTC":
        raise ValueError("asset must differ from BTC")
    frame = data[data["symbol"].isin([symbol, "BTC"])].pivot(index="date", columns="symbol", values="close")
    if symbol not in frame or "BTC" not in frame or frame.empty:
        raise ValueError("both asset and BTC prices are required")
    frame = frame.asfreq("D")
    asset, btc = frame[symbol], frame["BTC"]
    features = pd.DataFrame({
        "asset_5d": asset / asset.shift(5) - 1,
        "asset_30d": asset / asset.shift(30) - 1,
        "btc_5d": btc / btc.shift(5) - 1,
        "btc_30d": btc / btc.shift(30) - 1,
    })
    future_asset = asset.shift(-horizon) / asset - 1
    future_btc = btc.shift(-horizon) / btc - 1
    labels = (future_asset > future_btc).astype(float).where(future_asset.notna() & future_btc.notna())
    labeled = features.join(labels.rename("label")).dropna()
    return symbol, cutoff, features, labeled


def evaluate_prices(prices, symbol, as_of, horizon=30, min_train=60, min_test=20):
    """Train on matured labels, evaluate chronologically, and return a paper signal."""
    if min_train < 2 or min_test < 1:
        raise ValueError("sample minimums must be positive")
    symbol, cutoff, features, labeled = prepare_price_features(prices, symbol, as_of, horizon)
    if len(labeled) < min_train + min_test:
        return {"symbol": symbol, "status": "insufficient_data", "action": "ABSTAIN"}
    split = labeled.index[int(len(labeled) * 0.7)]
    train = labeled[labeled.index + pd.Timedelta(days=horizon) < split]
    test = labeled[labeled.index >= split]
    if len(train) < min_train or len(test) < min_test or train["label"].nunique() < 2:
        return {"symbol": symbol, "status": "insufficient_data", "action": "ABSTAIN"}
    model = LogisticRegression(max_iter=1000, random_state=0)
    model.fit(train[FEATURES], train["label"])
    predicted = model.predict_proba(test[FEATURES])[:, 1]
    observed = test["label"].to_numpy()
    brier = float(np.mean((predicted - observed) ** 2))
    baseline = float(np.mean((float(train["label"].mean()) - observed) ** 2))
    latest = features.dropna()
    result = {"symbol": symbol, "status": "evaluated", "action": "ABSTAIN", "horizon_days": horizon,
              "train_count": len(train), "test_count": len(test), "test_start": split.isoformat(),
              "model_brier": brier, "baseline_brier": baseline, "as_of": cutoff.isoformat(),
              "model_version": MODEL_VERSION}
    expected_date = cutoff.normalize() - pd.Timedelta(days=1)
    if latest.empty or latest.index[-1] != expected_date or labeled["label"].nunique() < 2:
        result["status"] = "missing_latest_data"
        return result
    model.fit(labeled[FEATURES], labeled["label"])
    result["feature_date"] = latest.index[-1].isoformat()
    result["probability_outperform_btc"] = float(model.predict_proba(latest[FEATURES].iloc[[-1]])[0, 1])
    if brier < baseline:
        result["action"] = "RESEARCH_ONLY"
    return result


def journal_forecast(path, result):
    """Append a research forecast with its actual recording time."""
    if result.get("status") != "evaluated" or "probability_outperform_btc" not in result:
        raise ValueError("only complete forecasts can be journaled")
    record = {"recorded_at": datetime.now(timezone.utc).isoformat(), "forecast": result}
    with open(path, "a", encoding="utf-8") as journal:
        journal.write(json.dumps(record, allow_nan=False) + "\n")


def matured_forecasts(path, prices, as_of):
    """Return timely forecasts with outcomes from completed UTC daily bars."""
    cutoff = pd.Timestamp(as_of)
    cutoff = cutoff.tz_localize("UTC") if cutoff.tzinfo is None else cutoff.tz_convert("UTC")
    data = prices.copy()
    data["date"] = pd.to_datetime(data["date"], utc=True, errors="raise")
    data["symbol"] = data["symbol"].astype(str).str.upper()
    data["close"] = pd.to_numeric(data["close"], errors="raise")
    if data.duplicated(["date", "symbol"]).any() or not np.isfinite(data["close"]).all() or (data["close"] <= 0).any():
        raise ValueError("prices must be unique, finite and positive")
    data = data[data["date"] < cutoff.normalize()].set_index(["date", "symbol"])["close"]
    with open(path, encoding="utf-8") as journal:
        records = [json.loads(line) for line in journal if line.strip()]
    outcomes = []
    for record in records:
        forecast = record["forecast"]
        start = pd.Timestamp(forecast["feature_date"])
        end = start + pd.Timedelta(days=forecast["horizon_days"])
        recorded = pd.Timestamp(record["recorded_at"])
        if not start + pd.Timedelta(days=1) <= recorded < start + pd.Timedelta(days=2):
            continue
        if recorded > cutoff or end >= cutoff.normalize():
            continue
        symbol = forecast["symbol"]
        probability = forecast["probability_outperform_btc"]
        keys = [(start, symbol), (end, symbol), (start, "BTC"), (end, "BTC")]
        if not all(key in data.index for key in keys):
            continue
        asset_start, asset_end, btc_start, btc_end = (float(data.loc[key]) for key in keys)
        outcome = float(asset_end / asset_start > btc_end / btc_start)
        raw_probability = forecast.get("raw_probability_outperform_btc", probability)
        if not (0 <= probability <= 1 and 0 <= raw_probability <= 1):
            raise ValueError("forecast probabilities must be between zero and one")
        outcomes.append({"start": start, "recorded": recorded, "symbol": symbol,
                         "horizon": forecast["horizon_days"], "model_version": forecast.get("model_version"),
                         "probability": raw_probability, "published_probability": probability, "outcome": outcome})
    return outcomes


def review_journal(path, prices, as_of):
    """Score matured published forecasts, including duplicate research runs."""
    outcomes = matured_forecasts(path, prices, as_of)
    scores = [(item["published_probability"] - item["outcome"]) ** 2 for item in outcomes]
    return {"matured_forecasts": len(scores), "brier": float(np.mean(scores)) if scores else None}


def apply_feedback(result, path, prices, as_of):
    """Use only matching, non-overlapping matured forecasts to adjust a paper signal."""
    if result.get("status") != "evaluated" or "probability_outperform_btc" not in result:
        return result
    outcomes = matured_forecasts(path, prices, as_of)
    candidates = sorted((item for item in outcomes if item["symbol"] == result["symbol"]
                         and item["horizon"] == result["horizon_days"]
                         and item["model_version"] == result["model_version"]),
                        key=lambda item: (item["start"], item["recorded"]))
    independent = []
    for candidate in candidates:
        if independent and candidate["start"] <= independent[-1]["start"] + pd.Timedelta(days=candidate["horizon"]):
            continue
        independent.append(candidate)
    feedback = learn_feedback(independent)
    raw = result["probability_outperform_btc"]
    adjusted = dict(result)
    adjusted["raw_probability_outperform_btc"] = raw
    adjusted["probability_outperform_btc"] = 0.5 + feedback["weight"] * (raw - 0.5)
    adjusted["feedback"] = feedback
    if feedback["status"] != "validated":
        adjusted["action"] = "ABSTAIN"
    return adjusted


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prices_csv", help="CSV with UTC daily date, symbol and close columns")
    parser.add_argument("symbol", help="Altcoin ticker to compare against BTC")
    parser.add_argument("--as-of", required=True, help="UTC evaluation date; current day's bar is excluded")
    parser.add_argument("--horizon", type=int, default=30)
    parser.add_argument("--journal", help="Append complete forecasts to this JSON Lines file")
    parser.add_argument("--review-journal", help="Score matured forecasts from this JSON Lines file")
    parser.add_argument("--learn-from", help="Use matured forecasts in this journal to adjust the paper signal")
    parser.add_argument("--jev-news", help="Send this text file to TypeSafe Jev for human-only news review")
    args = parser.parse_args()
    if args.review_journal and args.jev_news:
        parser.error("--jev-news cannot be used with --review-journal")
    prices = pd.read_csv(args.prices_csv)
    if args.review_journal:
        print(json.dumps(review_journal(args.review_journal, prices, args.as_of), indent=2))
        return
    result = evaluate_prices(prices, args.symbol, args.as_of, args.horizon)
    if args.learn_from:
        result = apply_feedback(result, args.learn_from, prices, args.as_of)
    if args.jev_news:
        if result.get("status") != "evaluated":
            result["jev_review"] = {"status": "skipped_no_research_forecast", "disposition": "HUMAN_REVIEW"}
            result["action"] = "ABSTAIN"
        else:
            try:
                with open(args.jev_news, encoding="utf-8") as news_file:
                    result["jev_review"] = review_news_with_jev(news_file.read(12001))
            except Exception:
                result["jev_review"] = {"status": "unavailable", "disposition": "HUMAN_REVIEW"}
                result["action"] = "ABSTAIN"
    if args.journal:
        journal_forecast(args.journal, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()