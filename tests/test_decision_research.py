import json

import numpy as np
import pandas as pd
import pytest
import requests

from altseason.decision_research import (
    JEV_MODEL, MODEL_VERSION, apply_feedback, evaluate_prices, journal_forecast, learn_feedback,
    review_journal, review_news_with_jev,
)
from altseason.periodic_research import fetch_prices, run_once
from altseason.walk_forward import walk_forward


@pytest.fixture
def prices():
    random = np.random.default_rng(42)
    dates = pd.date_range("2025-01-01", periods=400, tz="UTC")
    return pd.concat([
        pd.DataFrame({"date": dates, "symbol": symbol,
                      "close": 100 * np.exp(np.cumsum(random.normal(0, 0.02, len(dates))))})
        for symbol in ("BTC", "SOL")
    ])


def test_future_prices_do_not_affect_research(prices):
    cutoff = "2025-12-01"
    expected = evaluate_prices(prices, "SOL", cutoff)
    changed = prices.copy()
    changed.loc[changed["date"] >= pd.Timestamp(cutoff, tz="UTC"), "close"] *= 100
    assert evaluate_prices(changed, "SOL", cutoff) == expected
    assert expected["status"] == "evaluated"
    assert expected["action"] in {"ABSTAIN", "RESEARCH_ONLY"}


def test_stale_data_and_short_history_abstain(prices):
    assert evaluate_prices(prices, "SOL", "2026-02-07")["status"] == "missing_latest_data"
    assert evaluate_prices(prices, "SOL", "2025-03-01")["action"] == "ABSTAIN"


def test_rejects_bad_prices_and_duplicate_bars(prices):
    with pytest.raises(ValueError):
        evaluate_prices(pd.concat([prices, prices.iloc[[0]]]), "SOL", "2026-02-05")
    prices.loc[prices.index[0], "close"] = 0
    with pytest.raises(ValueError):
        evaluate_prices(prices, "SOL", "2026-02-05")


def test_journal_only_scores_timely_matured_forecasts(tmp_path, prices):
    forecast = evaluate_prices(prices, "SOL", "2025-12-01")
    journal = tmp_path / "forecasts.jsonl"
    timely = {"recorded_at": "2025-12-01T12:00:00+00:00", "forecast": forecast}
    late = {"recorded_at": "2025-12-03T12:00:00+00:00", "forecast": forecast}
    journal.write_text(json.dumps(timely) + "\n" + json.dumps(late) + "\n")
    assert review_journal(journal, prices, "2025-12-30")["matured_forecasts"] == 0
    review = review_journal(journal, prices, "2026-01-02")
    assert review["matured_forecasts"] == 1
    assert 0 <= review["brier"] <= 1
    journal_forecast(journal, forecast)
    assert len(journal.read_text().splitlines()) == 3


def test_feedback_learning_requires_later_validation():
    good = [{"probability": 0.8, "outcome": 1.0}] * 20
    bad = [{"probability": 0.8, "outcome": 0.0}] * 20
    assert learn_feedback(good)["weight"] == 1.0
    assert learn_feedback(bad)["weight"] == 0.0
    assert learn_feedback(good[:3])["status"] == "insufficient_feedback"
    assert learn_feedback(good[:14] + bad[14:])["status"] == "feedback_not_validated"


def test_feedback_uses_only_matching_nonoverlapping_matured_forecasts(tmp_path, prices):
    price_index = prices.set_index(["date", "symbol"])["close"]
    records = []
    for start in pd.date_range("2025-03-01", periods=20, freq="6D", tz="UTC"):
        end = start + pd.Timedelta(days=5)
        outcome = (price_index.loc[(end, "SOL")] / price_index.loc[(start, "SOL")]
                   > price_index.loc[(end, "BTC")] / price_index.loc[(start, "BTC")])
        forecast = {"symbol": "SOL", "feature_date": start.isoformat(), "horizon_days": 5,
                    "model_version": MODEL_VERSION, "probability_outperform_btc": 0.8 if outcome else 0.2}
        record = {"recorded_at": (start + pd.Timedelta(days=1, hours=12)).isoformat(), "forecast": forecast}
        records.extend([record, record])
    journal = tmp_path / "forecasts.jsonl"
    journal.write_text("".join(json.dumps(record) + "\n" for record in records))
    current = {"status": "evaluated", "action": "RESEARCH_ONLY", "symbol": "SOL", "horizon_days": 5,
               "model_version": MODEL_VERSION, "probability_outperform_btc": 0.8}
    learned = apply_feedback(current, journal, prices, "2026-02-05")
    assert learned["feedback"]["samples"] == 20
    assert learned["feedback"]["status"] == "validated"
    assert learned["probability_outperform_btc"] == pytest.approx(0.8)
    unmatched = apply_feedback({**current, "horizon_days": 6}, journal, prices, "2026-02-05")
    assert unmatched["action"] == "ABSTAIN"
    assert unmatched["probability_outperform_btc"] == 0.5


def test_feedback_does_not_use_future_outcomes(tmp_path, prices):
    start = pd.Timestamp("2025-11-29", tz="UTC")
    forecast = {"symbol": "SOL", "feature_date": start.isoformat(), "horizon_days": 5,
                "model_version": MODEL_VERSION, "probability_outperform_btc": 0.8}
    journal = tmp_path / "forecasts.jsonl"
    journal.write_text(json.dumps({"recorded_at": "2025-11-30T12:00:00+00:00", "forecast": forecast}) + "\n")
    current = {"status": "evaluated", "action": "RESEARCH_ONLY", "symbol": "SOL", "horizon_days": 5,
               "model_version": MODEL_VERSION, "probability_outperform_btc": 0.8}
    assert apply_feedback(current, journal, prices, "2025-12-01")["feedback"]["samples"] == 0


def test_jev_review_pins_model_and_requires_human(monkeypatch):
    monkeypatch.setenv("TYPESAFE_API_KEY", "test-key")
    payload = {"model": JEV_MODEL, "answers": {
        "reported_exploit": {"type": "noul", "noul": 0.9},
        "reported_regulatory_action": {"type": "noul", "noul": 0.2},
    }}

    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return payload

    def post(url, **kwargs):
        assert url == "https://api.typesafe.ai/v1/systemone"
        assert kwargs["json"]["model"] == JEV_MODEL
        assert kwargs["timeout"] == 15
        return Response()

    monkeypatch.setattr(requests, "post", post)
    result = review_news_with_jev("A protocol reports an incident.")
    assert result["disposition"] == "HUMAN_REVIEW"
    assert result["validated_for_trading"] is False
    assert result["probabilities"] == {"reported_exploit": 0.9, "reported_regulatory_action": 0.2}
    payload["model"] = "jev-latest"
    with pytest.raises(ValueError, match="model"):
        review_news_with_jev("news")
    payload["model"] = JEV_MODEL
    payload["answers"]["reported_exploit"]["noul"] = float("nan")
    with pytest.raises(ValueError, match="probability"):
        review_news_with_jev("news")
    payload["answers"]["reported_exploit"]["noul"] = 0.9
    payload["answers"]["reported_regulatory_action"]["noul"] = float("nan")
    with pytest.raises(ValueError, match="probability"):
        review_news_with_jev("news")
    del payload["answers"]["reported_exploit"]
    with pytest.raises(ValueError, match="questions"):
        review_news_with_jev("news")


def test_jev_failure_cannot_promote_signal(monkeypatch, tmp_path, prices, capsys):
    import sys
    from altseason import decision_research

    news = tmp_path / "news.txt"
    news.write_text("Research article", encoding="utf-8")
    monkeypatch.setattr(pd, "read_csv", lambda *args: prices)
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    monkeypatch.setattr(sys, "argv", ["decision_research", "prices.csv", "SOL", "--as-of", "2026-02-05",
                                     "--jev-news", str(news)])
    decision_research.main()
    result = json.loads(capsys.readouterr().out)
    assert result["action"] == "ABSTAIN"
    assert result["jev_review"]["status"] == "unavailable"


def test_periodic_run_reviews_history_and_avoids_duplicates(tmp_path, prices):
    all_prices = pd.concat([prices, prices[prices["symbol"] == "SOL"].assign(symbol="ETH"),
                            prices[prices["symbol"] == "SOL"].assign(symbol="AAVE")])
    forecast = {"symbol": "SOL", "feature_date": "2025-06-01T00:00:00+00:00", "horizon_days": 30,
                "model_version": MODEL_VERSION, "probability_outperform_btc": 0.8}
    journal = tmp_path / "forecasts.jsonl"
    journal.write_text(json.dumps({"recorded_at": "2025-06-02T12:00:00+00:00", "forecast": forecast}) + "\n")
    cutoff = pd.Timestamp("2026-02-05", tz="UTC")
    result = run_once(all_prices, cutoff, journal)
    assert result["prior_forecast_review"]["matured_forecasts"] == 1
    sol_30 = next(item for item in result["forecasts"] if item["symbol"] == "SOL" and item.get("horizon_days") == 30)
    assert sol_30["feedback"]["samples"] == 1
    assert sol_30["action"] == "ABSTAIN"
    count = len(journal.read_text().splitlines())
    run_once(all_prices, cutoff, journal)
    assert len(journal.read_text().splitlines()) == count


def test_periodic_fetch_paginates_back_to_oldest_forecast():
    dates = pd.date_range(end="2026-02-04", periods=1200, tz="UTC")
    bars = [[int(date.timestamp() * 1000), "0", "0", "0", "100"] for date in dates]

    class Response:
        def __init__(self, data):
            self.data = data

        def raise_for_status(self):
            pass

        def json(self):
            return self.data

    class Session:
        def __init__(self):
            self.calls = 0

        def get(self, url, params, timeout):
            self.calls += 1
            end = params.get("endTime", bars[-1][0])
            return Response([bar for bar in bars if bar[0] <= end][-1000:])

    session = Session()
    result = fetch_prices(pd.Timestamp("2026-02-05", tz="UTC"), session=session, earliest=dates[0])
    assert session.calls == 8
    assert result.groupby("symbol").size().to_dict() == {"BTC": 1200, "ETH": 1200, "SOL": 1200, "AAVE": 1200}


def test_walk_forward_purges_labels_and_reserves_holdout(prices):
    holdout = pd.Timestamp("2025-10-01", tz="UTC")
    result = walk_forward(prices, "SOL", "2026-02-05", holdout, horizon=5, min_train=30, fold_days=20)
    assert result["status"] == "evaluated"
    for name, period in result["periods"].items():
        assert period["evaluated_count"] > 0
        assert sum(fold["test_count"] for fold in period["folds"] if fold["status"] == "evaluated") == period["evaluated_count"]
        assert set(period["scores"]) == {"model", "base_rate", "momentum"}
        for fold in period["folds"]:
            if fold["status"] == "evaluated":
                assert pd.Timestamp(fold["last_train_label_date"]) < pd.Timestamp(fold["start"])
                if name == "development":
                    assert pd.Timestamp(fold["last_test_label_date"]) < holdout
                else:
                    assert pd.Timestamp(fold["start"]) >= holdout
                assert pd.Timestamp(fold["last_test_label_date"]) < pd.Timestamp("2026-02-05", tz="UTC")


def test_walk_forward_scores_match_explicit_predictions(prices):
    from sklearn.linear_model import LogisticRegression
    from altseason.decision_research import FEATURES, prepare_price_features

    result = walk_forward(prices, "SOL", "2026-02-05", "2025-10-01", horizon=5, min_train=30, fold_days=20)
    fold = next(f for f in result["periods"]["holdout"]["folds"] if f["status"] == "evaluated")
    _, _, _, labeled = prepare_price_features(prices, "SOL", "2026-02-05", 5)
    start, end = pd.Timestamp(fold["start"]), pd.Timestamp(fold["end_exclusive"])
    train = labeled[labeled.index + pd.Timedelta(days=5) < start]
    test = labeled[(labeled.index >= start) & (labeled.index < end)]
    predictions = LogisticRegression(max_iter=1000, random_state=0).fit(
        train[FEATURES], train["label"]).predict_proba(test[FEATURES])[:, 1]
    assert fold["model_brier"] == pytest.approx(np.mean((predictions - test["label"]) ** 2))
    assert fold["baseline_brier"] == pytest.approx(np.mean((train["label"].mean() - test["label"]) ** 2))


def test_walk_forward_excludes_future_and_reports_insufficient_data(prices):
    args = ("SOL", "2025-12-01", "2025-09-01")
    expected = walk_forward(prices, *args, horizon=5, min_train=30)
    changed = prices.copy()
    changed.loc[changed["date"] >= pd.Timestamp("2025-12-01", tz="UTC"), "close"] *= 100
    assert walk_forward(changed, *args, horizon=5, min_train=30) == expected
    short = walk_forward(prices, "SOL", "2025-03-01", "2025-02-15", horizon=30)
    assert short["status"] == "insufficient_data"
    with pytest.raises(ValueError, match="holdout_start"):
        walk_forward(prices, "SOL", "2025-12-01", "2025-12-01")


def test_walk_forward_non_overlapping_scores_use_spaced_dates(prices):
    from sklearn.linear_model import LogisticRegression
    from altseason.decision_research import FEATURES, prepare_price_features

    horizon = 5
    result = walk_forward(prices, "SOL", "2026-02-05", "2025-10-01", horizon=horizon,
                          min_train=30, fold_days=20)
    _, _, _, labeled = prepare_price_features(prices, "SOL", "2026-02-05", horizon)
    period = result["periods"]["holdout"]
    dates, probabilities, outcomes = [], [], []
    for fold in period["folds"]:
        if fold["status"] != "evaluated":
            continue
        start, end = pd.Timestamp(fold["start"]), pd.Timestamp(fold["end_exclusive"])
        train = labeled[labeled.index + pd.Timedelta(days=horizon) < start]
        test = labeled[(labeled.index >= start) & (labeled.index < end)]
        model = LogisticRegression(max_iter=1000, random_state=0).fit(train[FEATURES], train["label"])
        dates.extend(test.index)
        probabilities.extend(model.predict_proba(test[FEATURES])[:, 1])
        outcomes.extend(test["label"])
    selected = []
    for i, date in enumerate(dates):
        if not selected or date > dates[selected[-1]] + pd.Timedelta(days=horizon):
            selected.append(i)
    spaced = period["non_overlapping"]
    assert spaced["count"] == len(selected) < period["evaluated_count"]
    assert spaced["first_feature_date"] == dates[selected[0]].isoformat()
    assert spaced["last_feature_date"] == dates[selected[-1]].isoformat()
    assert spaced["scores"]["model"]["brier"] == pytest.approx(
        np.mean((np.array(probabilities)[selected] - np.array(outcomes)[selected]) ** 2))


def test_walk_forward_reports_single_class_and_cli_json(tmp_path, prices, monkeypatch, capsys):
    from altseason import walk_forward as runner
    import sys

    monotonic = prices.copy()
    dates = monotonic.groupby("symbol").cumcount()
    monotonic["close"] = np.where(monotonic["symbol"] == "SOL", 1.01 ** dates, 1.001 ** dates)
    path = tmp_path / "prices.csv"
    monotonic.to_csv(path, index=False)
    monkeypatch.setattr(sys, "argv", ["walk_forward", str(path), "SOL", "--as-of", "2026-02-05",
                                     "--holdout-start", "2025-10-01", "--horizon", "5"])
    runner.main()
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "insufficient_data"
    assert any(fold["status"] == "single_training_class" for fold in result["periods"]["holdout"]["folds"])