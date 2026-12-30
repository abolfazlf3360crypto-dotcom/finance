import numpy as np
import pandas as pd
import adaptive
import backtest_engine as engine
import recorder
from market_data import indicators

CLOSE = pd.Series(100 * np.exp(np.cumsum(np.random.default_rng(1).normal(0, 0.01, 1600))),
                  index=pd.bdate_range("2018-01-01", periods=1600))

def test_adaptive_never_sees_the_future():
    short = adaptive.run(CLOSE.iloc[:1300])["target"]
    assert adaptive.run(CLOSE)["target"].loc[short.index].equals(short)

def test_full_method_ignores_todays_fair_value():
    frame = indicators(CLOSE)
    low = engine.method_positions("full", frame, fair_value=1.0)
    assert low.equals(engine.method_positions("full", frame, fair_value=1e9))

def test_journal_is_never_rewritten(tmp_path):
    path = tmp_path / "j.csv"
    recorder.append(path, [{"k": "a", "v": "1"}], ["k"])
    assert recorder.append(path, [{"k": "a", "v": "2"}], ["k"]).v.tolist() == ["1"]


def test_adaptive_decides_on_the_newest_bar():
    full = adaptive.run(CLOSE)["target"]
    for end in (1260, 1261):  # on and just after a rebalance boundary
        last = adaptive.run(CLOSE.iloc[:end])["target"]
        assert last.iloc[-1] == full.loc[last.index[-1]]


def test_dashboard_score_and_adaptive_are_recorded(monkeypatch):
    import ui_common

    comp = {"score": 70.0, "label": "مثبت", "parts": [{"جزء": "فنی", "امتیاز (۰–۱۰۰)": 75.0}]}
    monkeypatch.setattr(ui_common, "build_context", lambda s, h: {"composite": comp})
    monkeypatch.setattr(recorder, "load_close", lambda s, p: CLOSE.copy())
    signals, scores = recorder.dashboard_signals("X", CLOSE.index[-1], "2026-01-01")
    assert [s["method"] for s in signals] == ["composite", "adaptive"]
    assert scores[0]["technical"] == 75.0 and scores[0]["news"] is None


def test_news_labels_are_validated(monkeypatch):
    import newsclass

    items = [{"symbol": "X", "title": "Analyst upgrades X"}, {"symbol": "X", "title": "Accurate weather"}]
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    assert [x["category"] for x in newsclass.classify(items)] == ["analyst", "other"]
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    monkeypatch.setattr(newsclass, "ask_model", lambda batch, key: [
        {"i": 0, "category": "deal", "direction": 1, "strength": 2, "relevant": 1},
        {"i": 1, "category": "buy now", "direction": 9, "strength": 1, "relevant": 1}])
    first, second = newsclass.classify(items)
    assert first["category"] == "deal" and second["classifier"] == "rules"


def test_risk_limits_and_brake():
    import risk

    names = ["A", "B", "C", "BTC-USD"]
    moves = np.random.default_rng(5).normal(0, 0.02, (200, 4))
    table = pd.DataFrame(100 * np.exp(moves.cumsum(axis=0)), columns=names, index=pd.bdate_range("2025-01-01", periods=200))
    w = risk.weights(table, dict.fromkeys(names, 1))
    assert w.max() <= risk.MAX_WEIGHT + 1e-9 and w["BTC-USD"] <= risk.MAX_CRYPTO + 1e-9 and w.sum() <= 1
    assert risk.weights(table, dict.fromkeys(names, 1), drawdown=0.2).sum() == 0
    assert risk.size_by_stop(10000, 100, 110) == 0
