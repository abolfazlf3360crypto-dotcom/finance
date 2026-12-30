"""Money math, scores and data loading, checked against values worked out by hand."""
from datetime import datetime, timezone

import pandas as pd
import pytest

import backtest_engine as engine
import intelligence
import market_data
import recorder
import risk
import sources

DAYS = pd.bdate_range("2026-01-05", periods=5)
CLOSE = pd.Series([100.0, 110, 121, 121, 133.1], index=DAYS)


def test_demo_account_fills_next_day_and_charges_fees():
    out = engine.demo_account(CLOSE, pd.Series(1.0, index=DAYS), initial=1000, fee_pct=0.01)
    assert out["equity"].iloc[0] == pytest.approx(1000)
    assert out["equity"].iloc[1] == pytest.approx(1000 * (1 + 0.10 - 0.01))
    assert out["equity"].iloc[-1] == pytest.approx(1000 * 1.09 * 1.10 * 1.0 * 1.10)


def test_forward_score_waits_two_bars():
    signals = pd.DataFrame({"symbol": "X", "method": "m", "bar": [str(DAYS[0].date())], "position": ["1"]})
    row = recorder.score(signals, {"X": CLOSE}).iloc[0]
    expected = (1 + 0.10 - recorder.FEE) * 1.0 * 1.10 - 1  # the first 10% move is not earned
    assert row["return_%"] == pytest.approx(expected * 100, abs=0.05)
    assert row["buy_hold_%"] == pytest.approx(33.1) and row["status"] == "unproven"


def test_portfolio_return_and_drawdown():
    history = pd.DataFrame({"date": [str(DAYS[0].date())], "symbol": ["X"], "weight": [0.5]})
    equity = risk.equity_curve(history, CLOSE.to_frame("X"))
    assert equity.iloc[-1] == pytest.approx((1.05 - 0.5 * risk.FEE) * 1.05)  # two 5% days, one fee
    assert risk.drawdown_now(pd.Series([1.0, 1.2, 0.9])) == pytest.approx(0.25)


def test_composite_score_reweights_missing_parts():
    assert intelligence.composite_score(None, None, None, None)["score"] is None
    only = intelligence.composite_score(80, None, None, None)
    assert only["score"] == 80 and only["label"] == "مثبت"
    assert intelligence.composite_score(None, None, -1, 100)["score"] == 0


def test_prices_are_loaded_as_dates_without_gaps(monkeypatch):
    index = pd.date_range("2026-01-05 00:00", periods=3, tz="Asia/Tokyo")
    history = pd.DataFrame({"Close": [1.0, None, 3.0]}, index=index)
    monkeypatch.setattr(market_data.yf, "Ticker",
                        lambda s: type("T", (), {"history": lambda self, **k: history})())
    bars = market_data.load_bars.__wrapped__("7203.T")
    assert bars.Close.tolist() == [1.0, 3.0] and bars.index.tz is None


@pytest.mark.parametrize("symbol,hour,kept", [("AAPL", 12, 1), ("AAPL", 23, 2), ("BTC-USD", 23, 1)])
def test_unfinished_candle_is_dropped(monkeypatch, symbol, hour, kept):
    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2026, 1, 6, hour, tzinfo=timezone.utc)

    bars = pd.DataFrame({"Close": [1.0, 2.0]}, index=DAYS[:2])
    monkeypatch.setattr(recorder, "datetime", Clock)
    monkeypatch.setattr(recorder, "load_bars", lambda s, p: bars.copy())
    assert len(recorder.completed_bars(symbol)) == kept


def test_cot_is_net_share_of_open_interest(monkeypatch):
    row = {"noncomm_positions_long_all": "60", "noncomm_positions_short_all": "20",
           "open_interest_all": "200", "report_date_as_yyyy_mm_dd": "2026-01-06T00:00:00"}
    monkeypatch.setattr(sources, "_json", lambda url: [row])
    assert sources.cot("088691") == ("2026-01-06", 20.0)


def test_one_broken_source_does_not_stop_the_rest(monkeypatch):
    def broken(code):
        raise OSError("down")

    monkeypatch.delenv("SEC_CONTACT", raising=False)
    monkeypatch.setattr(sources, "cot", broken)
    monkeypatch.setattr(sources, "nfci", lambda: ("2026-01-02", -0.5))
    monkeypatch.setattr(sources, "funding", lambda coin: ("", 0.01))
    assert [r["name"] for r in sources.collect("2026-01-06")] == ["nfci", "funding_%_BTC", "funding_%_ETH"]
