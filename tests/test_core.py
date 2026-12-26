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
