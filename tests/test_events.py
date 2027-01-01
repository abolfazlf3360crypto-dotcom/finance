import pandas as pd

import events


def test_events_file_is_complete():
    for item in events.load().values():
        assert item["chain"] and item["keywords"] and item["facts"]
        assert all(-3 <= v <= 3 for v in item["impact"].values())


def test_reaction_and_exposure():
    close = pd.Series([100.0, 90.0], index=pd.to_datetime(["2026-12-24", "2026-12-28"]))
    assert round(events.reaction(close, "2026-12-28"), 1) == -10.0
    assert events.exposure({"A": -2}, {"A": 0.5, "B": 0.1}) == (-1.0, ["B"])
