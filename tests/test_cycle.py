import pandas as pd

import cycle


def test_stage_follows_the_three_trends_and_skips_the_open_month():
    days = pd.date_range("2024-01-01", "2025-06-15")
    up, down = pd.Series(range(len(days)), days) + 1.0, pd.Series(range(len(days), 0, -1), days) * 1.0
    table = cycle.monthly({"bonds": up, "stocks": down, "commodities": down}, today="2025-06-15")
    stage, _ = cycle.stages(table)
    assert stage.iloc[-1] == 1 and table.index[-1] == pd.Timestamp("2025-05-31")
    assert cycle.history(table, stage)["تعداد ماه"].min() > 0
