"""Six-stage business cycle read from the trends of bonds, stocks and commodities."""
import pandas as pd

ASSETS = {"bonds": "IEF", "stocks": "SPY", "commodities": "DBC"}
NAMES = {"bonds": "اوراق قرضه", "stocks": "سهام", "commodities": "کالاها"}
# (bonds, stocks, commodities): 1 = rising. Matches the six-stage diagram.
STAGES = {(1, 0, 0): 1, (1, 1, 0): 2, (1, 1, 1): 3, (0, 1, 1): 4, (0, 0, 1): 5, (0, 0, 0): 6}


def monthly(closes, today=None):
    """Month-end prices of completed months only."""
    table = pd.DataFrame(closes).dropna().resample("ME").last().dropna()
    today = pd.Timestamp(today or pd.Timestamp.today()).normalize()
    return table[table.index < today]


def stages(table, window=10):
    """Trend = month-end price above its 10-month average (a common rule, not optimised)."""
    average = table.rolling(window).mean()
    up = (table > average)[average.notna().all(axis=1)].astype(int)
    keys = zip(up.bonds, up.stocks, up.commodities)
    # Two of the eight combinations are not in the diagram: stage 0 (unclear).
    return pd.Series([STAGES.get(k, 0) for k in keys], index=up.index), up


def history(table, stage):
    """What each asset did in the month AFTER a stage was observed."""
    ahead = table.pct_change().shift(-1).reindex(stage.index) * 100
    rows = []
    for number in sorted(stage.unique()):
        part = ahead[stage == number].dropna()
        for asset in ASSETS:
            if len(part):
                rows.append({"مرحله": int(number), "دارایی": NAMES[asset], "تعداد ماه": len(part),
                             "میانگین ماه بعد ٪": round(part[asset].mean(), 2),
                             "درصد ماه‌های مثبت": round((part[asset] > 0).mean() * 100)})
    return pd.DataFrame(rows)


def current(load_close):
    table = monthly({name: load_close(symbol, "max") for name, symbol in ASSETS.items()})
    stage, up = stages(table)
    return table, stage, up
