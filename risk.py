"""Position sizing and portfolio limits. Long only, no leverage."""
import numpy as np
import pandas as pd

# Starting assumptions, not optimised values. Change them to fit your own tolerance.
TARGET_VOL = 0.10      # yearly portfolio volatility
MAX_WEIGHT = 0.15      # one asset
MAX_CRYPTO = 0.10      # all crypto together
BRAKES = ((0.15, 0.0), (0.08, 0.5))  # (drawdown, share of normal size)
FEE = 0.001


def frame(prices):
    """Common business-day calendar; Japanese shares converted to dollars."""
    fx = prices.get("JPY=X")  # yen per dollar
    table = {}
    for symbol, close in prices.items():
        if symbol == "JPY=X" or symbol.startswith("^"):
            continue
        if symbol.endswith(".T"):
            if fx is None:
                continue
            close = close / fx.reindex(close.index, method="ffill")
        table[symbol] = close
    table = pd.DataFrame(table).sort_index().ffill(limit=5)
    return table[table.index.dayofweek < 5]


def weights(table, signals, drawdown=0.0):
    """signals: {symbol: 0 or 1}. Returns the share of capital per symbol; the rest is cash."""
    names = [s for s, on in signals.items() if on > 0 and s in table]
    returns = table[names].pct_change(fill_method=None).tail(120).dropna()
    if not names or len(returns) < 60:
        return pd.Series(dtype=float)
    vol = returns.std() * np.sqrt(252)
    w = (1 / vol.replace(0, np.nan)).fillna(0)  # calmer assets get more
    w = (w / w.sum()).clip(upper=MAX_WEIGHT)
    crypto = w.index.str.endswith("-USD")
    if w[crypto].sum() > MAX_CRYPTO:
        w[crypto] *= MAX_CRYPTO / w[crypto].sum()
    # The covariance matrix accounts for assets that move together. Only ever scale down.
    port_vol = float(np.sqrt(w @ (returns.cov() * 252) @ w))
    if port_vol > TARGET_VOL:
        w *= TARGET_VOL / port_vol
    for limit, share in BRAKES:
        if drawdown >= limit:
            return w * share
    return w


def equity_curve(history, table):
    """history: recorded rows (date, symbol, weight). Filled one close late, fees included."""
    if history.empty:
        return pd.Series(dtype=float)
    w = history.assign(weight=history.weight.astype(float), date=pd.to_datetime(history.date))
    w = w.pivot_table(index="date", columns="symbol", values="weight").fillna(0)
    days = table.index[table.index >= w.index.min()]
    held = w.reindex(days, method="ffill").shift(2).fillna(0)
    change = table.reindex(columns=held.columns).pct_change(fill_method=None).reindex(days).fillna(0)
    daily = (held * change).sum(axis=1) - held.diff().abs().sum(axis=1) * FEE
    return (1 + daily).cumprod()


def drawdown_now(equity):
    """Fall from the highest point of the last year, so the brake can release again."""
    if equity.empty:
        return 0.0
    recent = equity.tail(252)
    return float(1 - recent.iloc[-1] / max(recent.max(), 1.0))


def size_by_stop(capital, price, stop, risk_pct=1.0):
    """Units to buy so that hitting the stop loses about risk_pct of capital."""
    if not 0 < stop < price:
        return 0.0
    return min(capital * risk_pct / 100 / (price - stop), capital * MAX_WEIGHT / price)
