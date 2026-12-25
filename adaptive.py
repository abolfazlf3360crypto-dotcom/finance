"""Walk-forward multi-strategy engine. Every decision uses past data only."""
from __future__ import annotations

import numpy as np
import pandas as pd

from backtest_engine import _state_machine, demo_account
from market_data import indicators

HOLDOUT = 504  # about two years, hidden until asked for
MIN_ROWS = 756 + 252 + HOLDOUT + 252  # about seven years of daily prices

# Small, fixed parameter grids. The first entry is the starting champion.
GRIDS = {
    "trend": [(50, 200), (50, 150), (20, 100)],
    "momentum": [(126,), (63,), (252,)],
    "reversion": [(30, 55), (25, 55), (35, 65)],
    "breakout": [(100, 50), (50, 25)],
}


def positions(name, params, close, rsi):
    if name == "trend":
        fast, slow = (close.rolling(n).mean() for n in params)
        return ((fast > slow) & (close > slow)).astype(float)
    if name == "momentum":
        return (close > close.shift(params[0])).astype(float)
    if name == "reversion":
        return _state_machine(rsi < params[0], rsi > params[1])
    high, low = params
    return _state_machine(close >= close.rolling(high).max(), close <= close.rolling(low).min())


def metrics(r: pd.Series):
    """Annualised Sharpe and max drawdown of daily returns."""
    equity = (1 + r).cumprod()
    std = r.std()
    sharpe = r.mean() / std * np.sqrt(252) if std > 0 else 0.0
    drawdown = min((equity / equity.cummax().clip(lower=1) - 1).min(), 0.0)
    return float(sharpe), float(drawdown)


def regimes(close):
    vol = close.pct_change().rolling(20).std()
    stormy = vol > vol.expanding(252).quantile(0.8)
    up = close > close.rolling(200).mean()
    return pd.Series(np.where(stormy, "پرنوسان", np.where(up, "صعودی", "نزولی")), index=close.index)


def run(close, max_dd=0.25, fee=0.001, train=756, valid=252, step=63, margin=0.2):
    close = close.astype(float).dropna()
    rsi = indicators(close)["rsi"]
    regime = regimes(close)
    change = close.pct_change().fillna(0)
    pos, ret = {}, {}
    for name, grid in GRIDS.items():
        for p in grid:
            s = positions(name, p, close, rsi)
            w = s.shift(1).fillna(0)
            pos[name, p] = s
            ret[name, p] = w * change - w.diff().abs().fillna(0) * fee
    champion = {n: g[0] for n, g in GRIDS.items()}
    previous = {}  # name -> (old params, date index of the switch)
    target = pd.Series(0.0, index=close.index)
    events, health, chosen = [], [], None
    start = train + valid
    for t in range(start, len(close), step):
        day = close.index[t - 1]
        past = slice(t - valid, t)
        health, scores = [], {}
        for name, grid in GRIDS.items():
            current = champion[name]
            # Automatic rollback: the newer version lost to the old one since the switch.
            if name in previous:
                old, since = previous.pop(name)
                new_r, old_r = ret[name, current].iloc[since:t], ret[name, old].iloc[since:t]
                if (1 + new_r).prod() < (1 + old_r).prod():
                    events.append((day, name, str(current), str(old), "بازگشت خودکار"))
                    champion[name] = current = old
            # Challenger is fitted before the validation window, then judged on it.
            best = max(grid, key=lambda p: metrics(ret[name, p].iloc[t - valid - train:t - valid])[0])
            if best != current:
                new_s, new_dd = metrics(ret[name, best].iloc[past])
                old_s, old_dd = metrics(ret[name, current].iloc[past])
                if new_s > old_s + margin and new_dd >= old_dd - 0.02:
                    events.append((day, name, str(current), str(best),
                                   f"شارپ خارج از نمونه {old_s:.2f} به {new_s:.2f}"))
                    previous[name] = (current, t)
                    champion[name] = current = best
            r = ret[name, current].iloc[:t]
            sharpe, dd = metrics(r.iloc[past])
            rolling = (r.rolling(126).mean() / r.rolling(126).std()).replace([np.inf, -np.inf], np.nan)
            decayed = bool(rolling.iloc[-1] < rolling.quantile(0.1))
            same = r[regime.iloc[:t] == regime.iloc[t - 1]]
            bad_regime = len(same) >= 126 and same.mean() < 0
            reasons = [text for bad, text in [
                (decayed, "افت غیرعادی نسبت به سابقه"), (dd < -max_dd, "افت سرمایه بیش از سقف"),
                (bad_regime, "ضعیف در وضعیت فعلی بازار"), (sharpe <= 0, "بازده اخیر منفی یا صفر")] if bad]
            health.append({"استراتژی": name, "پارامتر": str(current), "شارپ یک سال": round(sharpe, 2),
                           "افت ٪": round(dd * 100, 1), "وضعیت": "، ".join(reasons) or "فعال"})
            if not reasons:
                scores[name] = sharpe + dd  # reward risk-adjusted return, penalise drawdown
        pick = max(scores, key=scores.get) if scores else "cash"
        if pick != chosen:
            events.append((day, "انتخاب", str(chosen or "-"), pick, f"وضعیت بازار: {regime.iloc[t - 1]}"))
            chosen = pick
        if pick != "cash":
            # position decided at close t-1 onward is applied from the next day
            target.iloc[t - 1:t - 1 + step] = pos[pick, champion[pick]].iloc[t - 1:t - 1 + step]
    return {
        "target": target.iloc[start - 1:], "close": close.iloc[start - 1:], "health": pd.DataFrame(health),
        "events": pd.DataFrame(events, columns=["تاریخ", "استراتژی", "قبلی", "جدید", "دلیل"]),
        "chosen": chosen,
    }


def report(result, begin=None, end=None, fee=0.001):
    close = result["close"].iloc[begin:end]
    rows, curves = {}, {}
    for label, p in [("موتور تطبیقی", result["target"].iloc[begin:end]),
                     ("خرید و نگهداری", pd.Series(1.0, index=close.index))]:
        out = demo_account(close, p, fee_pct=fee)
        rows[label], curves[label] = out["stats"], out["equity"]
    keys = ["بازده سالانه ٪", "بیشترین افت ٪", "شارپ", "معاملات", "روزهای در بازار ٪"]
    return pd.DataFrame(rows).loc[keys], pd.DataFrame(curves)
