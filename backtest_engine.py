"""Demo-account backtesting.

Every method turns a price frame into a target weight per day (0 = cash,
1 = fully invested). A signal made at the close of day t earns the return of
day t+1. A virtual account starts with a fixed capital and pays a fee on every
change of weight, so each method and the whole system can be compared against
buy-and-hold on the same data.
"""

from __future__ import annotations


import numpy as np
import pandas as pd

METHOD_LABELS = {
    "buy_hold": "خرید و نگهداری",
    "trend": "روند میانگین‌ها",
    "rsi": "آر‌اس‌ی",
    "macd": "مکدی",
    "technical": "ترکیب فنی",
    "analog": "پیش‌بینی آنالوگ",
    "full": "سیستم کامل",
}
TRADE_COLUMNS = [
    "نماد",
    "تاریخ خرید",
    "تاریخ فروش",
    "قیمت خرید",
    "قیمت فروش",
    "روزهای نگهداری",
    "بازده ٪",
    "وضعیت",
]


def _state_machine(entries: pd.Series, exits: pd.Series) -> pd.Series:
    """Hold 1 after an entry until an exit arrives; start and end flat."""
    state = 0.0
    out: list[float] = []
    for enter, leave in zip(entries.fillna(False).astype(bool), exits.fillna(False).astype(bool)):
        if state <= 0 and enter:
            state = 1.0
        elif state > 0 and leave:
            state = 0.0
        out.append(state)
    return pd.Series(out, index=entries.index, dtype="float64")


def tech_score(frame: pd.DataFrame) -> pd.Series:
    """Number of true technical conditions (0-4) on each day."""
    score = (
        (frame["close"] > frame["sma200"]).astype(float)
        + (frame["sma50"] > frame["sma200"]).astype(float)
        + (frame["macd_hist"] > 0).astype(float)
        + (frame["rsi"] < 70).astype(float)
    )
    return score.fillna(0.0)


def analog_positions(
    frame: pd.DataFrame,
    horizon: int = 60,
    neighbors: int = 60,
    step: int = 5,
    threshold: float = 0.6,
) -> pd.Series:
    """Walk-forward analog forecast: invest when most similar past setups rose.

    On every `step`-th day the nearest past days (gap to the 200-day mean, RSI
    and 60-day momentum) are found using only days whose outcome was already
    known at that point. The share of those past days with a positive move
    over the next `horizon` days decides the position for the next days.
    """
    close = frame["close"].astype(float)
    scaled = pd.DataFrame(
        {
            "gap": (close / frame["sma200"] - 1) / 0.10,
            "rsi": (frame["rsi"] / 100 - 0.5) / 0.15,
            "momentum": (close / close.shift(60) - 1) / 0.20,
        }
    ).dropna()
    if len(scaled) < 150 + horizon:
        return pd.Series(0.0, index=frame.index)
    positions = frame.index.get_indexer(scaled.index)
    values = close.to_numpy()
    features = scaled.to_numpy()
    probs = np.full(len(scaled), np.nan)
    for i in range(0, len(scaled), step):
        last_known = positions[i] - horizon
        candidates = np.flatnonzero(positions <= last_known)
        if len(candidates) < 30:
            continue
        distance = np.sqrt(((features[candidates] - features[i]) ** 2).sum(axis=1))
        k = min(neighbors, len(candidates))
        nearest = candidates[np.argpartition(distance, k - 1)[:k]]
        forward = values[positions[nearest] + horizon] / values[positions[nearest]] - 1
        probs[i] = float((forward > 0).mean())
    probability = pd.Series(probs, index=scaled.index).ffill()
    held = (probability >= threshold).astype(float).ffill()
    return held.reindex(frame.index).ffill().fillna(0.0)


def method_positions(
    name: str,
    frame: pd.DataFrame,
    *,
    macro_risk: pd.Series | None = None,
    fair_value: float | None = None,
) -> pd.Series:
    """Target weight series for one built-in method."""
    # A current fair-value estimate is not point-in-time data for historical bars.
    fair_value = None
    close = frame["close"]
    if name == "buy_hold":
        return pd.Series(1.0, index=frame.index)
    if name == "trend":
        return ((close > frame["sma200"]) & (frame["sma50"] > frame["sma200"])).astype(float)
    if name == "rsi":
        return _state_machine(frame["rsi"] < 30, frame["rsi"] > 70)
    if name == "macd":
        return _state_machine(frame["macd_hist"] > 0, frame["macd_hist"] < 0)
    if name == "technical":
        score = tech_score(frame)
        return _state_machine(score >= 3, score <= 1)
    if name == "analog":
        return analog_positions(frame)
    if name == "full":
        score = tech_score(frame)
        entry = score >= 3
        leave = score <= 1
        if macro_risk is not None and len(macro_risk):
            risk = macro_risk.reindex(frame.index).ffill()
            entry = entry & (risk < 55)
            leave = leave | (risk >= 70)
        if fair_value:
            entry = entry & (close <= fair_value * 0.95)
            leave = leave | (close >= fair_value * 1.20)
        return _state_machine(entry, leave)
    raise KeyError(name)


def _trades(close: pd.Series, weight: pd.Series, fee_pct: float) -> pd.DataFrame:
    """Round trips of the effective weight series, net of fees on both legs."""
    rows: list[dict] = []
    entry_date = None
    entry_price = 0.0
    for moment, value in weight.items():
        price = float(close.loc[moment])
        if entry_date is None and value > 0:
            entry_date, entry_price = moment, price
        elif entry_date is not None and value <= 0:
            net = (price / entry_price - 1 - 2 * fee_pct) * 100
            rows.append(
                {
                    "تاریخ خرید": entry_date.strftime("%Y-%m-%d"),
                    "تاریخ فروش": moment.strftime("%Y-%m-%d"),
                    "قیمت خرید": round(entry_price, 2),
                    "قیمت فروش": round(price, 2),
                    "روزهای نگهداری": int((moment - entry_date).days),
                    "بازده ٪": round(net, 1),
                    "وضعیت": "بسته",
                }
            )
            entry_date = None
    if entry_date is not None:
        last_date = close.index[-1]
        price = float(close.iloc[-1])
        net = (price / entry_price - 1 - 2 * fee_pct) * 100
        rows.append(
            {
                "تاریخ خرید": entry_date.strftime("%Y-%m-%d"),
                "تاریخ فروش": "—",
                "قیمت خرید": round(entry_price, 2),
                "قیمت فروش": round(price, 2),
                "روزهای نگهداری": int((last_date - entry_date).days),
                "بازده ٪": round(net, 1),
                "وضعیت": "باز",
            }
        )
    if not rows:
        return pd.DataFrame(columns=[column for column in TRADE_COLUMNS if column != "نماد"])
    return pd.DataFrame(rows)


def equity_stats(
    equity: pd.Series, initial: float, exposure: float, trades: pd.DataFrame
) -> dict:
    """Summary numbers of one equity curve and its trades."""
    final = float(equity.iloc[-1])
    total = final / initial - 1
    days = max((equity.index[-1] - equity.index[0]).days, 1)
    years = days / 365.25
    cagr = (final / initial) ** (1 / years) - 1 if final > 0 else -1.0
    daily = equity.pct_change().dropna()
    deviation = float(daily.std()) if len(daily) > 1 else 0.0
    sharpe = float(daily.mean()) / deviation * np.sqrt(252) if deviation > 0 else None
    drawdown = float((equity / equity.cummax() - 1).min())
    wins = None
    trade_mean = best_trade = worst_trade = profit_factor = hold_days = None
    if trades is not None and len(trades):
        returns = trades["بازده ٪"].astype(float)
        wins = float((returns > 0).mean()) * 100
        trade_mean = float(returns.mean())
        best_trade = float(returns.max())
        worst_trade = float(returns.min())
        gains = float(returns[returns > 0].sum())
        losses = float(-returns[returns < 0].sum())
        profit_factor = None if losses <= 0 else round(gains / losses, 2)
        hold_days = float(trades["روزهای نگهداری"].astype(float).mean())
    return {
        "ارزش نهایی": round(final, 0),
        "بازده کل ٪": round(total * 100, 1),
        "بازده سالانه ٪": round(cagr * 100, 1),
        "بیشترین افت ٪": round(drawdown * 100, 1),
        "نوسان ٪": round(deviation * np.sqrt(252) * 100, 1),
        "شارپ": None if sharpe is None else round(sharpe, 2),
        "معاملات": int(len(trades)) if trades is not None else 0,
        "نرخ برد ٪": None if wins is None else round(wins, 1),
        "ضریب سود": profit_factor,
        "میانگین بازده معامله ٪": None if trade_mean is None else round(trade_mean, 2),
        "بهترین معامله ٪": None if best_trade is None else round(best_trade, 1),
        "بدترین معامله ٪": None if worst_trade is None else round(worst_trade, 1),
        "میانگین روزهای نگهداری": None if hold_days is None else round(hold_days, 0),
        "روزهای در بازار ٪": round(float(exposure) * 100, 1),
    }


def annual_returns(equity: pd.Series) -> pd.Series:
    """Percent return of each calendar year of an equity curve."""
    if equity is None or not len(equity):
        return pd.Series(dtype="float64")
    equity = equity.astype(float).dropna()
    if equity.empty:
        return pd.Series(dtype="float64")
    year_end = equity.groupby(equity.index.year).last()
    start = year_end.shift(1).fillna(float(equity.iloc[0]))
    out = (year_end / start - 1) * 100
    out.index.name = "سال"
    return out.round(1)


def drawdown_series(equity: pd.Series) -> pd.Series:
    """Share (as a fraction) below the previous peak on each day."""
    if equity is None or not len(equity):
        return pd.Series(dtype="float64")
    equity = equity.astype(float)
    return equity / equity.cummax() - 1


def demo_account(
    close: pd.Series, position: pd.Series, initial: float = 100_000.0, fee_pct: float = 0.001
) -> dict:
    """Simulate one virtual account on one symbol for a target weight series."""
    close = close.astype(float).dropna()
    pos = position.reindex(close.index).astype(float).clip(0.0, 1.0).fillna(0.0)
    weight = pos.shift(1).fillna(0.0)
    returns = close.pct_change().fillna(0.0)
    turnover = weight.diff().abs()
    if len(turnover):
        turnover.iloc[0] = weight.iloc[0]
    daily = weight * returns - turnover * fee_pct
    equity = initial * (1.0 + daily).cumprod()
    trades = _trades(close, weight, fee_pct)
    stats = equity_stats(equity, initial, float(weight.mean()), trades)
    return {"equity": equity, "trades": trades, "stats": stats, "weight": weight}


def run_portfolio(
    closes: dict[str, pd.Series],
    positions: dict[str, pd.Series],
    initial: float = 100_000.0,
    fee_pct: float = 0.001,
) -> dict:
    """Split the demo capital equally across symbols and sum their accounts."""
    symbols = [symbol for symbol in closes if symbol in positions and len(closes[symbol])]
    if not symbols:
        return {
            "equity": pd.Series(dtype=float),
            "trades": pd.DataFrame(columns=TRADE_COLUMNS),
            "stats": {},
            "per_symbol": {},
        }
    share = initial / len(symbols)
    curves: dict[str, pd.Series] = {}
    exposures: dict[str, pd.Series] = {}
    per_symbol: dict[str, dict] = {}
    trade_frames: list[pd.DataFrame] = []
    for symbol in symbols:
        result = demo_account(closes[symbol], positions[symbol], initial=share, fee_pct=fee_pct)
        curves[symbol] = result["equity"]
        exposures[symbol] = result["weight"]
        per_symbol[symbol] = result["stats"]
        trades = result["trades"]
        if len(trades):
            trades = trades.copy()
            trades.insert(0, "نماد", symbol)
            trade_frames.append(trades)
    combined = pd.concat(curves, axis=1).sort_index()
    exposure = pd.concat(exposures, axis=1).sort_index()
    filled_equity = combined.ffill().fillna(share)
    total = filled_equity.sum(axis=1)
    mean_exposure = exposure.ffill().fillna(0.0).mean(axis=1).mean()
    if trade_frames:
        trades_all = pd.concat(trade_frames, ignore_index=True)[TRADE_COLUMNS]
    else:
        trades_all = pd.DataFrame(columns=TRADE_COLUMNS)
    stats = equity_stats(total, initial, float(mean_exposure), trades_all)
    return {"equity": total, "trades": trades_all, "stats": stats, "per_symbol": per_symbol}


def backtest_methods(
    symbols,
    *,
    years: int | None = None,
    initial: float = 100_000.0,
    fee_pct: float = 0.001,
    use_fair: bool = True,
    methods: list[str] | None = None,
    period: str = "max",
) -> dict:
    """Run the selected methods on a demo account over the chosen symbols.

    `years=None` uses the whole price history. Shared by the backtest panel
    and the AI agent so both show the same numbers.
    """
    from intelligence import fundamental_view, recession_model
    from market_data import indicators, load_bars_many, load_info_many, load_macro, load_many
    from settings_tools import load_plugins, plugin_positions

    symbols = [symbol for symbol in dict.fromkeys(symbols) if symbol]
    problems: list[str] = []
    series_map, load_problems = load_many(symbols, period) if symbols else ({}, [])
    problems.extend(load_problems)
    bars_map = load_bars_many(tuple(symbols), period) if symbols else {}
    macro = load_macro()
    macro_series = macro["series"]
    model = recession_model(
        macro_series.get("T10Y2Y"),
        macro_series.get("T10Y3M"),
        macro_series.get("UNRATE"),
        macro_series.get("ICSA"),
        macro_series.get("BAMLH0A0HYM2"),
    )
    risk_history = model["history"] if model is not None else None
    infos = load_info_many(tuple(symbols)) if symbols else {}
    closes: dict[str, pd.Series] = {}
    frames: dict[str, pd.DataFrame] = {}
    fairs: dict[str, float | None] = {}
    raw_info: dict[str, dict] = {}
    for symbol in symbols:
        close = series_map.get(symbol)
        if close is None:
            continue
        if len(close) < 260:
            problems.append(f"{symbol}: داده‌ی کافی برای بک‌تست نیست.")
            continue
        frame = indicators(close, bars_map.get(symbol))
        if years:
            frame = frame.tail(int(years * 252) + 1)
        closes[symbol] = close.reindex(frame.index)
        frames[symbol] = frame
        info = infos.get(symbol, {})
        raw_info[symbol] = info
        fairs[symbol] = fundamental_view(info)["fair"] if use_fair else None
    plugins = [p for p in load_plugins() if p["signal"] is not None and p["error"] is None]
    labels = dict(METHOD_LABELS)
    available = list(METHOD_LABELS)
    plugin_map: dict[str, dict] = {}
    for plugin in plugins:
        labels[plugin["name"]] = f"کد: {plugin['title']}"
        available.append(plugin["name"])
        plugin_map[plugin["name"]] = plugin
    wanted = [method for method in (methods or available) if method in labels]
    results: dict[str, dict] = {}
    ran: list[str] = []
    for method in wanted:
        if not closes:
            break
        if method not in METHOD_LABELS:
            plugin = plugin_map.get(method)
            if plugin is None:
                continue
            positions_map = {}
            for symbol in closes:
                positions = plugin_positions(plugin["signal"], frames[symbol], raw_info.get(symbol, {}))
                if positions is not None:
                    positions_map[symbol] = positions
        else:
            positions_map = {
                symbol: method_positions(
                    method, frames[symbol], macro_risk=risk_history, fair_value=fairs.get(symbol)
                )
                for symbol in closes
            }
        results[method] = run_portfolio(closes, positions_map, initial=initial, fee_pct=fee_pct)
        ran.append(method)
    return {"labels": labels, "methods": ran, "results": results, "problems": problems, "closes": closes}
