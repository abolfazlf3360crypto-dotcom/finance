"""Daily forward test: record signals once, then score them with next-day execution."""
import os
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd
import adaptive
import backtest_engine as engine
import cycle
import newsclass
import risk
import sources
from market_data import indicators, load_bars, load_close, load_news
from settings_tools import load_watchlist

DIR = Path(__file__).resolve().parent / "journal"
SIGNALS, NEWS, REPORT = DIR / "signals.csv", DIR / "news.csv", DIR / "report.md"
SCORES = DIR / "scores.csv"
EXTRA = ["SPY", "^N225", "BTC-USD", "ETH-USD", "GC=F"]
METHODS = ["buy_hold", "trend", "rsi", "macd", "technical"]
FEE = 0.001

def completed_bars(symbol):
    bars = load_bars(symbol, "5y")
    if bars.empty:
        return bars
    bars.index = pd.to_datetime(bars.index).tz_localize(None).normalize()
    now = datetime.now(timezone.utc)
    if bars.index[-1].date() >= now.date() and (symbol.endswith("-USD") or now.hour < 22):
        bars = bars.iloc[:-1]
    return bars

def dashboard_signals(symbol, last_bar, today):
    """Record what the dashboard itself shows, plus the adaptive engine's stance."""
    from ui_common import build_context  # the same code path the user sees

    signals, scores = [], []
    base = {"symbol": symbol, "bar": last_bar.date().isoformat(), "recorded": today}
    try:
        context = build_context(symbol, 20)
        comp = context["composite"] if context else None
        if comp and comp["score"] is not None:
            parts = {p["جزء"]: p["امتیاز (۰–۱۰۰)"] for p in comp["parts"]}
            signals.append({**base, "method": "composite", "position": float(comp["score"] >= 62)})
            # A missing part stays empty, so a reweighted score can be told apart later.
            names = {"technical": "فنی", "fundamental": "بنیادی", "news": "اخبار",
                     "macro": "محیط کلان", "relation": "رابطه بازار"}
            scores.append({**base, "score": round(comp["score"], 1), "label": comp["label"],
                           **{key: parts.get(name) for key, name in names.items()},
                           "code": os.environ.get("GITHUB_SHA", "")[:7]})
    except Exception as error:  # noqa: BLE001
        print("composite failed:", symbol, error)
    try:
        close = load_close(symbol, "max").dropna()
        close.index = pd.to_datetime(close.index).tz_localize(None).normalize()
        close = close[close.index <= last_bar]
        if len(close) > 756 + 252:
            target = adaptive.run(close)["target"]
            signals.append({**base, "method": "adaptive", "position": float(target.iloc[-1])})
    except Exception as error:  # noqa: BLE001
        print("adaptive failed:", symbol, error)
    return signals, scores


def append(path, rows, keys):
    old = pd.read_csv(path, dtype=str) if path.exists() else pd.DataFrame()
    both = pd.concat([old, pd.DataFrame(rows, dtype=str)], ignore_index=True)
    if len(both):
        both = both.drop_duplicates(keys, keep="first")
        both.to_csv(path, index=False)
    return both

def score(signals, prices):
    rows = []
    for (symbol, method), group in signals.groupby(["symbol", "method"]):
        close = prices.get(symbol)
        if close is None:
            continue
        pos = pd.Series(group.position.astype(float).values, index=pd.to_datetime(group.bar))
        close = close[close.index >= pos.index.min()]
        held = pos.reindex(close.index).ffill().shift(2).fillna(0)
        change = close.pct_change().fillna(0)
        r = held * change - held.diff().abs().fillna(0) * FEE
        equity = (1 + r).cumprod()
        total = (equity.iloc[-1] - 1) * 100 if len(r) else 0
        hold = (close.iloc[-1] / close.iloc[0] - 1) * 100 if len(close) else 0
        dd = (equity / equity.cummax().clip(lower=1) - 1).min() * 100 if len(r) else 0
        trades, days = int((held.diff() > 0).sum()), len(close)
        ok = days >= 120 and trades >= 10 and total > max(hold, 0) and dd > -25
        rows.append({"symbol": symbol, "method": method, "days": days, "trades": trades,
                     "return_%": round(total, 1), "buy_hold_%": round(hold, 1),
                     "max_dd_%": round(dd, 1), "status": "candidate" if ok else "unproven"})
    return pd.DataFrame(rows)

def news_impact(news, prices, horizon=5):
    """Move against the market after each labelled event, and how often the label was right."""
    news = news.reindex(columns=["symbol", "seen", "category", "direction", "relevant", "classifier"])
    news = news.fillna({"direction": 0, "relevant": 1, "classifier": "old"}).astype({"direction": float, "relevant": float})
    rows = []
    for item in news[news.relevant == 1].drop_duplicates(["symbol", "seen", "category", "direction"]).itertuples():
        bench = "^N225" if item.symbol.endswith(".T") else "SPY"
        close, market = prices.get(item.symbol), prices.get(bench)
        if close is None or market is None or item.symbol == bench:
            continue
        after = close[close.index > pd.Timestamp(item.seen)]
        if len(after) <= horizon:
            continue
        base = market.reindex([after.index[0], after.index[horizon]], method="ffill")
        move = (after.iloc[horizon] / after.iloc[0] - 1 - (base.iloc[1] / base.iloc[0] - 1)) * 100
        hit = float(move * item.direction > 0) * 100 if item.direction else float("nan")
        rows.append({"category": item.category, "classifier": item.classifier,
                     "direction": int(item.direction), "move": move, "hit": hit})
    if not rows:
        return pd.DataFrame()
    grouped = pd.DataFrame(rows).groupby(["classifier", "category", "direction"])
    return grouped.agg(cases=("move", "count"), average=("move", "mean"),
                       typical_size=("move", lambda s: s.abs().median()), hit_rate=("hit", "mean")).round(2)


def record_portfolio(signals, prices, today):
    """Size the day's signals and record the result; returns a short summary."""
    path = DIR / "portfolio.csv"
    try:
        fx = completed_bars("JPY=X")
        if len(fx):
            prices = {**prices, "JPY=X": fx["Close" if "Close" in fx else "close"].astype(float)}
    except Exception as error:  # noqa: BLE001 - Japanese shares are then left out
        print("yen rate failed:", error)
    table = risk.frame(prices)
    old = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=["date", "method", "symbol", "weight"])
    rows, lines = [], []
    for method in ("composite", "adaptive"):
        wanted = {x["symbol"]: x["position"] for x in signals if x["method"] == method}
        if not wanted:
            continue
        equity = risk.equity_curve(old[old.method == method], table)
        fall = risk.drawdown_now(equity)
        w = risk.weights(table, wanted, fall)
        # Every signalled symbol gets a row, so a move to zero is recorded too.
        rows += [{"date": today, "method": method, "symbol": k, "weight": round(float(w.get(k, 0)), 4)}
                 for k in wanted if k in table]
        total = (equity.iloc[-1] - 1) * 100 if len(equity) else 0.0
        lines.append(f"{method}: invested {w.sum():.0%}, return {total:.1f}%, drawdown {fall:.1%}")
    append(path, rows, ["date", "method", "symbol"])
    return "\n".join(lines)


def main():
    DIR.mkdir(exist_ok=True)
    today = datetime.now(timezone.utc).date().isoformat()
    prices, signals, headlines, scores = {}, [], [], []
    for symbol in dict.fromkeys(list(load_watchlist()) + EXTRA):
        try:
            bars = completed_bars(symbol)
            if len(bars) < 260:
                print("skipped (not enough data):", symbol)
                continue
            close = prices[symbol] = bars["Close" if "Close" in bars else "close"].astype(float)
            frame = indicators(close, bars)
            for method in METHODS:
                signals.append({"symbol": symbol, "method": method,
                    "bar": close.index[-1].date().isoformat(),
                    "position": float(engine.method_positions(method, frame).iloc[-1]),
                    "recorded": today})
            extra, scored = dashboard_signals(symbol, close.index[-1], today)
            signals += extra
            scores += scored
            for item in load_news(symbol):
                title = item.get("title", "")
                headlines.append({"symbol": symbol, "title": title, "seen": today})
        except Exception as error:
            print("failed:", symbol, error)
    if not prices:
        raise SystemExit("No price data; nothing recorded.")
    all_signals = append(SIGNALS, signals, ["symbol", "method", "bar"])
    append(SCORES, scores, ["symbol", "bar"])
    # Label only headlines never recorded before: old rows are not relabelled with hindsight.
    known = set()
    if NEWS.exists():
        known = set(map(tuple, pd.read_csv(NEWS, dtype=str)[["symbol", "title"]].values))
    fresh = {(h["symbol"], h["title"]): h for h in headlines if h["title"]}
    headlines = newsclass.classify([h for k, h in fresh.items() if k not in known])
    all_news = append(NEWS, headlines, ["symbol", "title"])
    append(DIR / "sources.csv", sources.collect(today), ["seen", "name"])
    try:
        _, stage, _ = cycle.current(load_close)
        append(DIR / "cycle.csv", [{"month": stage.index[-1].date().isoformat(), "stage": int(stage.iloc[-1]),
                                    "recorded": today}], ["month"])
    except Exception as error:  # noqa: BLE001
        print("cycle failed:", error)
    result = score(all_signals, prices)
    result.to_csv(DIR / "results.csv", index=False)
    impact = news_impact(all_news, prices) if len(all_news) else pd.DataFrame()
    report = f"# Forward test, {today}\n\n```\n{result.to_string(index=False)}\n```\n"
    if len(impact):
        report += f"\n## News: 5-day move vs market\n\n```\n{impact.to_string()}\n```\n"
    portfolio = record_portfolio(signals, prices, today)
    report += f"\n## Risk-managed portfolios\n\n```\n{portfolio}\n```\n"
    REPORT.write_text(report, encoding="utf-8")
    print(report)

if __name__ == "__main__":
    main()
