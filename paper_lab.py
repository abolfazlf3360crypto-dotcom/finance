"""Persistent forward demo-account test.

The test has a fixed start date saved in `paper_account.json`. Every method
runs on its own virtual account from that date forward: the signal of day t is
applied to the price move of day t+1, with fees. As new prices arrive the
accounts grow by themselves, so the record is a real out-of-sample test and
the ranking shows which trading setup is working now.
"""

from __future__ import annotations

import json
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd

import backtest_engine as engine
from intelligence import fundamental_view, recession_model
from market_data import indicators, load_bars_many, load_info_many, load_macro, load_many
from settings_tools import load_plugins, load_watchlist, plugin_positions

APP_DIR = Path(__file__).resolve().parent
STATE_PATH = APP_DIR / "paper_account.json"
METHODS = ("buy_hold", "trend", "rsi", "macd", "technical", "full")
# The first run starts the accounts six months back, so there is an immediate
# record to rank; from then on the same accounts keep moving forward.
LOOKBACK_DAYS = 180
STAT_KEYS = (
    "بازده کل ٪",
    "بازده سالانه ٪",
    "بیشترین افت ٪",
    "شارپ",
    "معاملات",
    "نرخ برد ٪",
    "ضریب سود",
    "روزهای در بازار ٪",
)


def _today() -> str:
    return date.today().isoformat()


def _clean_state(saved: dict | None) -> dict | None:
    if not isinstance(saved, dict):
        return None
    try:
        start = date.fromisoformat(str(saved.get("start")))
    except ValueError:
        return None
    initial = float(saved.get("initial") or 100_000.0)
    fee = float(saved.get("fee_pct") if saved.get("fee_pct") is not None else 0.1)
    log = saved.get("log") if isinstance(saved.get("log"), list) else []
    return {
        "start": start.isoformat(),
        "initial": max(1000.0, min(10_000_000.0, initial)),
        "fee_pct": max(0.0, min(5.0, fee)),
        "created_at": str(saved.get("created_at") or ""),
        "last_run": str(saved.get("last_run") or ""),
        "top_method": saved.get("top_method"),
        "log": log[-120:],
    }


def load_state() -> dict | None:
    try:
        return _clean_state(json.loads(STATE_PATH.read_text(encoding="utf-8")))
    except (OSError, ValueError):
        return None


def save_state(state: dict) -> None:
    STATE_PATH.write_text(json.dumps(state, ensure_ascii=False, indent=1), encoding="utf-8")


def ensure_state() -> dict:
    state = load_state()
    if state is None:
        state = {
            "start": (date.today() - timedelta(days=LOOKBACK_DAYS)).isoformat(),
            "initial": 100_000.0,
            "fee_pct": 0.1,
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "last_run": "",
            "top_method": None,
            "log": [],
        }
        save_state(state)
    return state


def reset(start: str | None = None, initial: float | None = None, fee_pct: float | None = None) -> dict:
    """Start a fresh forward test today."""
    current = ensure_state()
    state = {
        "start": start or _today(),
        "initial": float(initial) if initial is not None else current["initial"],
        "fee_pct": float(fee_pct) if fee_pct is not None else current["fee_pct"],
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "last_run": "",
        "top_method": None,
        "log": [],
    }
    state = _clean_state(state) or state
    save_state(state)
    return state


def _stance(positions: pd.Series) -> tuple[str, str]:
    """Current stance (in market or cash) and the date the stance last changed."""
    clean = positions.reindex(positions.index).fillna(0.0)
    if not len(clean):
        return "—", "—"
    held = clean > 0
    now_held = bool(held.iloc[-1])
    changes = held.ne(held.shift(1)).fillna(False)
    last_change = changes[changes].index[-1] if changes.any() else clean.index[0]
    return ("در بازار" if now_held else "نقد"), last_change.strftime("%Y-%m-%d")


def evaluate(
    start: str,
    symbols: list[str] | None = None,
    initial: float = 100_000.0,
    fee_pct: float = 0.1,
    period: str = "5y",
) -> dict:
    """Run every method on the virtual account from the saved start date."""
    symbols = list(dict.fromkeys(symbols or load_watchlist()))
    problems: list[str] = []
    series_map, load_problems = load_many(symbols, period)
    problems.extend(load_problems)
    bars_map = load_bars_many(tuple(symbols), period)
    macro = load_macro()
    series = macro["series"]
    model = recession_model(
        series.get("T10Y2Y"), series.get("T10Y3M"), series.get("UNRATE"), series.get("ICSA"), series.get("BAMLH0A0HYM2")
    )
    risk_history = model["history"] if model is not None else None
    infos = load_info_many(tuple(symbols))
    closes: dict[str, pd.Series] = {}
    frames: dict[str, pd.DataFrame] = {}
    fairs: dict[str, float | None] = {}
    for symbol in symbols:
        close = series_map.get(symbol)
        if close is None:
            continue
        if len(close.dropna()) < 260:
            problems.append(f"{symbol}: داده‌ی کافی برای حساب دمو نیست.")
            continue
        frame = indicators(close, bars_map.get(symbol))
        closes[symbol] = close.reindex(frame.index)
        frames[symbol] = frame
        fairs[symbol] = fundamental_view(infos.get(symbol, {}))["fair"]
    start_ts = pd.Timestamp(start)
    plugins = [p for p in load_plugins() if p["signal"] is not None and p["error"] is None]
    labels = dict(engine.METHOD_LABELS)
    method_labels = {key: labels.get(key, key) for key in METHODS}
    results: dict[str, dict] = {}
    stances: dict[str, dict[str, tuple[str, str]]] = {}
    effective_start = None
    as_of = None
    for method in METHODS:
        positions_map: dict[str, pd.Series] = {}
        slices_close: dict[str, pd.Series] = {}
        slices_pos: dict[str, pd.Series] = {}
        for symbol in closes:
            close = closes[symbol]
            positions = engine.method_positions(
                method, frames[symbol], macro_risk=risk_history, fair_value=fairs.get(symbol)
            )
            positions = positions.reindex(close.index).fillna(0.0)
            cut = int(close.index.searchsorted(start_ts))
            if cut >= len(close):
                continue
            warm = max(cut - 1, 0)
            slices_close[symbol] = close.iloc[warm:]
            slices_pos[symbol] = positions.iloc[warm:]
            first_date = close.index[cut]
            if effective_start is None or first_date < effective_start:
                effective_start = first_date
            if as_of is None or close.index[-1] > as_of:
                as_of = close.index[-1]
            positions_map[symbol] = positions
        if not slices_close:
            continue
        account = engine.run_portfolio(
            slices_close, slices_pos, initial=float(initial), fee_pct=float(fee_pct) / 100
        )
        results[method] = account
        stances[method] = {symbol: _stance(pos) for symbol, pos in positions_map.items()}
    for plugin in plugins:
        positions_map = {}
        slices_close = {}
        slices_pos = {}
        for symbol in closes:
            close = closes[symbol]
            positions = plugin_positions(plugin["signal"], frames[symbol], infos.get(symbol, {}))
            if positions is None:
                continue
            positions = positions.reindex(close.index).fillna(0.0)
            cut = int(close.index.searchsorted(start_ts))
            if cut >= len(close):
                continue
            warm = max(cut - 1, 0)
            slices_close[symbol] = close.iloc[warm:]
            slices_pos[symbol] = positions.iloc[warm:]
            positions_map[symbol] = positions
        if not slices_close:
            continue
        name = plugin["name"]
        labels[name] = f"کد: {plugin['title']}"
        method_labels[name] = labels[name]
        results[name] = engine.run_portfolio(
            slices_close, slices_pos, initial=float(initial), fee_pct=float(fee_pct) / 100
        )
        stances[name] = {symbol: _stance(pos) for symbol, pos in positions_map.items()}
    days = 0
    if effective_start is not None and as_of is not None:
        days = int(max(0, len(pd.bdate_range(effective_start, as_of))))
    return {
        "start": start,
        "effective_start": effective_start,
        "as_of": as_of,
        "days": days,
        "initial": float(initial),
        "fee_pct": float(fee_pct),
        "labels": method_labels,
        "methods": results,
        "stances": stances,
        "symbols": [symbol for symbol in closes],
        "problems": problems,
    }


def tables(data: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Method ranking and the method x symbol setup table."""
    ranking_rows: list[dict] = []
    setup_rows: list[dict] = []
    for method, account in data["methods"].items():
        stats = account.get("stats") or {}
        label = data["labels"].get(method, method)
        score = stats.get("شارپ")
        ranking_rows.append({"روش": label, **{key: stats.get(key) for key in STAT_KEYS}, "امتیاز": score})
        for symbol, sym_stats in (account.get("per_symbol") or {}).items():
            stance, entry = data["stances"].get(method, {}).get(symbol, ("—", "—"))
            setup_rows.append(
                {
                    "روش": label,
                    "نماد": symbol,
                    "وضعیت فعلی": stance,
                    "تاریخ تغییر وضعیت": entry,
                    **{key: sym_stats.get(key) for key in ("بازده کل ٪", "بازده سالانه ٪", "بیشترین افت ٪", "شارپ", "معاملات", "نرخ برد ٪")},
                }
            )
    ranking = pd.DataFrame(ranking_rows)
    if len(ranking):
        ranking = ranking.sort_values(["امتیاز", "بازده کل ٪"], ascending=False, na_position="last").reset_index(drop=True)
    setups = pd.DataFrame(setup_rows)
    if len(setups):
        setups = setups.sort_values(["شارپ", "بازده کل ٪"], ascending=False, na_position="last").reset_index(drop=True)
    return ranking, setups


def recommend(data: dict) -> dict | None:
    """Pick the current leading method and the best symbol setup for it."""
    ranking, setups = tables(data)
    if ranking.empty:
        return None
    top = ranking.iloc[0]
    method_label = top["روش"]
    best_method = next((key for key, label in data["labels"].items() if label == method_label), None)
    provisional = data["days"] < 20
    symbol = "سبد نمادها"
    symbol_text = "سهم مساوی از همه‌ی نمادهای فهرست"
    if best_method and len(setups):
        mine = setups[setups["روش"] == method_label]
        if len(mine):
            best_row = mine.iloc[0]
            symbol = str(best_row["نماد"])
            symbol_text = f"{best_row['نماد']} با وضعیت «{best_row['وضعیت فعلی']}»"
    reason = (
        f"روش «{method_label}» با شارپ {top['امتیاز']} و بازده {top['بازده کل ٪']:+.1f}٪"
        f" از تاریخ {data['start']} در صدر است." if pd.notna(top["امتیاز"]) and pd.notna(top["بازده کل ٪"])
        else f"روش «{method_label}» فعلاً بهترین نتیجه را دارد."
    )
    if provisional:
        reason += " دوره‌ی آزمون کوتاه است (کمتر از ۲۰ روز کاری)؛ این انتخاب مقدماتی است."
    return {
        "method": best_method,
        "method_label": method_label,
        "symbol": symbol,
        "symbol_text": symbol_text,
        "symbol_advice": symbol_text,
        "score": None if pd.isna(top["امتیاز"]) else float(top["امتیاز"]),
        "return_pct": None if pd.isna(top["بازده کل ٪"]) else float(top["بازده کل ٪"]),
        "days": data["days"],
        "provisional": provisional,
        "reason": reason,
    }


def update(symbols: list[str] | None = None) -> dict:
    """Run the forward test and save the daily selection log."""
    state = ensure_state()
    data = evaluate(
        state["start"],
        symbols=symbols or load_watchlist(),
        initial=state["initial"],
        fee_pct=state["fee_pct"],
    )
    pick = recommend(data)
    state["last_run"] = datetime.now().isoformat(timespec="seconds")
    if pick is not None:
        state["top_method"] = pick["method_label"]
        today = _today()
        entry = {
            "تاریخ": today,
            "روش_برتر": pick["method_label"],
            "شارپ": pick["score"],
            "بازده_٪": pick["return_pct"],
            "روزها": pick["days"],
        }
        log = [row for row in state["log"] if row.get("تاریخ") != today]
        log.append(entry)
        state["log"] = log[-120:]
    save_state(state)
    return {"state": state, "data": data, "recommendation": pick}


def summary(symbols: list[str] | None = None) -> dict:
    """Short JSON-safe report for the AI agent."""
    outcome = update(symbols)
    data = outcome["data"]
    ranking, setups = tables(data)
    status = (
        "فعال؛ حساب‌ها از اولین روز معاملاتی بعد از تاریخ شروع تا آخرین داده جلو رفته‌اند."
        if data["methods"]
        else "هنوز روز معاملاتی بعد از تاریخ شروع نرسیده است؛ فردا یا روز کاری بعد خودکار شروع می‌شود."
    )
    return {
        "وضعیت_آزمون": status,
        "تاریخ_شروع_آزمون": data["start"],
        "شروع_واقعی": None if data["effective_start"] is None else data["effective_start"].strftime("%Y-%m-%d"),
        "آخرین_داده": None if data["as_of"] is None else data["as_of"].strftime("%Y-%m-%d"),
        "روزهای_آزمون": data["days"],
        "سرمایه_اولیه": data["initial"],
        "کارمزد_هر_معامله_٪": data["fee_pct"],
        "رتبه_روش‌ها": ranking.round(2).to_dict("records"),
        "بهترین_ستاپ‌ها": setups.head(8).round(2).to_dict("records"),
        "پیشنهاد_فعلی": outcome["recommendation"],
        "مشکلات": data["problems"],
    }
