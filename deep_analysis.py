"""Deep analysis: intermarket links, event effects and valuation context.

The market is one connected system. This module measures how the dollar, the
10-year yield, oil, gold, the VIX, the yen and equities move with each other,
what usually happens after a shock in one of them, and how sensitive a symbol
is to each driver. It also compares P/E and other ratios with the bond yield.
"""

from __future__ import annotations

import math

import pandas as pd
import streamlit as st

from intelligence import _number, own_valuation
from market_data import load_close, load_info_many

UNIVERSE = {
    "SPY": "S&P 500",
    "QQQ": "نزدک ۱۰۰",
    "EEM": "بازارهای نوظهور",
    "HYG": "اوراق پرمخاطره",
    "TLT": "اوراق بلندمدت",
    "DX-Y.NYB": "شاخص دلار",
    "JPY=X": "دلار به ین",
    "GC=F": "طلا",
    "CL=F": "نفت",
    "^TNX": "بازده ۱۰ ساله",
    "^VIX": "VIX",
    "BTC-USD": "بیت‌کوین",
    "^N225": "نیکی ۲۲۵",
}
DRIVERS = ("SPY", "DX-Y.NYB", "^TNX", "CL=F", "GC=F", "^VIX", "JPY=X")
TARGETS = ("SPY", "^N225", "EEM", "GC=F", "BTC-USD", "DX-Y.NYB", "JPY=X", "HYG", "TLT")
# label, driver, ">" or "<", threshold (daily move; ^TNX in yield units)
EVENT_RULES = (
    ("دلار قوی (صعود بیش از ۰٫۵٪ در یک روز)", "DX-Y.NYB", ">", 0.005),
    ("دلار ضعیف (نزول بیش از ۰٫۵٪ در یک روز)", "DX-Y.NYB", "<", -0.005),
    ("جهش بازده ۱۰ ساله (بیش از ۰٫۰۵ واحد)", "^TNX", ">", 0.05),
    ("افت بازده ۱۰ ساله (بیش از ۰٫۰۵ واحد)", "^TNX", "<", -0.05),
    ("جهش نفت (بیش از ۲٪ در یک روز)", "CL=F", ">", 0.02),
    ("ترس شدید بازار (VIX بیش از ۸٪ بالاتر)", "^VIX", ">", 0.08),
    ("آرامش بازار (VIX بیش از ۵٪ پایین‌تر)", "^VIX", "<", -0.05),
)
LEAD_PAIRS = (
    ("DX-Y.NYB", "SPY"),
    ("DX-Y.NYB", "EEM"),
    ("DX-Y.NYB", "GC=F"),
    ("^TNX", "QQQ"),
    ("JPY=X", "^N225"),
    ("CL=F", "GC=F"),
    ("^VIX", "SPY"),
    ("HYG", "SPY"),
    ("BTC-USD", "QQQ"),
)


@st.cache_data(ttl=1800, show_spinner=False)
def market_context(period: str = "2y") -> dict:
    """Daily price levels and moves of the intermarket universe."""
    closes: dict[str, pd.Series] = {}
    for symbol in UNIVERSE:
        series = load_close(symbol, period)
        if series is not None and len(series.dropna()) > 30:
            closes[symbol] = series.astype(float)
    levels = pd.DataFrame(closes).sort_index().ffill()
    moves = levels.pct_change()
    if "^TNX" in levels:
        moves["^TNX"] = levels["^TNX"].diff()
    moves = moves.dropna(how="all")
    return {
        "levels": levels,
        "moves": moves,
        "as_of": levels.index[-1] if len(levels) else None,
        "missing": [symbol for symbol in UNIVERSE if symbol not in closes],
    }


def driver_stats(ctx: dict) -> dict[str, dict]:
    """Latest level, one-day and 20-day move and z-score of each driver."""
    levels = ctx["levels"]
    stats: dict[str, dict] = {}
    for symbol in DRIVERS:
        if symbol not in levels:
            continue
        level = levels[symbol].dropna()
        if len(level) < 30:
            continue
        if symbol == "^TNX":
            change20 = level.diff(20)
            change1 = level.diff(1)
            unit = "واحد درصد"
        else:
            change20 = level / level.shift(20) - 1
            change1 = level.pct_change()
            unit = "٪"
        history = change20.dropna().tail(252)
        std = float(history.std()) if len(history) > 5 else 0.0
        mean = float(history.mean()) if len(history) > 5 else 0.0
        now = float(change20.iloc[-1]) if pd.notna(change20.iloc[-1]) else 0.0
        z = (now - mean) / std if std > 0 else 0.0
        stats[symbol] = {
            "symbol": symbol,
            "label": UNIVERSE[symbol],
            "last": float(level.iloc[-1]),
            "change_1d": float(change1.iloc[-1]) if pd.notna(change1.iloc[-1]) else 0.0,
            "change_20d": now,
            "unit": unit,
            "z": float(z),
            "std20": std,
            "mean20": mean,
            "date": level.index[-1],
        }
    return stats


def regime_now(stats: dict[str, dict]) -> dict:
    """Short description of the current risk mood from the drivers."""
    spy = stats.get("SPY")
    vix = stats.get("^VIX")
    dxy = stats.get("DX-Y.NYB")
    tnx = stats.get("^TNX")
    oil = stats.get("CL=F")
    z = spy["z"] if spy else 0.0
    vz = vix["z"] if vix else 0.0
    if z > 0.3 and vz <= 0.3:
        label, color = "ریسک‌پذیر (رشد بازار، نوسان آرام)", "green"
    elif z < -0.3 and vz > 0.3:
        label, color = "ریسک‌گریز (فشار فروش، نوسان بالا)", "red"
    elif vz > 0.8:
        label, color = "پرتنش (نوسان بالا)", "orange"
    else:
        label, color = "مختلط", "gray"
    lines: list[str] = []
    if dxy:
        direction = "قوی‌تر شده" if dxy["change_20d"] > 0 else "ضعیف‌تر شده"
        lines.append(
            f"شاخص دلار در ۲۰ روز اخیر {dxy['change_20d'] * 100:+.1f}٪ {direction} است؛"
            " دلار قوی‌تر معمولاً روی بازارهای نوظهور، طلا و شرکت‌های صادرات‌محور فشار می‌گذارد."
        )
    if tnx:
        direction = "بالاتر" if tnx["change_20d"] > 0 else "پایین‌تر"
        lines.append(
            f"بازده اوراق ۱۰ ساله آمریکا {tnx['last']:.2f}٪ و در ۲۰ روز اخیر"
            f" {tnx['change_20d']:+.2f} واحد {direction} رفته است؛ بازده بالاتر ارزش سهام"
            " رشدی را کم می‌کند و هم‌زمان به بانک‌ها و دلار کمک می‌کند."
        )
    if oil and abs(oil["change_20d"]) >= 0.03:
        lines.append(
            f"نفت در ۲۰ روز اخیر {oil['change_20d'] * 100:+.1f}٪ حرکت کرده است؛"
            " جهش نفت هم‌زمان با تورم و فشار روی شرکت‌های مصرف‌کننده‌ی انرژی است."
        )
    if vix:
        lines.append(f"VIX برابر {vix['last']:.1f} است ({vix['change_20d'] * 100:+.1f}٪ در ۲۰ روز).")
    return {"label": label, "color": color, "lines": lines}


def correlation_matrix(ctx: dict, window: int = 60) -> pd.DataFrame:
    """Pairwise correlation of daily moves; window in trading days."""
    moves = ctx["moves"].tail(window) if window else ctx["moves"]
    return moves.corr().round(2)


def lead_lag(ctx: dict, max_lag: int = 10) -> list[dict]:
    """Best lead/lag link for each pair. Positive lag means the driver leads."""
    moves = ctx["moves"]
    rows: list[dict] = []
    for driver, target in LEAD_PAIRS:
        if driver not in moves or target not in moves:
            continue
        pair = moves[[driver, target]].dropna()
        if len(pair) < 120:
            continue
        best_lag, best_corr = 0, 0.0
        for lag in range(-max_lag, max_lag + 1):
            value = pair[driver].shift(lag).corr(pair[target])
            if value is not None and abs(value) > abs(best_corr):
                best_lag, best_corr = lag, float(value)
        if abs(best_corr) < 0.05:
            continue
        if best_lag > 0:
            meaning = f"{UNIVERSE[driver]} حدود {best_lag} روز قبل از {UNIVERSE[target]} حرکت می‌کند."
        elif best_lag < 0:
            meaning = f"{UNIVERSE[target]} حدود {-best_lag} روز قبل از {UNIVERSE[driver]} حرکت می‌کند."
        else:
            meaning = "هم‌زمان حرکت می‌کنند."
        rows.append(
            {
                "محرک": UNIVERSE[driver],
                "بازار": UNIVERSE[target],
                "تأخیر (روز)": best_lag,
                "همبستگی": round(best_corr, 2),
                "خوانش": meaning,
            }
        )
    return rows


def event_effects(ctx: dict) -> pd.DataFrame:
    """Average next-day move of each market after a shock in one driver."""
    moves = ctx["moves"]
    rows: list[dict] = []
    for label, driver, operator, threshold in EVENT_RULES:
        if driver not in moves:
            continue
        series = moves[driver]
        mask = series > threshold if operator == ">" else series < threshold
        mask = mask.fillna(False)
        count = int(mask.sum())
        row: dict = {"رخداد": label, "دفعات": count}
        for target in TARGETS:
            if target not in moves:
                continue
            forward = moves[target].shift(-1)
            sample = forward[mask].dropna()
            row[UNIVERSE[target]] = None if len(sample) < 5 else round(float(sample.mean()) * 100, 2)
        rows.append(row)
    return pd.DataFrame(rows)


def _tnx_last(ctx: dict) -> float | None:
    levels = ctx.get("levels")
    if levels is None or "^TNX" not in levels:
        return None
    series = levels["^TNX"].dropna()
    return float(series.iloc[-1]) if len(series) else None


def valuation_context(info: dict, tnx: float | None = None) -> dict:
    """P/E family, cash-flow yield and the gap to the 10-year bond yield."""
    info = info or {}
    pe_t = _number(info.get("trailingPE"))
    pe_f = _number(info.get("forwardPE"))
    peg = _number(info.get("pegRatio"))
    ps = _number(info.get("priceToSalesTrailing12Months"))
    ev = _number(info.get("enterpriseToEbitda"))
    pb = _number(info.get("priceToBook"))
    roa = _number(info.get("returnOnAssets"))
    current = _number(info.get("currentRatio"))
    debt = _number(info.get("debtToEquity"))
    fcf = _number(info.get("freeCashflow"))
    market_cap = _number(info.get("marketCap"))
    own = own_valuation(info)
    earnings_yield = 100 / pe_f if pe_f and pe_f > 0 else (100 / pe_t if pe_t and pe_t > 0 else None)
    fcf_yield = fcf / market_cap * 100 if fcf is not None and market_cap and market_cap > 0 else None
    premium = earnings_yield - tnx if earnings_yield is not None and tnx is not None else None
    lines: list[str] = []
    if premium is not None:
        if premium >= 0:
            lines.append(
                f"بازده سود شرکت ({earnings_yield:.1f}٪) از بازده اوراق ۱۰ ساله ({tnx:.2f}٪)"
                f" {premium:+.1f} واحد بالاتر است؛ سهام از نظر این معیار جذاب‌تر از اوراق است."
            )
        else:
            lines.append(
                f"بازده سود شرکت ({earnings_yield:.1f}٪) از بازده اوراق ۱۰ ساله ({tnx:.2f}٪)"
                f" {premium:+.1f} واحد پایین‌تر است؛ سهام نسبت به اوراق بی‌ریسک گران است."
            )
    if peg is not None:
        if peg <= 1:
            lines.append(f"PEG برابر {peg:.2f} است؛ قیمت نسبت به رشد سود ارزان محسوب می‌شود.")
        elif peg >= 2:
            lines.append(f"PEG برابر {peg:.2f} است؛ قیمت نسبت به رشد سود گران است.")
        else:
            lines.append(f"PEG برابر {peg:.2f} است؛ قیمت با رشد سود هم‌خوان است.")
    if own["margin"] is not None:
        lines.append(
            f"قیمت فعلی {own['margin'] * 100:+.1f}٪ با ارزش منصفانه‌ی برآوردی ({own['fair']:,.2f}) فاصله دارد."
        )
    return {
        "pe": pe_t,
        "forward_pe": pe_f,
        "peg": peg,
        "pb": pb,
        "ps": ps,
        "ev_ebitda": ev,
        "roa": None if roa is None else roa * 100,
        "current_ratio": current,
        "debt_to_equity": debt,
        "fcf_yield": fcf_yield,
        "earnings_yield": earnings_yield,
        "premium_vs_10y": premium,
        "fair": own["fair"],
        "margin": own["margin"],
        "lines": lines,
    }


def _aligned_series(symbol: str, close: pd.Series, moves: pd.DataFrame) -> pd.Series:
    """Daily returns of one symbol on the same calendar as the universe."""
    prices = close.astype(float).dropna()
    index = pd.to_datetime(prices.index)
    if getattr(index, "tz", None) is not None:
        index = index.tz_convert("UTC").tz_localize(None)
    prices.index = index.normalize()
    prices = prices[~prices.index.duplicated(keep="last")]
    return prices.pct_change().reindex(moves.index).dropna()


def symbol_deep(
    symbol: str,
    close: pd.Series,
    info: dict | None = None,
    ctx: dict | None = None,
) -> dict:
    """Sensitivity of one symbol to each driver and its current wind or headwind.

    The expected 20-day effect is a rough statistical estimate: beta to each
    driver times that driver's current 20-day z-score times its typical 20-day
    swing. It is not a forecast.
    """
    if ctx is None:
        ctx = market_context()
    symbol = (symbol or "").strip().upper()
    moves = ctx["moves"]
    stats = driver_stats(ctx)
    valuation = valuation_context(info or {}, _tnx_last(ctx))
    result: dict = {
        "score": None,
        "expected_20d": None,
        "betas": [],
        "lines": [],
        "valuation": valuation,
    }
    series = _aligned_series(symbol, close, moves) if close is not None else pd.Series(dtype=float)
    if symbol in moves:
        series = moves[symbol].dropna()
    if len(series) < 60:
        result["lines"].append("سابقه‌ی قیمت برای محاسبه‌ی رابطه با بازار کافی نیست.")
        return result
    frame = pd.DataFrame({symbol: series})
    beta_rows: list[dict] = []
    effects: list[tuple[float, str]] = []
    expected = 0.0
    for key in DRIVERS:
        if key == symbol or key not in stats or key not in moves:
            continue
        pair = frame[symbol].to_frame("sym").join(moves[[key]], how="inner").dropna()
        if len(pair) < 60:
            continue
        driver = stats[key]
        variance = pair[key].var()
        beta = float(pair["sym"].cov(pair[key]) / variance) if variance and variance > 0 else 0.0
        corr = float(pair["sym"].corr(pair[key]))
        effect = beta * driver["std20"] * driver["z"]
        expected += effect
        beta_rows.append(
            {
                "محرک": driver["label"],
                "همبستگی": round(corr, 2),
                "بتا": round(beta, 2),
                "حرکت ۲۰ روزه محرک": (
                    f"{driver['change_20d']:+.2f} واحد" if key == "^TNX" else f"{driver['change_20d'] * 100:+.1f}٪"
                ),
                "اثر تخمینی ۲۰ روزه ٪": round(effect * 100, 2),
            }
        )
        if abs(effect) >= 0.002:
            side = "کمک می‌کند" if effect > 0 else "فشار می‌آورد"
            effects.append(
                (
                    effect,
                    f"{driver['label']}: {side} (اثر تخمینی {effect * 100:+.1f}٪؛"
                    f" با هر ۱٪ حرکت محرک، نماد تاریخی حدود {abs(beta):.2f}٪"
                    f" {'هم‌جهت' if beta >= 0 else 'مخالف'} حرکت کرده است).",
                )
            )
    effects.sort(key=lambda item: -abs(item[0]))
    result["betas"] = beta_rows
    if beta_rows:
        result["expected_20d"] = expected
        score = 50 + 50 * math.tanh(expected / 0.05)
        result["score"] = round(float(min(100.0, max(0.0, score))), 1)
        result["lines"] = [text for _, text in effects[:4]]
        if not result["lines"]:
            result["lines"].append("حرکت‌های اخیر محرک‌ها اثر قابل‌توجهی روی این نماد ندارند.")
    else:
        result["lines"].append("داده‌ی مشترک کافی با محرک‌های بازار پیدا نشد.")
    return result


@st.cache_data(ttl=1800, show_spinner=False)
def pe_table(symbols: tuple[str, ...]) -> pd.DataFrame:
    """Valuation ratios of the user's symbols next to the 10-year yield."""
    columns = [
        "نماد",
        "P/E",
        "P/E آینده",
        "PEG",
        "P/B",
        "P/S",
        "EV/EBITDA",
        "بازده سود ٪",
        "بازده FCF ٪",
        "بازده سود منهای اوراق ۱۰ ساله",
        "حاشیه امنیت ٪",
        "ROA ٪",
        "نسبت جاری",
        "بدهی به حقوق ٪",
    ]
    ctx = market_context()
    tnx = _tnx_last(ctx)
    infos = load_info_many(tuple(symbols)) if symbols else {}
    rows: list[dict] = []
    for symbol in symbols:
        val = valuation_context(infos.get(symbol, {}), tnx)
        if all(val.get(key) is None for key in ("pe", "forward_pe", "peg", "pb", "ps", "ev_ebitda", "fcf_yield", "fair")):
            continue
        rows.append(
            {
                "نماد": symbol,
                "P/E": None if val["pe"] is None else round(val["pe"], 1),
                "P/E آینده": None if val["forward_pe"] is None else round(val["forward_pe"], 1),
                "PEG": None if val["peg"] is None else round(val["peg"], 2),
                "P/B": None if val["pb"] is None else round(val["pb"], 2),
                "P/S": None if val["ps"] is None else round(val["ps"], 2),
                "EV/EBITDA": None if val["ev_ebitda"] is None else round(val["ev_ebitda"], 1),
                "بازده سود ٪": None if val["earnings_yield"] is None else round(val["earnings_yield"], 1),
                "بازده FCF ٪": None if val["fcf_yield"] is None else round(val["fcf_yield"], 1),
                "بازده سود منهای اوراق ۱۰ ساله": None
                if val["premium_vs_10y"] is None
                else round(val["premium_vs_10y"], 1),
                "حاشیه امنیت ٪": None if val["margin"] is None else round(val["margin"] * 100, 1),
                "ROA ٪": None if val["roa"] is None else round(val["roa"], 1),
                "نسبت جاری": None if val["current_ratio"] is None else round(val["current_ratio"], 2),
                "بدهی به حقوق ٪": None if val["debt_to_equity"] is None else round(val["debt_to_equity"], 0),
            }
        )
    if not rows:
        return pd.DataFrame(columns=columns)
    return pd.DataFrame(rows)[columns]
