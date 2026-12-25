"""Data loading and technical indicators for the market dashboard."""

from __future__ import annotations

import warnings
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import pandas as pd
import streamlit as st
import yfinance as yf

warnings.filterwarnings("ignore")

INFO_FIELDS = (
    "shortName",
    "longName",
    "sector",
    "industry",
    "quoteType",
    "currency",
    "fundFamily",
    "category",
    "trailingPE",
    "forwardPE",
    "priceToBook",
    "returnOnEquity",
    "revenueGrowth",
    "earningsGrowth",
    "profitMargins",
    "debtToEquity",
    "dividendYield",
    "beta",
    "marketCap",
    "currentPrice",
    "regularMarketPrice",
    "trailingEps",
    "forwardEps",
    "bookValue",
    "freeCashflow",
    "sharesOutstanding",
    "operatingMargins",
    "pegRatio",
    "navPrice",
    "expenseRatio",
)
MACRO_CODES = ("T10Y2Y", "T10Y3M", "USREC", "UNRATE", "ICSA", "BAMLH0A0HYM2")


@st.cache_data(ttl=1800, show_spinner=False)
def load_fred(code: str) -> pd.Series:
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={code}"
    frame = pd.read_csv(url, index_col=0, parse_dates=True, na_values=".")
    series = frame.iloc[:, 0].dropna().astype(float)
    series.index = pd.to_datetime(series.index)
    series.name = code
    return series.sort_index()


@st.cache_data(ttl=1800, show_spinner=False)
def load_macro() -> dict:
    """Load the FRED series used by the recession filter; keep going if one fails."""
    series: dict[str, pd.Series] = {}
    problems: list[str] = []

    def fetch(code: str):
        try:
            return code, load_fred(code), None
        except Exception as exc:  # noqa: BLE001 - shown to the user as text
            return code, None, exc

    with ThreadPoolExecutor(max_workers=len(MACRO_CODES)) as pool:
        results = list(pool.map(fetch, MACRO_CODES))
    for code, values, error in results:
        if error is not None or values is None:
            problems.append(f"{code}: {error}")
        else:
            series[code] = values
    return {"series": series, "problems": problems}


@st.cache_data(ttl=1800, show_spinner=False)
def load_bars(symbol: str, period: str = "10y") -> pd.DataFrame:
    history = yf.Ticker(symbol).history(period=period, auto_adjust=True)
    columns = [name for name in ("Open", "High", "Low", "Close") if name in history]
    if history.empty or "Close" not in history:
        return pd.DataFrame(columns=columns, dtype="float64")
    bars = history[columns].dropna(subset=["Close"]).astype(float)
    bars.index = pd.to_datetime(bars.index)
    if getattr(bars.index, "tz", None) is not None:
        bars.index = bars.index.tz_convert("UTC").tz_localize(None)
    # Keep only the date so price rows line up with the daily FRED series.
    bars.index = bars.index.normalize()
    bars.index.name = "date"
    return bars.sort_index()


@st.cache_data(ttl=1800, show_spinner=False)
def load_close(symbol: str, period: str = "10y") -> pd.Series:
    bars = load_bars(symbol, period)
    if bars.empty:
        return pd.Series(dtype="float64", name=symbol)
    close = bars["Close"].astype(float)
    close.name = symbol
    return close


@st.cache_data(ttl=1800, show_spinner=False)
def load_bars_many(symbols: tuple[str, ...], period: str = "10y") -> dict[str, pd.DataFrame]:
    if not symbols:
        return {}
    with ThreadPoolExecutor(max_workers=min(8, len(symbols))) as pool:
        return dict(zip(symbols, pool.map(lambda symbol: load_bars(symbol, period), symbols)))


def load_many(symbols: list[str], period: str = "10y") -> tuple[dict[str, pd.Series], list[str]]:
    found: dict[str, pd.Series] = {}
    problems: list[str] = []
    if not symbols:
        return found, problems

    def fetch(symbol: str):
        try:
            return symbol, load_close(symbol, period), None
        except Exception as exc:  # noqa: BLE001 - shown to the user as text
            return symbol, None, exc

    with ThreadPoolExecutor(max_workers=min(8, len(symbols))) as pool:
        results = list(pool.map(fetch, symbols))
    for symbol, series, error in results:
        if error is not None:
            problems.append(f"{symbol}: {error}")
        elif series is None or len(series) < 2:
            problems.append(f"{symbol}: داده‌ی قیمت پیدا نشد.")
        else:
            found[symbol] = series
    return found, problems


def _fast_value(fast, key: str):
    try:
        value = fast[key]
    except Exception:  # noqa: BLE001 - try the attribute form
        try:
            value = getattr(fast, key)
        except Exception:  # noqa: BLE001 - the field is optional
            return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if number == number and number > 0 else None


@st.cache_data(ttl=60, show_spinner=False)
def load_quote(symbol: str) -> dict:
    """Latest price from Yahoo (short delay). Empty dict when not available."""
    quote: dict = {}
    try:
        fast = yf.Ticker(symbol).fast_info
    except Exception:  # noqa: BLE001 - the live price is optional
        return quote
    price = _fast_value(fast, "last_price")
    previous = _fast_value(fast, "previous_close")
    if price is not None:
        quote["price"] = price
    if previous is not None:
        quote["previous"] = previous
    if quote:
        quote["fetched"] = datetime.now().strftime("%H:%M:%S")
    return quote


def load_quote_many(symbols: tuple[str, ...]) -> dict[str, dict]:
    if not symbols:
        return {}
    with ThreadPoolExecutor(max_workers=min(8, len(symbols))) as pool:
        return dict(zip(symbols, pool.map(load_quote, symbols)))


@st.cache_data(ttl=3600, show_spinner=False)
def load_info(symbol: str) -> dict:
    try:
        info = yf.Ticker(symbol).info or {}
    except Exception:  # noqa: BLE001 - fundamentals are optional
        return {}
    return {key: info[key] for key in INFO_FIELDS if info.get(key) is not None}


@st.cache_data(ttl=1800, show_spinner=False)
def load_news(symbol: str) -> list[dict]:
    try:
        raw = yf.Ticker(symbol).news or []
    except Exception:  # noqa: BLE001 - news are optional
        return []
    items: list[dict] = []
    for entry in raw:
        content = entry.get("content") if isinstance(entry, dict) else None
        if not isinstance(content, dict):
            continue
        title = str(content.get("title") or "").strip()
        if not title:
            continue
        canonical = (content.get("canonicalUrl") or {}).get("url") or ""
        click = (content.get("clickThroughUrl") or {}).get("url") or ""
        items.append(
            {
                "title": title,
                "summary": str(content.get("summary") or "").strip(),
                "publisher": str((content.get("provider") or {}).get("displayName") or ""),
                "url": str(canonical or click),
                "published": str(content.get("pubDate") or content.get("displayTime") or ""),
            }
        )
        if len(items) >= 12:
            break
    return items


@st.cache_data(ttl=1800, show_spinner=False)
def load_info_many(symbols: tuple[str, ...]) -> dict[str, dict]:
    if not symbols:
        return {}
    with ThreadPoolExecutor(max_workers=min(8, len(symbols))) as pool:
        return dict(zip(symbols, pool.map(load_info, symbols)))


@st.cache_data(ttl=1800, show_spinner=False)
def load_news_many(symbols: tuple[str, ...]) -> dict[str, list[dict]]:
    if not symbols:
        return {}
    with ThreadPoolExecutor(max_workers=min(8, len(symbols))) as pool:
        return dict(zip(symbols, pool.map(load_news, symbols)))


def indicators(close: pd.Series, bars: pd.DataFrame | None = None) -> pd.DataFrame:
    frame = pd.DataFrame({"close": close})
    frame["sma50"] = close.rolling(50).mean()
    frame["sma200"] = close.rolling(200).mean()
    diff = close.diff()
    up = diff.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    down = (-diff.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    frame["rsi"] = 100 - 100 / (1 + up / down)
    macd = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
    frame["macd_hist"] = macd - macd.ewm(span=9, adjust=False).mean()
    frame["atr"] = float("nan")
    if bars is not None and {"High", "Low"} <= set(bars.columns) and len(bars):
        high = bars["High"].reindex(close.index)
        low = bars["Low"].reindex(close.index)
        previous = close.shift(1)
        true_range = pd.concat(
            [high - low, (high - previous).abs(), (low - previous).abs()], axis=1
        ).max(axis=1)
        frame["atr"] = true_range.rolling(14).mean()
    return frame


def is_true(value: object) -> bool:
    if pd.isna(value):
        return False
    return bool(value)


def signal_rows(frame: pd.DataFrame) -> list[tuple[str, bool]]:
    last = frame.iloc[-1]
    return [
        ("قیمت بالای میانگین ۲۰۰روزه", is_true(last.close > last.sma200)),
        ("میانگین ۵۰روزه بالای ۲۰۰روزه", is_true(last.sma50 > last.sma200)),
        ("هیستوگرام مکدی مثبت", is_true(last.macd_hist > 0)),
        ("آر‌اس‌آی زیر ۷۰", is_true(last.rsi < 70)),
    ]


def verdict_label(flags: list[bool]) -> tuple[str, int]:
    score = int(sum(flags))
    if score >= 3:
        return "صعودی", score
    if score == 2:
        return "خنثی", score
    return "ضعیف", score


def backtest(frame: pd.DataFrame, days: int) -> pd.DataFrame:
    future = frame.close.shift(-days) / frame.close - 1
    valid = frame.sma200.notna() & future.notna()
    trend = (frame.close > frame.sma200) & (frame.sma50 > frame.sma200)
    rows = []
    for name, mask in (
        ("روند صعودی", valid & trend),
        ("بدون روند صعودی", valid & ~trend),
        ("همه‌ی روزها", valid),
    ):
        returns = future[mask]
        rows.append(
            {
                "شرایط": name,
                "تعداد روز": int(len(returns)),
                "دفعات مثبت ٪": round(float((returns > 0).mean()) * 100, 1) if len(returns) else None,
                "میانه‌ی بازده ٪": round(float(returns.median()) * 100, 1) if len(returns) else None,
            }
        )
    return pd.DataFrame(rows)


def day_change(close: pd.Series) -> float:
    return float(close.iloc[-1] / close.iloc[-2] - 1)
