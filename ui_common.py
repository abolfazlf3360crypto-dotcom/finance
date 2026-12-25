"""Shared UI pieces: style, constants and small helpers used by all tabs."""

from __future__ import annotations

import html as html_lib

import pandas as pd
import streamlit as st

import deep_analysis
from intelligence import (
    analog_forecast,
    analyze_news,
    composite_score,
    fundamental_view,
    recession_model,
    relative_time,
    trade_plan,
)
from market_data import (
    indicators,
    load_bars,
    load_close,
    load_info,
    load_macro,
    load_news,
    signal_rows,
    verdict_label,
)
from settings_tools import (
    add_symbol,
    clean_symbol,
    load_watchlist,
    remove_symbol,
    valid_symbol,
)

SNAPSHOT = (
    ("SPY", "اس‌اندپی ۵۰۰", "normal", ":material/show_chart:"),
    ("^N225", "نیکی ۲۲۵", "normal", ":material/finance:"),
    ("^VIX", "نوسان", "inverse", ":material/bolt:"),
    ("^TNX", "بازده ۱۰ ساله آمریکا", "off", ":material/percent:"),
    ("GC=F", "طلا", "normal", ":material/diamond:"),
    ("JPY=X", "دلار به ین", "off", ":material/currency_yen:"),
)
WINDOWS = {"۶ ماه": 126, "۱ سال": 252, "۳ سال": 756, "۱۰ سال": 0}
HORIZONS = {"۲۰ روز": 20, "۶۰ روز": 60, "۱۲۰ روز": 120}
HORIZON_LABELS = {days: label for label, days in HORIZONS.items()}
NEWS_LIMIT = 6
MUCH = "بیشترین"

STYLE = """
    <style>
    .stApp { direction: rtl; text-align: right; }
    .st-key-watchlist,
    .st-key-backtest,
    .st-key-risk_components,
    .st-key-inversion_episodes,
    .st-key-fundamentals,
    .st-key-valuation_methods,
    .st-key-trade_plan,
    .st-key-composite_breakdown,
    .st-key-forecast_table,
    .st-key-backtest_methods,
    .st-key-backtest_trades,
    .st-key-backtest_annual,
    .st-key-backtest_symbol_stats,
    .st-key-agent_trace,
    [class*="st-key-chart_"] { direction: ltr; text-align: left; }
    [data-testid="stCode"], [data-testid="stCode"] pre { direction: ltr; text-align: left; }
    .news-list { display: flex; flex-direction: column; gap: 10px; }
    .news-item { border: 1px solid #334155; border-radius: 6px; padding: 10px 12px; background: #1E293B; }
    .news-title { font-weight: 600; line-height: 1.6; text-align: left; }
    .news-title a { color: #F1F5F9; text-decoration: none; }
    .news-title a:hover { color: #60A5FA; text-decoration: underline; }
    .news-meta { font-size: 12px; color: #94A3B8; margin-top: 4px; }
    .news-tone { border-radius: 999px; padding: 1px 8px; font-size: 11px; margin-inline-start: 6px; }
    .news-tone.pos { background: rgba(52, 211, 153, 0.15); color: #34D399; }
    .news-tone.neg { background: rgba(248, 113, 113, 0.15); color: #F87171; }
    .news-tone.neu { background: rgba(148, 163, 184, 0.15); color: #94A3B8; }
    </style>
    """


def apply_style() -> None:
    """Apply the right-to-left style and compact spacing."""
    st.html(STYLE)


def parse_symbols(text: str) -> list[str]:
    symbols: list[str] = []
    for part in text.replace("،", ",").split(","):
        symbol = part.strip().upper()
        if symbol and symbol not in symbols:
            symbols.append(symbol)
    return symbols


def safe_choice(label: str, options: list[str], key: str, **kwargs):
    """Selectbox that resets itself when the saved choice is no longer in the list."""
    if key in st.session_state and st.session_state[key] not in options:
        st.session_state[key] = options[0]
    return st.selectbox(label, options, key=key, **kwargs)


def add_watchlist_clicked() -> None:
    """Add the typed symbol to the saved list after a quick price check."""
    code = clean_symbol(st.session_state.get("watch_new", ""))
    if not valid_symbol(code):
        st.session_state["watch_message"] = ("error", "نماد معتبر نیست. مثال: TSLA، 0700.HK، BTC-USD، ^GSPC")
        return
    try:
        probe = load_close(code, "1mo")
    except Exception:  # noqa: BLE001 - shown to the user as text
        probe = None
    if probe is None or len(probe) < 2:
        st.session_state["watch_message"] = (
            "error",
            f"داده‌ی قیمتی برای «{code}» در یاهو پیدا نشد. نماد را بررسی کن.",
        )
        return
    before = load_watchlist()
    ok, message, items = add_symbol(code)
    if not ok:
        st.session_state["watch_message"] = ("error", message)
    elif items == before:
        st.session_state["watch_message"] = ("info", message)
    else:
        st.session_state["pending_symbols"] = ", ".join(items)
        st.session_state["watch_toast"] = message
        st.session_state["watch_new"] = ""
        st.rerun()


def remove_watchlist_clicked(symbol: str) -> None:
    items = remove_symbol(symbol)
    st.session_state["pending_symbols"] = ", ".join(items)
    st.session_state["watch_toast"] = f"{symbol} از فهرست حذف شد."
    st.rerun()


def build_context(symbol: str, horizon: int) -> dict | None:
    """Everything the dashboard knows about one symbol, for the AI and custom code."""
    close = load_close(symbol, "10y")
    if close is None or len(close) < 260:
        return None
    bars = load_bars(symbol, "10y")
    frame = indicators(close, bars)
    info = load_info(symbol)
    fund = fundamental_view(info)
    news = analyze_news(load_news(symbol))
    macro = load_macro()
    series = macro["series"]
    model = recession_model(
        series.get("T10Y2Y"),
        series.get("T10Y3M"),
        series.get("UNRATE"),
        series.get("ICSA"),
        series.get("BAMLH0A0HYM2"),
    )
    risk = float(model["total"]) if model is not None else None
    signals = signal_rows(frame)
    tech_label, tech_score = verdict_label([ok for _, ok in signals])
    deep = deep_analysis.symbol_deep(symbol, close, info)
    comp = composite_score(
        tech_score / 4 * 100,
        fund["score_pct"],
        news["score"] if news["count"] else None,
        risk,
        deep["score"],
    )
    forecast = analog_forecast(close, horizon)
    plan = trade_plan(frame, fund, risk, comp["label"])
    return {
        "symbol": symbol,
        "horizon": horizon,
        "close": close,
        "bars": bars,
        "frame": frame,
        "info": info,
        "fund": fund,
        "news": news,
        "macro": model,
        "signals": signals,
        "tech_label": tech_label,
        "tech_score": tech_score,
        "composite": comp,
        "forecast": forecast,
        "plan": plan,
        "risk": risk,
        "deep": deep,
    }


def chart_frame(columns: dict[str, pd.Series]) -> pd.DataFrame:
    frame = pd.DataFrame(columns)
    frame.index.name = "date"
    return frame.dropna(how="all").reset_index()


def recession_areas(usrec: pd.Series | None, start: str) -> list[list[dict]]:
    """Month ranges of US recessions, ready for an ECharts markArea."""
    if usrec is None or not len(usrec):
        return []
    rec = usrec.astype(float).dropna()
    rec = rec[rec.index >= pd.Timestamp(start)]
    if rec.empty:
        return []
    flags = (rec > 0.5).to_numpy()
    months = rec.index
    areas: list[list[dict]] = []
    begin = None
    for i, flag in enumerate(flags):
        if flag and begin is None:
            begin = months[i]
        elif not flag and begin is not None:
            areas.append([{"xAxis": begin.strftime("%Y-%m-%d")}, {"xAxis": months[i].strftime("%Y-%m-%d")}])
            begin = None
    if begin is not None:
        areas.append([{"xAxis": begin.strftime("%Y-%m-%d")}, {"xAxis": months[-1].strftime("%Y-%m-%d")}])
    return areas


def time_chart(
    frame: pd.DataFrame,
    columns: list[str],
    *,
    alt: str,
    key: str,
    height: int = 320,
    kind: str = "line",
    y_min: float | None = None,
    y_max: float | None = None,
    marks: list[dict] | None = None,
    areas: list[list[dict]] | None = None,
    value_format: str = "%,.2f",
) -> None:
    y_axis: dict = {"type": "value", "scale": y_min is None and y_max is None}
    if y_min is not None:
        y_axis["min"] = y_min
    if y_max is not None:
        y_axis["max"] = y_max
    series = []
    for name in columns:
        series.append(
            {
                "type": kind,
                "name": name,
                "showSymbol": False,
                "connectNulls": kind == "line",
                "encode": {"x": "date", "y": name},
            }
        )
    if marks:
        series[0]["markLine"] = {"symbol": "none", "data": marks}
    if areas:
        series[0]["markArea"] = {
            "silent": True,
            "itemStyle": {"color": "rgba(248, 113, 113, 0.10)"},
            "data": areas,
        }
    st.echarts_chart(
        {
            "legend": {},
            "tooltip": {"trigger": "axis", "valueFormatter": value_format},
            "dataset": {"source": frame},
            "xAxis": {"type": "time"},
            "yAxis": y_axis,
            "dataZoom": [{"type": "inside"}, {"type": "slider"}],
            "series": series,
        },
        height=height,
        key=key,
        alt=alt,
    )


def fan_chart(frame: pd.DataFrame, symbol: str, *, key: str, alt: str) -> None:
    """Fan chart: bands are stacked areas defined by a floor and a width."""
    hidden = {"opacity": 0}
    quiet = {"show": False}
    series = [
        {
            "name": "کف ۱۰٪",
            "type": "line",
            "tooltip": quiet,
            "stack": "outer",
            "symbol": "none",
            "silent": True,
            "lineStyle": hidden,
            "areaStyle": {"opacity": 0},
            "encode": {"x": "date", "y": "low10"},
        },
        {
            "name": "بازه‌ی ۱۰ تا ۹۰٪",
            "type": "line",
            "tooltip": quiet,
            "stack": "outer",
            "symbol": "none",
            "silent": True,
            "lineStyle": hidden,
            "areaStyle": {"color": "rgba(96, 165, 250, 0.14)"},
            "encode": {"x": "date", "y": "width10"},
        },
        {
            "name": "کف ۲۵٪",
            "type": "line",
            "tooltip": quiet,
            "stack": "inner",
            "symbol": "none",
            "silent": True,
            "lineStyle": hidden,
            "areaStyle": {"opacity": 0},
            "encode": {"x": "date", "y": "low25"},
        },
        {
            "name": "بازه‌ی ۲۵ تا ۷۵٪",
            "type": "line",
            "tooltip": quiet,
            "stack": "inner",
            "symbol": "none",
            "silent": True,
            "lineStyle": hidden,
            "areaStyle": {"color": "rgba(96, 165, 250, 0.24)"},
            "encode": {"x": "date", "y": "width25"},
        },
        {
            "name": "میانه",
            "type": "line",
            "symbol": "none",
            "lineStyle": {"width": 2, "type": "dashed"},
            "encode": {"x": "date", "y": "median"},
        },
        {
            "name": symbol,
            "type": "line",
            "symbol": "none",
            "lineStyle": {"width": 2},
            "encode": {"x": "date", "y": "price"},
        },
    ]
    st.echarts_chart(
        {
            "legend": {"data": [symbol, "میانه"]},
            "tooltip": {"trigger": "axis", "valueFormatter": "%,.2f"},
            "dataset": {"source": frame},
            "xAxis": {"type": "category", "boundaryGap": False},
            "yAxis": {"type": "value", "scale": True},
            "series": series,
        },
        height=360,
        key=key,
        alt=alt,
    )


def window_slice(frame: pd.DataFrame, days: int) -> pd.DataFrame:
    return frame.tail(days) if days else frame


def render_news(analysis: dict, limit: int = NEWS_LIMIT) -> None:
    items = analysis.get("items") or []
    if not items:
        st.info("خبری برای این نماد پیدا نشد.", icon=":material/newspaper:")
        return
    tone_class = {1: "pos", 0: "neu", -1: "neg"}
    cards = []
    for item in items[:limit]:
        url = item.get("url") or ""
        safe_url = html_lib.escape(url, quote=True) if url.startswith(("http://", "https://")) else ""
        title = html_lib.escape(item.get("title") or "")
        if safe_url:
            title_html = f'<a href="{safe_url}" target="_blank" rel="noopener noreferrer">{title}</a>'
        else:
            title_html = title
        source = html_lib.escape(item.get("publisher") or "")
        when = relative_time(item.get("published") or "")
        meta_parts = [part for part in (source, when) if part]
        if item.get("impact"):
            meta_parts.append(f"اثر {item['impact']} از ۱۰۰")
        if item.get("horizon"):
            meta_parts.append(f"افق {item['horizon']}")
        meta = " · ".join(meta_parts)
        tone = tone_class.get(item.get("tone", 0), "neu")
        label = html_lib.escape(item.get("label") or "خنثی")
        cards.append(
            '<div class="news-item">'
            f'<div class="news-title" dir="ltr">{title_html}</div>'
            f'<div class="news-meta"><span dir="ltr">{meta}</span>'
            f' <span class="news-tone {tone}">{label}</span></div>'
            "</div>"
        )
    st.html(f'<div class="news-list">{"".join(cards)}</div>')
