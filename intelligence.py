"""Analytical models behind the dashboard.

Recession risk index, yield-curve inversion history, fundamental scoring,
news tone, composite verdict, and an analog-based forecast.
"""

from __future__ import annotations

import math
import re
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime

import numpy as np
import pandas as pd

from market_data import indicators

# Weights of the five components in the recession risk index.
RISK_WEIGHTS = {
    "spread_2y": 0.25,
    "spread_3m": 0.15,
    "sahm": 0.25,
    "claims": 0.15,
    "credit": 0.20,
}
RISK_LABELS = {
    "spread_2y": "شیب ۱۰ منهای ۲ ساله",
    "spread_3m": "شیب ۱۰ منهای ۳ ماهه",
    "sahm": "قاعده‌ی سهم (بیکاری)",
    "claims": "روند ادعاهای بیکاری",
    "credit": "اسپرد اوراق پرمخاطره",
}
COMPOSITE_WEIGHTS = {
    "فنی": 0.35,
    "بنیادی": 0.30,
    "اخبار": 0.15,
    "محیط کلان": 0.10,
    "رابطه بازار": 0.10,
}
QUOTE_TYPE_LABELS = {
    "EQUITY": "سهام",
    "ETF": "صندوق قابل معامله",
    "INDEX": "شاخص",
    "MUTUALFUND": "صندوق مشترک",
    "CRYPTOCURRENCY": "رمزارز",
    "CURRENCY": "ارز",
    "FUTURE": "قرارداد آتی",
}


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


def _number(value) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def risk_label(total: float) -> tuple[str, str]:
    """Return the Persian level name and a badge color for a 0-100 risk value."""
    if total < 25:
        return "کم", "green"
    if total < 45:
        return "متوسط", "yellow"
    if total < 65:
        return "بالا", "orange"
    return "بسیار بالا", "red"


def recession_model(
    spread_2y: pd.Series | None,
    spread_3m: pd.Series | None = None,
    unrate: pd.Series | None = None,
    claims: pd.Series | None = None,
    credit: pd.Series | None = None,
) -> dict | None:
    """Combine curve, labour, and credit data into a 0-100 recession risk index.

    Each component is mapped to 0-100 with a logistic curve and then averaged
    with fixed weights. Components without data are dropped and the remaining
    weights are rescaled, so a missing FRED series does not break the model.
    """
    if spread_2y is None or not len(spread_2y.dropna()):
        return None
    spread = spread_2y.astype(float).dropna()
    grid = spread.index
    parts = pd.DataFrame(index=grid)
    weights: dict[str, float] = {}
    value_texts: dict[str, str] = {}

    parts["spread_2y"] = 100 * _sigmoid(-1.6 * (spread - 0.3))
    weights["spread_2y"] = RISK_WEIGHTS["spread_2y"]
    spread_now = float(spread.iloc[-1])
    value_texts["spread_2y"] = f"{spread_now:+.2f} واحد درصد"

    spread_3m_now = None
    if spread_3m is not None and len(spread_3m.dropna()):
        s3 = spread_3m.astype(float).dropna().reindex(grid, method="ffill")
        parts["spread_3m"] = 100 * _sigmoid(-1.6 * (s3 - 0.3))
        weights["spread_3m"] = RISK_WEIGHTS["spread_3m"]
        spread_3m_now = float(spread_3m.dropna().iloc[-1])
        value_texts["spread_3m"] = f"{spread_3m_now:+.2f} واحد درصد"

    sahm_now = None
    if unrate is not None and len(unrate.dropna()) >= 15:
        u = unrate.astype(float).dropna()
        avg3 = u.rolling(3).mean()
        sahm = (avg3 - avg3.rolling(12).min().shift(1)).dropna()
        if len(sahm):
            sahm_daily = sahm.reindex(grid, method="ffill")
            parts["sahm"] = 100 * _sigmoid((sahm_daily - 0.33) * 12)
            weights["sahm"] = RISK_WEIGHTS["sahm"]
            sahm_now = float(sahm.iloc[-1])
            value_texts["sahm"] = f"{sahm_now:+.2f} واحد درصد"

    claims_now = None
    if claims is not None and len(claims.dropna()) >= 60:
        c = claims.astype(float).dropna()
        avg4 = c.rolling(4).mean()
        yoy = (avg4 / avg4.shift(52) - 1).dropna()
        if len(yoy):
            yoy_daily = yoy.reindex(grid, method="ffill")
            parts["claims"] = 100 * _sigmoid((yoy_daily - 0.08) * 12)
            weights["claims"] = RISK_WEIGHTS["claims"]
            claims_now = float(yoy.iloc[-1])
            value_texts["claims"] = f"{claims_now * 100:+.1f}٪ نسبت به سال قبل"

    credit_now = None
    if credit is not None and len(credit.dropna()):
        oas = credit.astype(float).dropna()
        oas_daily = oas.reindex(grid, method="ffill")
        parts["credit"] = 100 * _sigmoid((oas_daily - 4.5) * 1.2)
        weights["credit"] = RISK_WEIGHTS["credit"]
        credit_now = float(oas.iloc[-1])
        value_texts["credit"] = f"{credit_now:.2f} واحد درصد"

    parts = parts.dropna(how="all")
    if parts.empty:
        return None
    weight_sum = sum(weights.values())
    # Reweight every day with the components that have data on that day, so a
    # shorter series (the credit spread starts later) does not cut the history.
    keys = [key for key in weights if key in parts.columns]
    weight_series = pd.Series({key: weights[key] for key in keys})
    available = parts[keys].notna().mul(weight_series, axis=1).sum(axis=1)
    total = (parts[keys].mul(weight_series, axis=1).sum(axis=1) / available).dropna()
    if total.empty:
        return None

    now = float(total.iloc[-1])
    label, color = risk_label(now)
    last_row = parts.iloc[-1]
    components = [
        {
            "key": key,
            "label": RISK_LABELS[key],
            "value_text": value_texts[key],
            "risk": float(last_row[key]),
            "weight": weight / weight_sum,
        }
        for key, weight in weights.items()
        if key in last_row.index and pd.notna(last_row[key])
    ]
    recent = spread[spread.index >= spread.index[-1] - pd.Timedelta(days=1095)]
    return {
        "total": now,
        "label": label,
        "color": color,
        "history": total,
        "components": components,
        "spread_2y": spread_now,
        "spread_2y_previous": float(spread.iloc[-2]) if len(spread) > 1 else spread_now,
        "spread_3m": spread_3m_now,
        "sahm": sahm_now,
        "claims_yoy": claims_now,
        "credit": credit_now,
        "inverted_now": spread_now < 0,
        "inverted_recently": bool((recent < 0).any()),
        "as_of": total.index[-1],
    }


def risk_reason(model: dict) -> str:
    """One short paragraph that says what drives the current risk value."""
    top = max(model["components"], key=lambda item: item["risk"])
    text = f"بیشترین سهم ریسک از «{top['label']}» است ({top['value_text']})."
    if model["inverted_now"]:
        text += " منحنی بازده الان وارونه است؛ در گذشته وارونگی پیش‌درآمد رکود بوده است."
    elif model["inverted_recently"]:
        text += (
            " منحنی بازده الان وارونه نیست، ولی در سه سال اخیر وارونه بوده است؛"
            " در گذشته رکود بیشتر پس از بازگشت شیب به مثبت شروع شده است."
        )
    else:
        text += " منحنی بازده در سه سال اخیر وارونه نشده است."
    return text


def market_brief(
    model: dict | None,
    verdict: str | None,
    tech_score: int | None,
    gap: float | None,
    vix: float | None,
) -> list[str]:
    """Plain-language summary of the macro and trend picture."""
    lines: list[str] = []
    if model is not None:
        spread = model["spread_2y"]
        if model["inverted_now"]:
            lines.append(
                f"شیب منحنی بازده وارونه است ({spread:+.2f} واحد درصد)؛"
                " این حالت در گذشته نشانه‌ی هشدار رکود بوده است."
            )
        elif model["inverted_recently"]:
            lines.append(
                f"منحنی بازده دیگر وارونه نیست ({spread:+.2f} واحد درصد)، ولی در سه سال اخیر"
                " وارونه بوده است؛ ریسک رکود کامل از بین نرفته است."
            )
        else:
            lines.append(
                f"شیب منحنی بازده عادی است ({spread:+.2f} واحد درصد) و در سه سال اخیر وارونه نشده است."
            )
        text = f"شاخص ریسک رکود {model['total']:.0f} از ۱۰۰ و در سطح «{model['label']}» است"
        sahm = model.get("sahm")
        if sahm is not None:
            if sahm >= 0.5:
                text += f"؛ قاعده‌ی سهم ({sahm:+.2f} واحد درصد) فعال شده است."
            elif sahm >= 0.3:
                text += f"؛ قاعده‌ی سهم ({sahm:+.2f} واحد درصد) به آستانه‌ی ۰٫۵ نزدیک است."
            else:
                text += f"؛ قاعده‌ی سهم ({sahm:+.2f} واحد درصد) آرام است."
        else:
            text += "."
        lines.append(text)
    if verdict is not None and tech_score is not None:
        gap_text = f" و قیمت {gap * 100:+.1f}٪ با میانگین ۲۰۰روزه فاصله دارد" if gap is not None else ""
        lines.append(
            f"روند S&P 500 «{verdict}» است ({tech_score} شرط از ۴ شرط فنی برقرار است){gap_text}."
        )
    if vix is not None:
        if vix >= 25:
            lines.append(f"نوسان بازار بالا است (VIX برابر {vix:.1f})؛ نوسان‌های شدید قیمت محتمل است.")
        elif vix >= 18:
            lines.append(f"نوسان بازار متوسط است (VIX برابر {vix:.1f}).")
        else:
            lines.append(
                f"نوسان بازار پایین است (VIX برابر {vix:.1f})؛ آرامش بازار می‌تواند ناگهان تمام شود."
            )
    return lines


def inversion_episodes(
    spread_2y: pd.Series,
    usrec: pd.Series | None = None,
    spy: pd.Series | None = None,
    start_year: int = 1990,
) -> dict:
    """Find yield-curve inversion episodes and what happened afterwards.

    Runs of at least 10 trading days with a negative 5-day mean of the 10y-2y
    spread count as one episode; runs closer than 20 trading days are merged.
    For every episode the function checks whether a recession (USREC) started
    within 24 months and how the S&P 500 did over the next 12 and 24 months.
    """
    spread = spread_2y.astype(float).dropna()
    if spread.empty:
        return {"rows": [], "summary": "", "decided": 0, "hits": 0}
    smooth = spread.rolling(5).mean().dropna()
    dates = smooth.index
    flags = (smooth < 0).to_numpy()
    runs: list[list[int]] = []
    begin = None
    for i, flag in enumerate(flags):
        if flag and begin is None:
            begin = i
        elif not flag and begin is not None:
            runs.append([begin, i - 1])
            begin = None
    if begin is not None:
        runs.append([begin, len(flags) - 1])
    merged: list[list[int]] = []
    for run in runs:
        if merged and run[0] - merged[-1][1] <= 20:
            merged[-1][1] = run[1]
        else:
            merged.append(run)

    month_start = pd.Timestamp(f"{start_year}-01-01")
    rec = usrec.astype(float).dropna() if usrec is not None else pd.Series(dtype=float)
    rec_months = list(rec[rec > 0.5].index)
    prices = spy.astype(float).dropna() if spy is not None else pd.Series(dtype=float)
    rows: list[dict] = []

    for a, b in merged:
        if b - a + 1 < 10:
            continue
        window_start, window_end = dates[a], dates[b]
        if window_end < month_start:
            continue
        raw = spread.loc[max(window_start - pd.Timedelta(days=7), spread.index[0]): window_end]
        negatives = raw[raw < 0]
        start = negatives.index[0] if len(negatives) else window_start
        if start < month_start:
            continue
        ongoing = b == len(flags) - 1
        end = None if ongoing else window_end
        depth = float(raw.min())

        recession_hit: bool | None = None
        months_to: int | None = None
        if len(rec):
            active = False
            before = rec[(rec > 0.5) & (rec.index <= start)]
            if len(before):
                active = (start - before.index[-1]).days <= 45
            if not active:
                after = [m for m in rec_months if start < m <= start + pd.DateOffset(months=24)]
                recession_hit = bool(after)
                if after:
                    months_to = int((after[0].year - start.year) * 12 + (after[0].month - start.month))

        ret12 = None
        max_drawdown = None
        if len(prices):
            base_pos = int(prices.index.searchsorted(start, side="right")) - 1
            if base_pos >= 0:
                base_date = prices.index[base_pos]
                base_price = float(prices.iloc[base_pos])
                target12 = base_date + pd.DateOffset(months=12)
                if target12 <= prices.index[-1]:
                    pos = int(prices.index.searchsorted(target12, side="right")) - 1
                    ret12 = (float(prices.iloc[pos]) / base_price - 1) * 100
                target24 = base_date + pd.DateOffset(months=24)
                if target24 <= prices.index[-1]:
                    pos2 = int(prices.index.searchsorted(target24, side="right")) - 1
                    max_drawdown = (float(prices.iloc[base_pos: pos2 + 1].min()) / base_price - 1) * 100

        rows.append(
            {
                "شروع وارونگی": start.strftime("%Y-%m-%d"),
                "پایان وارونگی": "در جریان" if ongoing else end.strftime("%Y-%m-%d"),
                "روزهای وارونه": int(((spread.index[-1] if ongoing else end) - start).days),
                "کمترین اسپرد": round(depth, 2),
                "رکود تا ۲ سال بعد": "—" if recession_hit is None else ("بله" if recession_hit else "خیر"),
                "فاصله تا رکود (ماه)": months_to,
                "بازده S&P تا ۱۲ ماه ٪": None if ret12 is None else round(ret12, 1),
                "بیشترین افت S&P تا ۲ سال ٪": None if max_drawdown is None else round(max_drawdown, 1),
            }
        )

    decided = [row for row in rows if row["رکود تا ۲ سال بعد"] in {"بله", "خیر"}]
    hits = [row for row in decided if row["رکود تا ۲ سال بعد"] == "بله"]
    months = [row["فاصله تا رکود (ماه)"] for row in hits if row["فاصله تا رکود (ماه)"] is not None]
    returns = [row["بازده S&P تا ۱۲ ماه ٪"] for row in rows if row["بازده S&P تا ۱۲ ماه ٪"] is not None]
    drawdowns = [
        row["بیشترین افت S&P تا ۲ سال ٪"]
        for row in rows
        if row["بیشترین افت S&P تا ۲ سال ٪"] is not None
    ]
    summary = f"از {len(decided)} بار وارونگی از سال {start_year}"
    if decided:
        rate = 100 * len(hits) / len(decided)
        summary += f"، در {len(hits)} مورد ({rate:.0f}٪) رکود تا دو سال بعد شروع شده است."
    else:
        summary += "."
    if months:
        summary += f" میانه‌ی فاصله‌ی وارونگی تا شروع رکود {np.median(months):.0f} ماه بوده است."
    if returns:
        summary += f" میانه‌ی بازده یک‌ساله‌ی S&P 500 پس از شروع وارونگی {np.median(returns):+.1f}٪ بوده است."
    if drawdowns:
        summary += (
            f" میانه‌ی بیشترین افت S&P 500 در دو سال بعد {np.median(drawdowns):+.1f}٪ بوده است."
        )
    return {"rows": rows, "summary": summary, "decided": len(decided), "hits": len(hits)}


# ---------------------------------------------------------------------------
# Fundamentals
# ---------------------------------------------------------------------------


def _compact_money(value: float, currency: str = "") -> str:
    unit = {"USD": "دلار", "JPY": "ین", "EUR": "یورو", "GBP": "پوند", "": ""}.get(currency, currency)
    if abs(value) >= 1e12:
        text = f"{value / 1e12:.2f} تریلیون"
    elif abs(value) >= 1e9:
        text = f"{value / 1e9:.1f} میلیارد"
    elif abs(value) >= 1e6:
        text = f"{value / 1e6:.1f} میلیون"
    else:
        text = f"{value:,.0f}"
    return f"{text} {unit}".strip()


def own_valuation(info: dict) -> dict:
    """Estimate a fair value per share from the company's own numbers.

    Three simple methods are combined: the Graham number, earnings power
    (earnings per share times a P/E set by growth), and a five-year DCF of
    free cash flow per share. No analyst target or rating is used.
    """
    info = info or {}
    price = _number(info.get("currentPrice")) or _number(info.get("regularMarketPrice"))
    eps_trailing = _number(info.get("trailingEps"))
    eps_forward = _number(info.get("forwardEps"))
    book = _number(info.get("bookValue"))
    if book is None and price:
        price_to_book = _number(info.get("priceToBook"))
        if price_to_book and price_to_book > 0:
            book = price / price_to_book
    growth = _number(info.get("earningsGrowth"))
    if growth is None:
        growth = _number(info.get("revenueGrowth"))
    methods: list[dict] = []
    if eps_trailing and eps_trailing > 0 and book and book > 0:
        methods.append(
            {
                "روش": "عدد گراهام",
                "ارزش هر سهم": math.sqrt(22.5 * eps_trailing * book),
                "توضیح": "ریشه‌ی ۲۲٫۵ ضربدر سود هر سهم و ارزش دفتری هر سهم",
            }
        )
    eps = eps_forward if eps_forward and eps_forward > 0 else eps_trailing
    if eps and eps > 0:
        g = growth if growth is not None else 0.05
        fair_pe = min(max(g * 100, 8.0), 30.0)
        methods.append(
            {
                "روش": "سود هر سهم ضربدر P/E منطقی",
                "ارزش هر سهم": eps * fair_pe,
                "توضیح": (
                    f"سود هر سهم {eps:,.2f} ضربدر P/E برابر {fair_pe:.0f}"
                    f" (P/E بر پایه‌ی رشد {g * 100:+.1f}٪ سود)"
                ),
            }
        )
    free_cash = _number(info.get("freeCashflow"))
    shares = _number(info.get("sharesOutstanding"))
    if free_cash and shares and free_cash > 0 and shares > 0:
        per_share = free_cash / shares
        rate, terminal, years = 0.09, 0.025, 5
        base_growth = growth if growth is not None else 0.05
        first = min(max(base_growth, 0.0), 0.20)
        present = sum(per_share * (1 + first) ** t / (1 + rate) ** t for t in range(1, years + 1))
        end = per_share * (1 + first) ** years
        terminal_value = end * (1 + terminal) / (rate - terminal) / (1 + rate) ** years
        methods.append(
            {
                "روش": "جریان نقد آزاد تنزیل‌شده (DCF ساده)",
                "ارزش هر سهم": present + terminal_value,
                "توضیح": (
                    f"جریان نقد آزاد هر سهم {per_share:,.2f}، رشد {first * 100:.0f}٪ برای {years} سال،"
                    f" رشد پایدار {terminal * 100:.1f}٪ و نرخ تنزیل {rate * 100:.0f}٪"
                ),
            }
        )
    values = [item["ارزش هر سهم"] for item in methods]
    fair = float(np.median(values)) if values else None
    margin = (fair / price - 1) if fair is not None and price and price > 0 else None
    return {
        "methods": methods,
        "fair": fair,
        "low": float(min(values)) if values else None,
        "high": float(max(values)) if values else None,
        "price": price,
        "margin": margin,
    }


def fundamental_view(info: dict) -> dict:
    """Score a company on five own fundamental conditions and list key ratios.

    The decision comes from the company's numbers and the fair value estimated
    in `own_valuation`; analyst targets and ratings are not used.
    """
    info = info or {}
    margin = _number(info.get("profitMargins"))
    roe = _number(info.get("returnOnEquity"))
    growth = _number(info.get("revenueGrowth"))
    earnings_growth = _number(info.get("earningsGrowth"))
    debt = _number(info.get("debtToEquity"))
    forward_pe = _number(info.get("forwardPE"))
    trailing_pe = _number(info.get("trailingPE"))
    peg = _number(info.get("pegRatio"))
    price_to_sales = _number(info.get("priceToSalesTrailing12Months"))
    ev_ebitda = _number(info.get("enterpriseToEbitda"))
    current_ratio = _number(info.get("currentRatio"))
    quick_ratio = _number(info.get("quickRatio"))
    roa = _number(info.get("returnOnAssets"))
    price = _number(info.get("currentPrice")) or _number(info.get("regularMarketPrice"))
    valuation = own_valuation(info)
    fair = valuation["fair"]
    safety = valuation["margin"]

    conditions: list[tuple[str, bool]] = []
    if margin is not None or roe is not None:
        ok = (roe is None or roe >= 0.12) and (margin is None or margin > 0)
        conditions.append(("سودآوری و کیفیت (ROE بالای ۱۲٪)", bool(ok)))
    if growth is not None:
        ok = growth > 0 and (earnings_growth is None or earnings_growth >= 0)
        conditions.append(("رشد درآمد و سود", bool(ok)))
    if debt is not None:
        conditions.append(("بدهی سالم (زیر ۱۵۰٪)", bool(0 <= debt < 150)))
    if trailing_pe is not None or forward_pe is not None or peg is not None:
        pe_use = forward_pe if forward_pe is not None else trailing_pe
        ok = (pe_use is not None and 0 < pe_use < 30) or (peg is not None and 0 < peg <= 1.5)
        conditions.append(("قیمت منطقی (P/E زیر ۳۰ یا PEG حداکثر ۱٫۵)", bool(ok)))
    if current_ratio is not None:
        conditions.append(("نقدینگی سالم (نسبت جاری بالای ۱)", bool(current_ratio >= 1)))
    if fair is not None and price and price > 0:
        conditions.append(("قیمت زیر ارزش منصفانه", bool(price < fair)))
        conditions.append(("حاشیه امنیت بالای ۱۵٪", bool(safety is not None and safety >= 0.15)))

    available = len(conditions)
    passed = sum(1 for _, ok in conditions if ok)
    score_pct = 100 * passed / available if available else None

    metrics: list[tuple[str, str]] = []
    name = info.get("longName") or info.get("shortName")
    if name:
        metrics.append(("نام", str(name)))
    kind = QUOTE_TYPE_LABELS.get(str(info.get("quoteType") or "").upper(), "")
    sector = info.get("sector") or info.get("category") or ""
    industry = info.get("industry") or ""
    if kind or sector:
        detail = " / ".join(part for part in (kind, str(sector), str(industry)) if part)
        metrics.append(("نوع", detail))
    market_cap = _number(info.get("marketCap"))
    if market_cap is not None:
        metrics.append(("ارزش بازار", _compact_money(market_cap, str(info.get("currency") or ""))))
    if trailing_pe is not None:
        metrics.append(("P/E", f"{trailing_pe:.1f}"))
    if forward_pe is not None:
        metrics.append(("P/E آینده", f"{forward_pe:.1f}"))
    if peg is not None:
        metrics.append(("PEG (P/E تقسیم بر رشد سود)", f"{peg:.2f}"))
    if price_to_sales is not None:
        metrics.append(("P/S (قیمت به فروش)", f"{price_to_sales:.2f}"))
    if ev_ebitda is not None:
        metrics.append(("EV/EBITDA", f"{ev_ebitda:.1f}"))
    price_to_book = _number(info.get("priceToBook"))
    if price_to_book is not None:
        metrics.append(("P/B", f"{price_to_book:.2f}"))
    if roe is not None:
        metrics.append(("بازده حقوق صاحبان (ROE)", f"{roe * 100:.1f}%"))
    if roa is not None:
        metrics.append(("بازده دارایی‌ها (ROA)", f"{roa * 100:.1f}%"))
    if margin is not None:
        metrics.append(("حاشیه سود خالص", f"{margin * 100:.1f}%"))
    if growth is not None:
        metrics.append(("رشد درآمد", f"{growth * 100:+.1f}%"))
    if earnings_growth is not None:
        metrics.append(("رشد سود", f"{earnings_growth * 100:+.1f}%"))
    if debt is not None:
        metrics.append(("بدهی به حقوق صاحبان", f"{debt:.0f}%"))
    if current_ratio is not None:
        metrics.append(("نسبت جاری (دارایی به بدهی کوتاه‌مدت)", f"{current_ratio:.2f}"))
    if quick_ratio is not None:
        metrics.append(("نسبت سریع", f"{quick_ratio:.2f}"))
    free_cash = _number(info.get("freeCashflow"))
    market_cap = _number(info.get("marketCap"))
    if free_cash is not None and market_cap and market_cap > 0:
        metrics.append(("بازده جریان نقد آزاد", f"{free_cash / market_cap * 100:.1f}%"))
        if free_cash > 0:
            metrics.append(("P/FCF (قیمت به جریان نقد آزاد)", f"{market_cap / free_cash:.1f}"))
    dividend = _number(info.get("dividendYield"))
    if dividend is not None:
        metrics.append(("بازده سود نقدی", f"{dividend:.2f}%"))
    beta = _number(info.get("beta"))
    if beta is not None:
        metrics.append(("بتا", f"{beta:.2f}"))
    eps_trailing = _number(info.get("trailingEps"))
    if eps_trailing is not None:
        metrics.append(("سود هر سهم", f"{eps_trailing:,.2f}"))
    if fair is not None:
        range_text = ""
        if valuation["low"] is not None and valuation["high"] is not None:
            range_text = f" (بازه‌ی روش‌ها {valuation['low']:,.2f} تا {valuation['high']:,.2f})"
        metrics.append(("ارزش منصفانه (برآورد خودمان)", f"{fair:,.2f}{range_text}"))
    if safety is not None:
        metrics.append(("حاشیه امنیت نسبت به ارزش منصفانه", f"{safety * 100:+.1f}%"))

    return {
        "conditions": conditions,
        "available": available,
        "passed": passed,
        "score_pct": score_pct,
        "metrics": metrics,
        "fair": fair,
        "margin": safety,
        "valuation": valuation,
        "methods": valuation["methods"],
    }


def trade_plan(
    frame: pd.DataFrame,
    fund: dict | None = None,
    macro_risk: float | None = None,
    composite_label: str | None = None,
) -> dict:
    """Buy-floor, stop and sell-top levels for one symbol.

    Supports come from the estimated fair value (with a margin of safety), the
    200-day mean and the 52-week and 3-month lows. Targets come from the fair
    value and the 52-week high. ATR sets the stop distance.
    """
    close = frame["close"].astype(float).dropna()
    if len(close) < 30:
        return {"levels": [], "zone": "نامشخص", "summary": "", "cautions": []}
    last = frame.iloc[-1]
    price = float(last["close"])
    atr = _number(last.get("atr"))
    if atr is None or atr <= 0:
        atr = price * 0.02
    year = close.tail(252)
    high52, low52 = float(year.max()), float(year.min())
    sma200 = _number(last.get("sma200"))
    rsi = _number(last.get("rsi"))
    fair = _number((fund or {}).get("fair"))
    margin = (fair / price - 1) if fair and price > 0 else None

    support_map: dict[float, tuple[str, float]] = {}
    if fair and fair > 0:
        support_map[round(fair * 0.85, 4)] = ("ارزش منصفانه با ۱۵٪ حاشیه امنیت", fair * 0.85)
    if sma200 and sma200 > 0:
        support_map[round(sma200, 4)] = ("میانگین ۲۰۰روزه", sma200)
    support_map[round(low52, 4)] = ("کف ۵۲ هفته", low52)
    low3m = float(close.tail(63).min())
    support_map[round(low3m, 4)] = ("کف ۳ ماهه", low3m)
    supports = sorted(support_map.values(), key=lambda item: -item[1])
    below = [item for item in supports if item[1] < price * 0.999]

    in_value = bool(fair and price <= fair * 0.9)
    if in_value:
        buy1 = price
        buy2 = below[0][1] if below and below[0][1] < price * 0.97 else price - 2 * atr
        stop = min(buy2 - 1.5 * atr, price - 3.5 * atr)
    else:
        buy1 = below[0][1] if below else price - 1.5 * atr
        lower = [item for item in below if item[1] < buy1 * 0.995]
        buy2 = lower[0][1] if lower else buy1 - 1.5 * atr
        stop = buy2 - 1.5 * atr

    target_map: dict[float, tuple[str, float]] = {}
    if fair and fair > 0:
        target_map[round(fair, 4)] = ("ارزش منصفانه", fair)
        target_map[round(fair * 1.15, 4)] = ("ارزش منصفانه با ۱۵٪ رشد", fair * 1.15)
    target_map[round(high52, 4)] = ("سقف ۵۲ هفته", high52)
    targets = sorted(target_map.values(), key=lambda item: item[1])
    above = [item for item in targets if item[1] > price * 1.02]
    sell1 = above[0][1] if above else max(high52, fair * 1.15 if fair else 0.0)
    if sell1 <= price * 1.02:
        sell1 = price * 1.1
    higher = [item for item in targets if item[1] > sell1 * 1.02]
    sell2 = higher[-1][1] if higher else sell1 * 1.1
    trailing = max(float(close.tail(60).max()) - 2 * atr, stop)

    if in_value or price <= buy1 * 1.01:
        zone = "ناحیه خرید"
    elif price >= sell1 * 0.99:
        zone = "ناحیه فروش"
    elif rsi is not None and rsi >= 75:
        zone = "اشباع خرید"
    else:
        zone = "میانه — صبر"

    levels = [
        {"عنوان": "ناحیه خرید ۱" + (" (قیمت فعلی)" if in_value else ""), "قیمت": round(buy1, 2), "نقش": "خرید پله‌ی اول"},
        {"عنوان": "ناحیه خرید ۲ (کف)", "قیمت": round(buy2, 2), "نقش": "خرید پله‌ی دوم"},
        {"عنوان": "حد ضرر", "قیمت": round(stop, 2), "نقش": "خروج اگر قیمت زیر آن بسته شد"},
        {"عنوان": "هدف فروش ۱", "قیمت": round(sell1, 2), "نقش": "برداشت بخشی از سود"},
        {"عنوان": "هدف فروش ۲ (سقف)", "قیمت": round(sell2, 2), "نقش": "فروش نهایی"},
        {"عنوان": "حد ضرر متحرک", "قیمت": round(trailing, 2), "نقش": "بالا بردن حد ضرر با رشد قیمت"},
    ]
    for row in levels:
        row["فاصله از قیمت فعلی ٪"] = round((row["قیمت"] / price - 1) * 100, 1)

    parts = []
    if fair:
        parts.append(f"ارزش منصفانه‌ی برآوردی {fair:,.2f} است و قیمت فعلی {margin * 100:+.1f}٪ با آن فاصله دارد.")
    parts.append(
        f"ناحیه‌ی خرید پله‌ای {buy1:,.2f} و {buy2:,.2f}، حد ضرر {stop:,.2f}،"
        f" و هدف‌های فروش {sell1:,.2f} و {sell2:,.2f} است."
    )
    cautions: list[str] = []
    if composite_label == "منفی":
        cautions.append("امتیاز کلی نماد منفی است؛ تا بهتر شدن روند یا رسیدن قیمت به کف، شتاب نکنید.")
    if macro_risk is not None and macro_risk >= 65:
        cautions.append("ریسک رکود بالا است؛ حجم خرید را کم و پله‌ای کنید.")
    if rsi is not None and rsi >= 70 and zone != "ناحیه فروش":
        cautions.append("آر‌اس‌آی بالای ۷۰ است؛ خرید در این نقطه ریسک برگشت دارد.")
    if in_value and composite_label == "مثبت":
        parts.append("قیمت در ناحیه‌ی ارزش و امتیاز کلی مثبت است؛ این وضعیت با هدف خرید در کف هم‌خوان است.")
    return {
        "price": price,
        "fair": fair,
        "margin": margin,
        "zone": zone,
        "buy1": buy1,
        "buy2": buy2,
        "stop": stop,
        "sell1": sell1,
        "sell2": sell2,
        "trailing": trailing,
        "atr": atr,
        "high52": high52,
        "low52": low52,
        "levels": levels,
        "summary": " ".join(parts),
        "cautions": cautions,
    }


# ---------------------------------------------------------------------------
# News tone
# ---------------------------------------------------------------------------

POSITIVE_WORDS = {
    "beat", "beats", "surge", "surges", "surged", "jump", "jumps", "jumped", "rally", "rallies",
    "rallied", "rise", "rises", "rising", "rose", "gain", "gains", "gained", "growth", "grew",
    "strong", "stronger", "upgrade", "upgraded", "upgrades", "outperform", "profit", "profits",
    "record", "wins", "win", "won", "boost", "boosts", "boosted", "raise", "raised", "raises",
    "buyback", "approval", "approved", "approves", "partnership", "expands", "expansion",
    "breakthrough", "soar", "soars", "soared", "tops", "optimistic", "bullish", "recovery",
    "rebound", "rebounds", "rebounded", "upside", "outlook", "dividend", "higher", "best",
    "success", "successful", "accelerate", "accelerates", "momentum", "robust", "demand",
}
NEGATIVE_WORDS = {
    "miss", "misses", "missed", "plunge", "plunges", "plunged", "drop", "drops", "dropped",
    "fall", "falls", "fell", "slump", "slumps", "slumped", "downgrade", "downgraded", "downgrades",
    "underperform", "weak", "weaker", "weakness", "loss", "losses", "layoff", "layoffs", "cut",
    "cuts", "cutting", "lawsuit", "probe", "investigation", "recall", "bankruptcy", "recession",
    "warning", "warns", "warned", "sink", "sinks", "sank", "crash", "crashes", "crashed", "fraud",
    "fine", "fined", "strike", "strikes", "tumble", "tumbles", "tumbled", "slide", "slides",
    "slid", "decline", "declines", "declined", "fear", "fears", "selloff", "bearish", "slowdown",
    "delay", "delays", "delayed", "halt", "halts", "shortage", "risk", "risks", "concern",
    "concerns", "pressure", "lower", "worst", "crisis", "trouble", "slashes", "slashed", "defect",
}
STRONG_WORDS = {
    "plunge", "plunges", "plunged", "crash", "crashes", "crashed", "surge", "surges", "surged",
    "soar", "soars", "soared", "bankruptcy", "fraud", "halt", "halts", "downgrade", "downgraded",
    "upgrade", "upgraded", "record", "beat", "beats", "miss", "misses", "missed", "tumble",
    "tumbles", "tumbled", "slump", "slumps", "slumped", "crisis", "default", "emergency", "ban",
    "bans", "sanctions", "tariff", "tariffs", "war", "attack", "recession", "layoffs", "lawsuit",
}
# category label, keywords, importance weight, expected market horizon
NEWS_CATEGORIES = (
    ("نرخ بهره و فدرال رزرو", {"fed", "federal", "fomc", "powell", "rate", "rates", "hike", "cut", "yield", "yields", "treasury", "treasuries", "central", "ecb", "boj", "bond", "bonds", "liquidity"}, 1.5, "۲ تا ۸ هفته"),
    ("تورم", {"inflation", "cpi", "ppi", "pce", "prices", "price", "deflation", "stagflation", "breakeven"}, 1.4, "۳ تا ۶ هفته"),
    ("اشتغال", {"jobs", "payrolls", "payroll", "unemployment", "claims", "hiring", "hires", "layoffs", "wages", "labor", "labour", "employment"}, 1.3, "۲ تا ۴ هفته"),
    ("تعرفه و تجارت", {"tariff", "tariffs", "trade", "china", "chinese", "export", "exports", "import", "imports", "sanctions", "embargo", "shipping", "supply"}, 1.4, "۳ تا ۸ هفته"),
    ("انرژی و ژئوپلیتیک", {"oil", "opec", "crude", "gas", "energy", "war", "attack", "missile", "strait", "pipeline", "geopolitical", "iran", "russia", "ukraine", "israel", "gaza"}, 1.3, "۱ تا ۴ هفته"),
    ("سود و درآمد شرکت", {"earnings", "revenue", "guidance", "profit", "profits", "eps", "quarter", "quarterly", "results", "forecast", "outlook", "sales", "margin", "margins"}, 1.2, "۱ تا ۳ هفته"),
    ("رگولاتوری و حقوقی", {"lawsuit", "probe", "investigation", "antitrust", "fine", "fined", "recall", "ban", "regulator", "regulators", "sec", "court", "settlement", "class"}, 1.1, "۱ تا ۴ هفته"),
    ("محصول و قرارداد", {"launch", "launches", "product", "chip", "chips", "approval", "approved", "partnership", "contract", "deal", "acquisition", "buyout", "merger", "ai", "software", "factory"}, 1.0, "۳ تا ۱۵ روز"),
)
DEFAULT_CATEGORY = ("عمومی", 0.7, "۱ تا ۵ روز")
_WORD_RE = re.compile(r"[a-z]+")


def _hits(text: str) -> tuple[int, int]:
    """Tone hits; strong words count twice."""
    words = _WORD_RE.findall((text or "").lower())
    positive = sum(1 + (word in STRONG_WORDS) for word in words if word in POSITIVE_WORDS)
    negative = sum(1 + (word in STRONG_WORDS) for word in words if word in NEGATIVE_WORDS)
    return positive, negative


def _category(text: str) -> tuple[str, float, str]:
    words = set(_WORD_RE.findall((text or "").lower()))
    best, best_hits = DEFAULT_CATEGORY, 0
    for label, keywords, weight, horizon in NEWS_CATEGORIES:
        hits = len(words & keywords)
        if hits > best_hits:
            best, best_hits = (label, weight, horizon), hits
    return best


def _age_hours(iso: str, now: datetime) -> float | None:
    raw = str(iso or "").strip()
    if not raw:
        return None
    for parse in (
        lambda: datetime.fromisoformat(raw.replace("Z", "+00:00")),
        lambda: parsedate_to_datetime(raw),
    ):
        try:
            moment = parse()
        except (TypeError, ValueError):
            continue
        if moment.tzinfo is None:
            moment = moment.replace(tzinfo=timezone.utc)
        return (now - moment).total_seconds() / 3600
    return None


def analyze_news(items: list[dict], now: datetime | None = None) -> dict:
    """Weight every headline by tone, topic and age, then score the news flow.

    tone comes from a keyword lexicon (strong words count twice); the topic sets
    how much a piece of news usually moves markets and how long its effect
    lasts; older news fades out. The result keeps the old fields so the other
    panels keep working.
    """
    moment = now or datetime.now(timezone.utc)
    analyzed = []
    pos_total = 0
    neg_total = 0
    weighted_tone = 0.0
    weight_sum = 0.0
    impacts: list[float] = []
    for item in items:
        title_pos, title_neg = _hits(item.get("title", ""))
        summary_pos, summary_neg = _hits(item.get("summary", "")[:600])
        positive = 2 * title_pos + summary_pos
        negative = 2 * title_neg + summary_neg
        diff = positive - negative
        if diff > 0:
            tone, label = 1, "مثبت"
        elif diff < 0:
            tone, label = -1, "منفی"
        else:
            tone, label = 0, "خنثی"
        category, category_weight, horizon = _category(f"{item.get('title', '')} {item.get('summary', '')}")
        age = _age_hours(item.get("published", ""), moment)
        decay = 0.6 if age is None else math.exp(-max(age, 0.0) / 36.0)
        intensity = positive + negative
        base = 100 * (1 - math.exp(-intensity / 3.2))
        source_weight = float(item.get("source_weight") or 1.0)
        impact = min(100.0, base * (0.35 + 0.35 * category_weight) * (0.35 + 0.65 * decay) * source_weight)
        weight = (impact + 3.0) * (0.4 + 0.6 * decay)
        weighted_tone += tone * weight
        weight_sum += weight
        impacts.append(impact)
        pos_total += positive
        neg_total += negative
        analyzed.append(
            {
                **item,
                "tone": tone,
                "label": label,
                "positive": positive,
                "negative": negative,
                "impact": round(impact),
                "signed_impact": round(impact * tone),
                "category": category,
                "horizon": horizon,
            }
        )
    score = max(-1.0, min(1.0, weighted_tone / weight_sum)) if weight_sum else 0.0
    if score > 0.12:
        label = "مثبت"
    elif score < -0.12:
        label = "منفی"
    else:
        label = "خنثی"
    top = sorted(impacts, reverse=True)[:5]
    return {
        "items": analyzed,
        "score": score,
        "label": label,
        "count": len(analyzed),
        "positive": pos_total,
        "negative": neg_total,
        "impact_index": round(min(100.0, sum(top) / 3.0)),
        "top_impact": round(top[0]) if top else 0,
    }


def top_news(analysis: dict, limit: int = 10, per_source: int = 2) -> list[dict]:
    """Highest-impact headlines with a cap per source, so one feed cannot fill the list."""
    ranked = sorted(analysis.get("items") or [], key=lambda item: -item.get("impact", 0))
    chosen: list[dict] = []
    counts: dict[str, int] = {}
    for item in ranked:
        source = str(item.get("publisher") or "")
        if counts.get(source, 0) >= per_source:
            continue
        counts[source] = counts.get(source, 0) + 1
        chosen.append(item)
        if len(chosen) >= limit:
            break
    return chosen


def relative_time(iso: str) -> str:
    if not iso:
        return ""
    try:
        moment = datetime.fromisoformat(iso.replace("Z", "+00:00"))
    except ValueError:
        return ""
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    minutes = int((datetime.now(timezone.utc) - moment).total_seconds() // 60)
    if minutes < 0:
        return "همین حالا"
    if minutes < 60:
        return f"{minutes} دقیقه پیش"
    hours = minutes // 60
    if hours < 24:
        return f"{hours} ساعت پیش"
    days = hours // 24
    if days < 30:
        return f"{days} روز پیش"
    return moment.strftime("%Y-%m-%d")


# ---------------------------------------------------------------------------
# Composite verdict
# ---------------------------------------------------------------------------


def composite_score(
    technical_pct: float | None,
    fundamental_pct: float | None,
    news_score: float | None,
    macro_risk: float | None,
    intermarket_pct: float | None = None,
) -> dict:
    """Weighted 0-100 verdict; missing parts drop out and the rest is reweighted."""
    raw = [
        ("فنی", technical_pct),
        ("بنیادی", fundamental_pct),
        ("اخبار", None if news_score is None else (float(news_score) + 1) / 2 * 100),
        ("محیط کلان", None if macro_risk is None else 100 - float(macro_risk)),
        ("رابطه بازار", intermarket_pct),
    ]
    parts = [(name, float(value), COMPOSITE_WEIGHTS[name]) for name, value in raw if value is not None]
    if not parts:
        return {"score": None, "label": "نامشخص", "parts": []}
    weight_sum = sum(weight for _, _, weight in parts)
    total = sum(value * weight for _, value, weight in parts) / weight_sum
    if total >= 62:
        label = "مثبت"
    elif total >= 45:
        label = "خنثی"
    else:
        label = "منفی"
    breakdown = [
        {
            "جزء": name,
            "امتیاز (۰–۱۰۰)": round(value, 1),
            "وزن ٪": round(weight / weight_sum * 100, 0),
            "سهم در امتیاز کل": round(value * weight / weight_sum, 1),
        }
        for name, value, weight in parts
    ]
    return {"score": total, "label": label, "parts": breakdown}


# ---------------------------------------------------------------------------
# Analog forecast
# ---------------------------------------------------------------------------


def analog_forecast(close: pd.Series, horizon: int, neighbors: int = 60) -> dict | None:
    """Project the next `horizon` trading days from the most similar past setups.

    Each past day is described by its gap to the 200-day mean, RSI, and 60-day
    momentum. The nearest setups to today's values give a set of forward price
    paths; their quantiles form the forecast fan.
    """
    close = close.astype(float).dropna()
    count = len(close)
    if count < 320 + horizon:
        return None
    frame = indicators(close)
    features = pd.DataFrame(
        {
            "gap": close / frame["sma200"] - 1,
            "rsi": frame["rsi"] / 100,
            "momentum": close / close.shift(60) - 1,
        }
    ).dropna()
    if len(features) < 120 + horizon:
        return None
    spread = features.std().replace(0, 1)
    z = (features - features.mean()) / spread
    current = z.iloc[-1].to_numpy()
    positions = close.index.get_indexer(features.index)
    keep = (positions >= 0) & (positions + horizon <= count - 1)
    history = z.iloc[keep]
    history_positions = positions[keep]
    if len(history) < 30:
        return None
    distances = np.sqrt(((history.to_numpy() - current) ** 2).sum(axis=1))
    k = min(neighbors, len(distances))
    nearest = np.argpartition(distances, k - 1)[:k]
    values = close.to_numpy()
    price = float(values[-1])
    paths = np.array(
        [values[pos: pos + horizon + 1] / values[pos] for pos in history_positions[nearest]]
    )
    levels = paths * price
    quantiles = {p: np.percentile(levels, p, axis=0) for p in (10, 25, 50, 75, 90)}
    end_returns = paths[:, -1] - 1
    future_dates = pd.bdate_range(close.index[-1] + pd.Timedelta(days=1), periods=horizon)
    return {
        "price": price,
        "as_of": close.index[-1],
        "future_dates": future_dates,
        "p10": quantiles[10],
        "p25": quantiles[25],
        "median": quantiles[50],
        "p75": quantiles[75],
        "p90": quantiles[90],
        "prob_up": float((end_returns > 0).mean()),
        "neighbors": int(k),
        "median_return": float(quantiles[50][-1] / price - 1),
        "p10_return": float(quantiles[10][-1] / price - 1),
        "p90_return": float(quantiles[90][-1] / price - 1),
    }


def fan_frame(close: pd.Series, forecast: dict, history_days: int = 120) -> pd.DataFrame:
    """Rows for the fan chart: past prices plus the quantile bands of the forecast."""
    history = close.astype(float).dropna().tail(history_days)
    price = forecast["price"]
    rows: list[dict] = [
        {"date": moment.strftime("%Y-%m-%d"), "price": round(float(value), 2)}
        for moment, value in history.items()
    ]
    if rows:
        rows[-1].update(low10=price, width10=0.0, low25=price, width25=0.0, median=price)
    for i, moment in enumerate(forecast["future_dates"]):
        low10 = float(forecast["p10"][i])
        low25 = float(forecast["p25"][i])
        rows.append(
            {
                "date": moment.strftime("%Y-%m-%d"),
                "price": None,
                "low10": round(low10, 2),
                "width10": round(float(forecast["p90"][i]) - low10, 2),
                "low25": round(low25, 2),
                "width25": round(float(forecast["p75"][i]) - low25, 2),
                "median": round(float(forecast["median"][i]), 2),
            }
        )
    frame = pd.DataFrame(rows)
    for column in ("price", "low10", "width10", "low25", "width25", "median"):
        frame[column] = frame[column].astype(object).where(frame[column].notna(), None)
    return frame
