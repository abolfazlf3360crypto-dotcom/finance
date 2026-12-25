"""Local assistant: answers from the dashboard's own data without an API key.

A small rule-based helper. It finds the intent of the Persian question and
builds the answer from the same numbers the panels show. For open-ended
analysis a real model is still better: connect an API key in the AI tab.
"""

from __future__ import annotations

import re

import deep_analysis as deep
import intelligence as intel
import market_data as md
import paper_lab
from settings_tools import load_watchlist


def _normalize(text: str) -> str:
    text = (text or "").lower().replace("ي", "ی").replace("ك", "ک").replace("\u200c", "")
    return text


def _has(text: str, words: tuple[str, ...]) -> bool:
    return any(word in text for word in words)


def _pick_symbol(question: str, symbol: str | None) -> str | None:
    lowered = (question or "").lower()
    for item in load_watchlist():
        if re.search(rf"(?<![a-z0-9]){re.escape(item.lower())}(?![a-z0-9])", lowered):
            return item
    return symbol


def _backtest_answer(symbol: str) -> str:
    import backtest_engine as engine

    data = engine.backtest_methods([symbol], years=5, fee_pct=0.001, initial=100_000.0)
    rows = []
    for method in data["methods"]:
        stats = (data["results"].get(method) or {}).get("stats") or {}
        if stats:
            rows.append((data["labels"].get(method, method), stats))
    if not rows:
        return f"داده‌ی کافی برای بک‌تست {symbol} پیدا نشد."
    rows.sort(key=lambda item: item[1].get("بازده کل ٪") or -999, reverse=True)
    lines = [f"بک‌تست ۵ ساله‌ی حساب دمو روی {symbol} (کارمزد ۰٫۱٪):"]
    for label, stats in rows:
        lines.append(
            f"- {label}: بازده کل {stats.get('بازده کل ٪')}٪، بازده سالانه {stats.get('بازده سالانه ٪')}٪،"
            f" بیشترین افت {stats.get('بیشترین افت ٪')}٪، شارپ {stats.get('شارپ')}، معاملات {stats.get('معاملات')}"
        )
    lines.append("روش اول بیشترین بازده را داشته، ولی افت سرمایه و شارپ را هم بسنج.")
    return "\n".join(lines)


def _paper_answer() -> str:
    summary = paper_lab.summary()
    lines = [
        f"آزمون دائم حساب دمو از {summary['تاریخ_شروع_آزمون']} شروع شده و"
        f" {summary['روزهای_آزمون']} روز کاری را پوشش می‌دهد (آخرین داده {summary['آخرین_داده'] or '—'}).",
        f"وضعیت: {summary.get('وضعیت_آزمون', '')}",
    ]
    pick = summary.get("پیشنهاد_فعلی")
    if pick:
        lines.append(
            f"ستاپ پیشنهادی فعلی: روش «{pick['method_label']}» روی {pick['symbol_text']} —"
            f" شارپ {pick['score']}، بازده {pick['return_pct']}٪. {pick['reason']}"
        )
    ranking = summary.get("رتبه_روش‌ها") or []
    if ranking:
        lines.append("رتبه‌ی روش‌ها:")
        for row in ranking[:5]:
            lines.append(
                f"- {row.get('روش')}: بازده {row.get('بازده کل ٪')}٪، شارپ {row.get('شارپ')}،"
                f" بیشترین افت {row.get('بیشترین افت ٪')}٪، روزهای در بازار {row.get('روزهای در بازار ٪')}٪"
            )
    setups = summary.get("بهترین_ستاپ‌ها") or []
    if setups:
        lines.append("بهترین ستاپ‌های روش و نماد:")
        for row in setups[:4]:
            lines.append(
                f"- {row.get('روش')} روی {row.get('نماد')} ({row.get('وضعیت فعلی')}):"
                f" بازده {row.get('بازده کل ٪')}٪، شارپ {row.get('شارپ')}، معاملات {row.get('معاملات')}"
            )
    elif pick is None:
        lines.append("هنوز داده‌ی کافی برای رتبه‌بندی نیست.")
    return "\n".join(lines)


def _news_answer(symbol: str | None) -> str:
    news = intel.analyze_news(md.load_macro_news())
    lines = [
        "اخبار کلان از چند منبع (فدرال رزرو، بانک مرکزی اروپا، CNBC، MarketWatch و یاهو):"
        f" شاخص تاثیر {news['impact_index']} از ۱۰۰، لحن وزندار {news['score'] * 100:+.0f}، {news['count']} خبر."
    ]
    ranked = intel.top_news(news, limit=5, per_source=2)
    for item in ranked:
        lines.append(
            f"- «{item['title']}» ({item.get('publisher', '')}) — دسته {item.get('category')}،"
            f" لحن {item.get('label')}، اثر {item.get('impact')} از ۱۰۰، افق اثر {item.get('horizon')}"
        )
    if symbol:
        own = intel.analyze_news(md.load_news(symbol))
        if own["count"]:
            lines.append(f"اخبار {symbol}: لحن {own['label']}، شاخص تاثیر {own['impact_index']} از ۱۰۰.")
            for item in sorted(own["items"], key=lambda row: -row.get("impact", 0))[:3]:
                lines.append(f"- «{item['title']}» — اثر {item.get('impact')} از ۱۰۰، {item.get('horizon')}")
        else:
            lines.append(f"خبر تازه‌ای برای {symbol} پیدا نشد.")
    return "\n".join(lines)


def _relation_answer(symbol: str | None) -> str:
    ctx = deep.market_context()
    stats = deep.driver_stats(ctx)
    regime = deep.regime_now(stats)
    lines = [f"رژیم فعلی بازار: {regime['label']}.", *regime["lines"]]
    if symbol:
        close = md.load_close(symbol, "10y")
        info = md.load_info(symbol)
        item = deep.symbol_deep(symbol, close, info, ctx)
        if item["score"] is not None:
            extra = f"، اثر تخمینی ۲۰ روزه {item['expected_20d'] * 100:+.1f}٪" if item["expected_20d"] is not None else ""
            lines.append(f"\nرابطه‌ی {symbol} با محرک‌ها — امتیاز {item['score']:.0f} از ۱۰۰{extra}")
        for line in item["lines"]:
            lines.append(f"- {line}")
        for row in item["betas"][:5]:
            lines.append(
                f"- {row['محرک']}: بتا {row['بتا']}، همبستگی {row['همبستگی']}،"
                f" حرکت ۲۰ روزه محرک {row['حرکت ۲۰ روزه محرک']}، اثر تخمینی {row['اثر تخمینی ۲۰ روزه ٪']:+.2f}٪"
            )
    effects = deep.event_effects(ctx)
    if len(effects):
        spy_col = deep.UNIVERSE["SPY"]
        gold_col = deep.UNIVERSE["GC=F"]
        lines.append("\nالگوی تاریخی روز بعد از رخدادها (میانگین بازده):")
        for _, row in effects.iterrows():
            if row["دفعات"] < 5:
                continue
            lines.append(
                f"- {row['رخداد']} ({int(row['دفعات'])} بار): S&P 500 {row.get(spy_col)}٪، طلا {row.get(gold_col)}٪"
            )
    return "\n".join(lines)


def _valuation_answer(symbol: str, horizon: int) -> str:
    from ai_agent import _symbol_context

    ctx = _symbol_context(symbol, horizon)
    if ctx is None:
        return f"داده‌ی کافی برای {symbol} پیدا نشد."
    fund = ctx["fund"]
    val = (ctx.get("deep") or {}).get("valuation") or {}
    lines = [f"ارزش‌گذاری و بنیادی {symbol}:"]
    wanted = (
        "P/E",
        "P/E آینده",
        "PEG",
        "P/B",
        "P/S",
        "EV/EBITDA",
        "بازده جریان نقد آزاد",
        "P/FCF",
        "بازده دارایی‌ها (ROA)",
        "نسبت جاری",
        "نسبت سریع",
        "بدهی به حقوق صاحبان",
        "بازده حقوق صاحبان (ROE)",
        "حاشیه سود خالص",
        "رشد درآمد",
        "رشد سود",
    )
    metrics = dict(fund.get("metrics") or [])
    for key in wanted:
        if key in metrics:
            lines.append(f"- {key}: {metrics[key]}")
    for line in val.get("lines", []):
        lines.append(f"- {line}")
    lines.append(f"شرط‌های بنیادی: {fund['passed']} از {fund['available']} شرط برقرار است.")
    for name, ok in fund.get("conditions", []):
        lines.append(f"- {name}: {'بله' if ok else 'خیر'}")
    methods = fund.get("methods") or []
    if methods:
        lines.append("روش‌های ارزش‌گذاری: " + "؛ ".join(f"{item['روش']} {item['ارزش هر سهم']:,.2f}" for item in methods))
    return "\n".join(lines)


def _market_answer() -> str:
    macro = md.load_macro()
    series = macro["series"]
    model = intel.recession_model(
        series.get("T10Y2Y"), series.get("T10Y3M"), series.get("UNRATE"), series.get("ICSA"), series.get("BAMLH0A0HYM2")
    )
    lines: list[str] = []
    if model is not None:
        lines.append(
            f"ریسک رکود {model['total']:.0f} از ۱۰۰ ({model['label']})؛"
            f" اسپرد ۱۰ منهای ۲ ساله {model['spread_2y']:+.2f} واحد درصد."
        )
        lines.append(intel.risk_reason(model))
    spy = md.load_close("SPY", "10y")
    if spy is not None and len(spy.dropna()) >= 260:
        frame = md.indicators(spy)
        label, score = md.verdict_label([ok for _, ok in md.signal_rows(frame)])
        lines.append(f"روند S&P 500: {label} ({score} شرط از ۴)؛ آخرین قیمت {float(spy.iloc[-1]):,.2f}.")
    regime = deep.regime_now(deep.driver_stats(deep.market_context()))
    lines.append(f"رژیم رابطه‌های بازار: {regime['label']}. " + " ".join(regime["lines"]))
    return "\n".join(lines)


def _symbol_answer(symbol: str, horizon: int) -> str:
    from ai_agent import _symbol_context

    ctx = _symbol_context(symbol, horizon)
    if ctx is None:
        return f"داده‌ی کافی برای {symbol} پیدا نشد."
    close = ctx["close"]
    frame = ctx["frame"]
    fund = ctx["fund"]
    news = ctx["news"]
    comp = ctx["composite"]
    plan = ctx["plan"]
    item = ctx.get("deep") or {}
    last = frame.iloc[-1]
    score_text = "—" if comp["score"] is None else f"{comp['score']:.0f} از ۱۰۰"
    rsi_text = f"، RSI {float(last['rsi']):.1f}" if last["rsi"] == last["rsi"] else ""
    lines = [
        f"تحلیل {symbol} با داده‌های داشبورد (آخرین قیمت {float(last['close']):,.2f}، تاریخ {close.index[-1]:%Y-%m-%d}):",
        f"- نظر کلی: {comp['label']} ({score_text}).",
        f"- تکنیکال: {ctx['tech_label']} ({ctx['tech_score']} شرط از ۴){rsi_text}.",
    ]
    if fund["available"]:
        if fund.get("fair") is not None:
            lines.append(
                f"- بنیادی: {fund['passed']} از {fund['available']} شرط برقرار؛"
                f" ارزش منصفانه‌ی برآوردی {fund['fair']:,.2f} و قیمت {fund['margin'] * 100:+.1f}٪ با آن فاصله دارد."
            )
        else:
            lines.append(f"- بنیادی: {fund['passed']} از {fund['available']} شرط برقرار.")
    if plan.get("levels"):
        lines.append(
            f"- نقشه‌ی خرید و فروش: وضعیت «{plan['zone']}»؛ کف خرید {plan['buy1']:,.2f} و {plan['buy2']:,.2f}،"
            f" حد ضرر {plan['stop']:,.2f}، هدف فروش {plan['sell1']:,.2f} و {plan['sell2']:,.2f}."
        )
    if news["count"]:
        lines.append(f"- اخبار: لحن {news['label']}، شاخص تاثیر {news['impact_index']} از ۱۰۰.")
    if item.get("score") is not None:
        extra = f"، اثر تخمینی ۲۰ روزه {item['expected_20d'] * 100:+.1f}٪" if item.get("expected_20d") is not None else ""
        lines.append(f"- رابطه‌ی بازار: امتیاز {item['score']:.0f} از ۱۰۰{extra}.")
        for line in (item.get("lines") or [])[:2]:
            lines.append(f"  - {line}")
    for line in ((item.get("valuation") or {}).get("lines") or [])[:3]:
        lines.append(f"- {line}")
    for caution in plan.get("cautions", []):
        lines.append(f"- هشدار: {caution}")
    lines.append("این پاسخ از داده‌های خود داشبورد ساخته شده و توصیه‌ی قطعی خرید یا فروش نیست.")
    return "\n".join(lines)


def answer(question: str, symbol: str | None = None, horizon: int = 60) -> str:
    """Answer one Persian question from the local data; never calls the internet AI."""
    text = _normalize(question)
    target = _pick_symbol(question, symbol)
    if _has(text, ("بکتست", "بک تست", "backtest", "تست تاریخی")):
        if not target:
            return "برای بک‌تست محلی یک نماد انتخاب کن."
        return _backtest_answer(target)
    if _has(text, ("ستاپ", "دمو", "حساب دمو", "آزمون دائم", "paper", "بهترین روش", "کدام روش")):
        return _paper_answer()
    if _has(text, ("خبر", "اخبار", "news")):
        return _news_answer(target)
    if _has(text, ("pe", "p/e", "peg", "ارزش", "بنیادی", "فاند", "گران", "ارزان", "valuation", "نسبت")):
        if not target:
            return "برای بررسی ارزش‌گذاری یک نماد انتخاب کن."
        return _valuation_answer(target, horizon)
    if _has(text, ("رابطه", "همبستگی", "دلار", "طلا", "نفت", "اوراق", "بهره", "ین", "ارزها", "ارز دیجیتال", "رژیم", "correlation")):
        return _relation_answer(target)
    if _has(text, ("ریسک رکود", "رکود", "وضعیت بازار", "بازار امروز", "شاخص کل", "market")):
        return _market_answer()
    if not target:
        return "یک نماد انتخاب کن یا موضوعی مثل «اخبار»، «رابطه‌ی دلار و طلا»، «ستاپ دمو» یا «P/E» بپرس."
    return _symbol_answer(target, horizon)
