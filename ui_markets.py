"""Stock list and the detail view of one symbol (technical, fundamental, outlook, plan)."""

from __future__ import annotations

import pandas as pd
import streamlit as st

import deep_analysis as deep
from intelligence import (
    analog_forecast,
    analyze_news,
    composite_score,
    fan_frame,
    fundamental_view,
    recession_model,
    trade_plan,
)
from market_data import (
    backtest,
    day_change,
    indicators,
    load_bars_many,
    load_info_many,
    load_macro,
    load_many,
    load_news_many,
    load_quote,
    signal_rows,
    verdict_label,
)
from ui_common import (
    HORIZON_LABELS,
    HORIZONS,
    chart_frame,
    fan_chart,
    render_news,
    time_chart,
    window_slice,
)


@st.fragment(parallel=True)
def markets_panel(symbols: tuple[str, ...], window_days: int, horizon: int) -> None:
    with st.skeleton(height=420):
        series_map, problems = load_many(list(symbols))
        bars_map = load_bars_many(tuple(symbols))
        macro = load_macro()
        macro_series = macro["series"]
        model = recession_model(
            macro_series.get("T10Y2Y"),
            macro_series.get("T10Y3M"),
            macro_series.get("UNRATE"),
            macro_series.get("ICSA"),
            macro_series.get("BAMLH0A0HYM2"),
        )
        macro_risk = model["total"] if model is not None else None
        deep_ctx = deep.market_context()
        infos = load_info_many(tuple(symbols))
        news_map = load_news_many(tuple(symbols))
        rows = []
        analyzed: dict[str, dict] = {}
        for symbol in symbols:
            close = series_map.get(symbol)
            if close is None:
                continue
            if len(close) < 260:
                problems.append(f"{symbol}: داده‌ی کافی برای میانگین ۲۰۰روزه نیست.")
                continue
            frame = indicators(close, bars_map.get(symbol))
            flags = [ok for _, ok in signal_rows(frame)]
            label, score = verdict_label(flags)
            fund = fundamental_view(infos.get(symbol, {}))
            news = analyze_news(news_map.get(symbol, []))
            news_score = news["score"] if news["count"] else None
            deep_item = deep.symbol_deep(symbol, close, infos.get(symbol, {}), deep_ctx)
            comp = composite_score(score / 4 * 100, fund["score_pct"], news_score, macro_risk, deep_item["score"])
            plan = trade_plan(frame, fund, macro_risk, comp["label"])
            last = frame.iloc[-1]
            year = float(close.iloc[-1] / close.iloc[-252] - 1) * 100 if len(close) >= 252 else None
            rsi_now = None if pd.isna(last.rsi) else round(float(last.rsi), 1)
            rows.append(
                {
                    "نماد": symbol,
                    "نظر": comp["label"],
                    "ناحیه": plan["zone"],
                    "امتیاز کل": None if comp["score"] is None else round(comp["score"]),
                    "فنی": score,
                    "بنیادی ٪": None if fund["score_pct"] is None else round(fund["score_pct"]),
                    "رابطه بازار": None if deep_item["score"] is None else round(deep_item["score"]),
                    "اخبار": news["label"] if news["count"] else "—",
                    "قیمت": round(float(last.close), 2),
                    "تغییر روز ٪": round(day_change(close) * 100, 2),
                    "بازده یک‌ساله ٪": None if year is None else round(year, 1),
                    "RSI": rsi_now,
                    "روند": [float(value) for value in close.dropna().tail(60).tolist()],
                }
            )
            analyzed[symbol] = {
                "close": close,
                "frame": frame,
                "label": label,
                "score": score,
                "fund": fund,
                "news": news,
                "comp": comp,
                "plan": plan,
                "deep": deep_item,
            }
        if not rows:
            st.warning("نمادی با سابقه‌ی کافی برای امتیازدهی پیدا نشد.", title="فهرست سهام")
            for problem in problems:
                st.caption(problem)
            return
        counts = {name: sum(row["نظر"] == name for row in rows) for name in ("مثبت", "خنثی", "منفی")}
        st.dataframe(
            pd.DataFrame(rows),
            hide_index=True,
            key="watchlist",
            height=320,
            alt=(
                f"از {len(rows)} نماد، {counts['مثبت']} نماد نظر مثبت،"
                f" {counts['خنثی']} نماد خنثی و {counts['منفی']} نماد منفی دارند"
            ),
            column_config={
                "نماد": st.column_config.TextColumn(pinned=True),
                "نظر": st.column_config.TextColumn(help="ترکیب فنی، بنیادی، اخبار و محیط کلان"),
                "ناحیه": st.column_config.TextColumn(
                    help="ناحیه‌ی خرید، فروش یا میانه بر پایه‌ی ارزش منصفانه‌ی برآوردی، میانگین‌ها و کف و سقف ۵۲ هفته"
                ),
                "امتیاز کل": st.column_config.ProgressColumn(
                    min_value=0,
                    max_value=100,
                    format="%d",
                    help="از ۱۰۰؛ فنی ۳۵٪، بنیادی ۳۰٪، اخبار ۱۵٪، محیط کلان ۱۰٪ و رابطه بازار ۱۰٪",
                ),
                "فنی": st.column_config.ProgressColumn(
                    min_value=0,
                    max_value=4,
                    format="%d",
                    help="چهار شرط: قیمت و میانگین ۵۰ بالای میانگین ۲۰۰، مکدی مثبت، آر‌اس‌آی زیر ۷۰",
                ),
                "بنیادی ٪": st.column_config.ProgressColumn(
                    min_value=0,
                    max_value=100,
                    format="%.0f",
                    help="سهم شرط‌های بنیادی برقرار از شرط‌های قابل بررسی؛ بر پایه‌ی اعداد خود شرکت و ارزش منصفانه‌ی برآوردی",
                ),
                "رابطه بازار": st.column_config.ProgressColumn(
                    min_value=0,
                    max_value=100,
                    format="%d",
                    help="اثر تخمینی ۲۰ روزه‌ی دلار، بازده اوراق، نفت، طلا، نوسان و ین روی نماد؛ از بتای تاریخی و حرکت اخیر محرک‌ها",
                ),
                "اخبار": st.column_config.TextColumn(help="لحن وزندار عنوان‌های خبری بر پایه‌ی واژه‌ها، دسته و تازگی"),
                "قیمت": st.column_config.NumberColumn(format="%,.2f"),
                "تغییر روز ٪": st.column_config.NumberColumn(format="%+.2f"),
                "بازده یک‌ساله ٪": st.column_config.NumberColumn(format="%+.1f"),
                "RSI": st.column_config.NumberColumn(format="%.1f"),
                "روند": st.column_config.LineChartColumn("روند ۶۰ روز", width="medium", color="auto"),
            },
        )
        st.caption(
            "نظر کلی ترکیبی از پنج بخش است: فنی ۳۵٪، بنیادی ۳۰٪، اخبار ۱۵٪، محیط کلان ۱۰٪ و رابطه بازار ۱۰٪."
            " هر بخشی که داده نداشته باشد، وزنش بین بقیه پخش می‌شود."
        )
        for problem in problems:
            st.caption(problem)

    names = list(analyzed)
    if "detail_symbol" in st.session_state and st.session_state.detail_symbol not in names:
        st.session_state.detail_symbol = names[0]
    symbol = st.selectbox("جزئیات نماد", names, key="detail_symbol")
    item = analyzed[symbol]
    frame = item["frame"]
    fund = item["fund"]
    news = item["news"]
    comp = item["comp"]
    last = frame.iloc[-1]
    previous = frame.iloc[-2]
    if pd.isna(last.rsi) or pd.isna(last.sma200):
        st.warning(f"برای {symbol} هنوز شاخص معتبری محاسبه نشده.", title="جزئیات نماد")
        return
    year_high = float(frame.close.tail(252).max())
    earlier = frame.close.iloc[-253:-1]
    previous_high = float(earlier.max()) if len(earlier) else year_high
    drawdown = float(last.close / year_high - 1)
    previous_drawdown = float(previous.close / previous_high - 1)
    gap = float(last.close / last.sma200 - 1)
    previous_gap = float(previous.close / previous.sma200 - 1)
    rsi_now = float(last.rsi)
    rsi_delta = 0.0 if pd.isna(previous.rsi) else rsi_now - float(previous.rsi)

    quote = load_quote(symbol)
    if quote.get("price"):
        live_price = float(quote["price"])
        live_change = live_price / float(quote["previous"]) - 1 if quote.get("previous") else day_change(frame.close)
        live_help = f"قیمت زنده از یاهو، ساعت {quote.get('fetched') or '—'} (با تأخیر کوتاه)"
    else:
        live_price = float(last.close)
        live_change = day_change(frame.close)
        live_help = f"آخرین قیمت بسته‌شدن {frame.index[-1]:%Y-%m-%d}"
    with st.grid(4, gap="medium"):
        st.metric(
            "قیمت (زنده)",
            live_price,
            f"{live_change * 100:+.2f}%",
            format="%,.2f",
            delta_description="نسبت به روز قبل",
            border=True,
            height="stretch",
            help=live_help,
        )
        st.metric(
            "آر‌اس‌آی",
            rsi_now,
            rsi_delta,
            format="%.1f",
            delta_description="نسبت به دیروز",
            delta_color="off",
            help="زیر ۳۰ فروش افراطی و بالای ۷۰ خرید افراطی در این مدل است",
            border=True,
            height="stretch",
        )
        st.metric(
            "فاصله از میانگین ۲۰۰",
            gap,
            gap - previous_gap,
            format="percent",
            delta_description="نسبت به دیروز",
            delta_color="off",
            border=True,
            height="stretch",
        )
        st.metric(
            "افت از سقف یک‌ساله",
            drawdown,
            drawdown - previous_drawdown,
            format="percent",
            delta_description="نسبت به دیروز",
            delta_color="off",
            border=True,
            height="stretch",
        )

    verdict_colors = {"مثبت": "green", "خنثی": "gray", "منفی": "red"}
    with st.container(horizontal=True, vertical_alignment="center"):
        score_text = f"{comp['score']:.0f} از ۱۰۰" if comp["score"] is not None else "—"
        st.badge(
            f"نظر کلی: {comp['label']} ({score_text})",
            color=verdict_colors.get(comp["label"], "gray"),
            icon=":material/insights:",
        )
        tech_color = "green" if item["score"] >= 3 else "gray" if item["score"] == 2 else "red"
        st.badge(
            f"فنی: {item['label']} ({item['score']} از ۴)",
            color=tech_color,
            icon=":material/show_chart:",
        )
        if fund["available"]:
            fund_pct = fund["score_pct"] or 0
            fund_color = "green" if fund_pct >= 60 else "gray" if fund_pct >= 40 else "red"
            st.badge(
                f"بنیادی: {fund['passed']} از {fund['available']} شرط",
                color=fund_color,
                icon=":material/fact_check:",
            )
        if news["count"]:
            st.badge(
                f"اخبار: {news['label']}",
                color=verdict_colors.get(news["label"], "gray"),
                icon=":material/newspaper:",
            )

    tab_tech, tab_fund, tab_outlook, tab_plan, tab_deep = st.tabs(
        ["تکنیکال", "بنیادی و اخبار", "چشم‌انداز", "خرید و فروش", "رابطه و ارزش‌گذاری"]
    )

    with tab_tech:
        with st.container(horizontal=True):
            for name, ok in signal_rows(frame):
                st.badge(
                    f"{name}: {'بله' if ok else 'خیر'}",
                    color="green" if ok else "gray",
                    icon=":material/check:" if ok else ":material/close:",
                )

        view = window_slice(frame, window_days)
        price = chart_frame(
            {
                "قیمت": view.close,
                "میانگین ۵۰": view.sma50,
                "میانگین ۲۰۰": view.sma200,
            }
        )
        trend = "بالای" if last.close > last.sma200 else "پایین"
        time_chart(
            price,
            ["قیمت", "میانگین ۵۰", "میانگین ۲۰۰"],
            alt=f"قیمت {symbol} نسبت به میانگین ۲۰۰روزه {trend} آن است",
            key=f"chart_price_{symbol}",
            height=380,
        )

        left, right = st.columns(2)
        with left:
            with st.card("آر‌اس‌آی ۱۴", icon=":material/speed:"):
                rsi = chart_frame({"RSI": view.rsi})
                zone = "خرید افراطی" if last.rsi >= 70 else "فروش افراطی" if last.rsi <= 30 else "میان باندها"
                time_chart(
                    rsi,
                    ["RSI"],
                    alt=f"آر‌اس‌آی {symbol} برابر {last.rsi:.0f} و {zone} است",
                    key=f"chart_rsi_{symbol}",
                    y_min=0,
                    y_max=100,
                    marks=[
                        {"yAxis": 30, "label": {"formatter": "۳۰"}},
                        {"yAxis": 70, "label": {"formatter": "۷۰"}},
                    ],
                    value_format="%.0f",
                )
        with right:
            with st.card("هیستوگرام مکدی", icon=":material/bar_chart:"):
                macd = chart_frame({"مکدی": view.macd_hist})
                side = "مثبت" if last.macd_hist > 0 else "منفی"
                time_chart(
                    macd,
                    ["مکدی"],
                    alt=f"هیستوگرام مکدی {symbol} {side} است",
                    key=f"chart_macd_{symbol}",
                    kind="bar",
                    value_format="%.2f",
                )

        compared = {}
        for name in names:
            close = analyzed[name]["close"]
            sliced = window_slice(close.to_frame("close"), window_days)["close"].dropna()
            if sliced.empty:
                continue
            compared[name] = sliced / float(sliced.iloc[0]) * 100
        if len(compared) >= 2:
            indexed = chart_frame(compared)
            latest = {name: float(values.dropna().iloc[-1]) for name, values in compared.items()}
            leader = max(latest, key=latest.get)
            laggard = min(latest, key=latest.get)
            with st.card("مقایسه‌ی بازده", icon=":material/compare_arrows:", caption="شروع پنجره برابر ۱۰۰"):
                time_chart(
                    indexed,
                    list(compared),
                    alt=f"در این پنجره {leader} بیشترین رشد و {laggard} کمترین رشد را داشته است",
                    key="chart_compare",
                    value_format="%.1f",
                )

        st.subheader(f"بک‌تست: {horizon} روز معاملاتی بعد چه شد؟", anchor=False)
        st.dataframe(
            backtest(frame, horizon),
            hide_index=True,
            key="backtest",
            alt=f"نتیجه‌ی تاریخی {horizon} روز بعد از روند صعودی برای {symbol}",
            column_config={
                "تعداد روز": st.column_config.NumberColumn(format="%d"),
                "دفعات مثبت ٪": st.column_config.NumberColumn(format="%.1f"),
                "میانه‌ی بازده ٪": st.column_config.NumberColumn(format="%+.1f"),
            },
        )
        st.caption("دوره‌ها هم‌پوشانی دارند و گذشته تضمین آینده نیست. این توصیه‌ی خرید یا فروش نیست.")

    with tab_fund:
        left, right = st.columns([1.1, 1.3], gap="medium")
        with left:
            with st.card("وضعیت بنیادی", icon=":material/fact_check:"):
                if fund["available"]:
                    with st.container(horizontal=True):
                        for name, ok in fund["conditions"]:
                            st.badge(
                                f"{name}: {'بله' if ok else 'خیر'}",
                                color="green" if ok else "gray",
                                icon=":material/check:" if ok else ":material/close:",
                            )
                    metrics_frame = pd.DataFrame(fund["metrics"], columns=["شاخص", "مقدار"])
                    st.dataframe(
                        metrics_frame,
                        hide_index=True,
                        key="fundamentals",
                        height=max(160, min(520, 36 * len(metrics_frame) + 40)),
                        alt=f"شاخص‌های بنیادی {symbol}؛ {fund['passed']} شرط از {fund['available']} شرط برقرار است",
                        column_config={
                            "شاخص": st.column_config.TextColumn(width="medium"),
                            "مقدار": st.column_config.TextColumn(width="medium"),
                        },
                    )
                    if fund.get("methods"):
                        st.caption("ارزش‌گذاری با روش خودمان (بدون نظر تحلیلگران):")
                        methods_frame = pd.DataFrame(fund["methods"])
                        st.dataframe(
                            methods_frame,
                            hide_index=True,
                            key="valuation_methods",
                            height=max(120, min(320, 36 * len(methods_frame) + 44)),
                            alt=(
                                f"روش‌های ارزش‌گذاری {symbol}: "
                                + "؛ ".join(
                                    f"{item['روش']} {item['ارزش هر سهم']:,.2f}" for item in fund["methods"]
                                )
                            ),
                            column_config={
                                "روش": st.column_config.TextColumn(width="medium"),
                                "ارزش هر سهم": st.column_config.NumberColumn(format="%,.2f"),
                                "توضیح": st.column_config.TextColumn(width="large"),
                            },
                        )
                else:
                    st.info(
                        "داده‌ی بنیادی برای این نماد (مثلاً شاخص یا صندوق) در یاهو موجود نیست.",
                        icon=":material/info:",
                    )
        with right:
            with st.card("اخبار و لحن", icon=":material/newspaper:", caption="از فید خبری یاهو"):
                render_news(news)
                if news["count"]:
                    st.caption(
                        f"لحن وزندار: {news['label']} ({news['count']} خبر؛ شاخص تاثیر {news['impact_index']} از ۱۰۰)."
                        " هر خبر بر پایه‌ی لحن واژه‌ها، دسته، شدت و تازگی وزن دارد؛ اثر و افق اثر هر خبر روی کارت آن آمده است."
                    )

    with tab_outlook:
        horizon_label = HORIZON_LABELS.get(horizon, f"{horizon} روز")
        forecast_rows = []
        for option_label, option_horizon in HORIZONS.items():
            fc = analog_forecast(item["close"], option_horizon)
            if fc is None:
                continue
            forecast_rows.append(
                {
                    "افق": option_label,
                    "احتمال رشد ٪": round(fc["prob_up"] * 100),
                    "میانه‌ی بازده ٪": round(fc["median_return"] * 100, 1),
                    "بدبینانه (۱۰٪) ٪": round(fc["p10_return"] * 100, 1),
                    "خوش‌بینانه (۹۰٪) ٪": round(fc["p90_return"] * 100, 1),
                    "روزهای مشابه": fc["neighbors"],
                }
            )
        forecast = analog_forecast(item["close"], horizon)
        st.subheader(f"پیش‌بینی {horizon_label} آینده برای {symbol}", anchor=False)
        if forecast is None or not forecast_rows:
            st.warning(
                f"سابقه‌ی قیمت {symbol} برای مقایسه‌ی تاریخی کافی نیست.",
                title="پیش‌بینی",
            )
        else:
            st.dataframe(
                pd.DataFrame(forecast_rows),
                hide_index=True,
                key="forecast_table",
                alt=(
                    f"برای {symbol} در افق {horizon_label} احتمال رشد {forecast['prob_up'] * 100:.0f}٪،"
                    f" میانه‌ی بازده {forecast['median_return'] * 100:+.1f}٪ و بازه‌ی ۱۰ تا ۹۰ درصد"
                    f" از {forecast['p10_return'] * 100:+.1f}٪ تا {forecast['p90_return'] * 100:+.1f}٪ است"
                ),
                column_config={
                    "احتمال رشد ٪": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%d"),
                    "میانه‌ی بازده ٪": st.column_config.NumberColumn(format="%+.1f"),
                    "بدبینانه (۱۰٪) ٪": st.column_config.NumberColumn(format="%+.1f"),
                    "خوش‌بینانه (۹۰٪) ٪": st.column_config.NumberColumn(format="%+.1f"),
                    "روزهای مشابه": st.column_config.NumberColumn(format="%d"),
                },
            )
            fan = fan_frame(item["close"], forecast)
            fan_chart(
                fan,
                symbol,
                key=f"chart_fan_{symbol}",
                alt=(
                    f"نمودار پیش‌بینی {symbol} برای {horizon_label} آینده: میانه‌ی بازده"
                    f" {forecast['median_return'] * 100:+.1f}٪ و بازه‌ی ۱۰ تا ۹۰ درصد بین"
                    f" {forecast['p10_return'] * 100:+.1f}٪ و {forecast['p90_return'] * 100:+.1f}٪"
                ),
            )
            st.caption(
                "روش: از میان روزهای تاریخی، ۶۰ روزی که از نظر فاصله از میانگین ۲۰۰روزه، آر‌اس‌آی و"
                " رشد ۶۰روزه شبیه امروز بوده‌اند انتخاب شده و مسیر قیمت بعدی آن‌ها اندازه‌گیری شده است."
                " ناحیه‌ی پررنگ بازه‌ی ۲۵ تا ۷۵ درصد و ناحیه‌ی کم‌رنگ بازه‌ی ۱۰ تا ۹۰ درصد این مسیرها است."
            )
            st.caption("این یک سناریوی تاریخی است، نه پیش‌گویی قطعی. داده‌ی کم یا شرایط متفاوت می‌تواند نتیجه را عوض کند. توصیه‌ی خرید یا فروش نیست.")

        with st.card("امتیاز کل چگونه ساخته شد؟", icon=":material/insights:"):
            if comp["parts"]:
                st.dataframe(
                    pd.DataFrame(comp["parts"]),
                    hide_index=True,
                    key="composite_breakdown",
                    height=185,
                    alt=(
                        f"امتیاز کل {symbol} برابر {comp['score']:.0f} از ۱۰۰ و در سطح «{comp['label']}» است"
                    ),
                    column_config={
                        "امتیاز (۰–۱۰۰)": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.0f"),
                        "وزن ٪": st.column_config.NumberColumn(format="%.0f"),
                        "سهم در امتیاز کل": st.column_config.NumberColumn(format="%.1f"),
                    },
                )
                st.caption(
                    "فنی از چهار شرط تکنیکال، بنیادی از پنج شرط خودمان (سودآوری، رشد، بدهی،"
                    " قیمت زیر ارزش منصفانه و حاشیه‌ی امنیت)، اخبار از لحن عنوان‌ها و"
                    " محیط کلان از شاخص ریسک رکود ساخته می‌شود."
                )
            else:
                st.caption("برای این نماد داده‌ی کافی برای امتیازدهی نیست.")

    with tab_plan:
        plan = item["plan"]
        if not plan.get("levels"):
            st.warning("داده‌ی کافی برای ساخت نقشه‌ی خرید و فروش نیست.", title="خرید و فروش")
        else:
            zone_colors = {
                "ناحیه خرید": "green",
                "نزدیک ناحیه خرید": "blue",
                "ناحیه فروش": "red",
                "اشباع خرید": "orange",
                "میانه — صبر": "gray",
            }
            with st.container(horizontal=True, vertical_alignment="center"):
                st.badge(
                    f"وضعیت فعلی: {plan['zone']}",
                    color=zone_colors.get(plan["zone"], "gray"),
                    icon=":material/flag:",
                )
                st.caption("هدف: خرید پله‌ای نزدیک کف و فروش پله‌ای نزدیک سقف.")
            with st.grid(4, gap="medium"):
                for title, value, help_text in (
                    ("کف خرید ۱", plan["buy1"], "نزدیک‌ترین سطح حمایتی زیر قیمت، یا خود قیمت اگر در ناحیه‌ی ارزش باشد."),
                    ("کف خرید ۲", plan["buy2"], "سطح حمایتی بعدی برای پله‌ی دوم خرید."),
                    ("هدف فروش ۱", plan["sell1"], "نزدیک‌ترین مقاومت بالای قیمت یا ارزش منصفانه."),
                    ("سقف فروش (هدف ۲)", plan["sell2"], "سقف ۵۲ هفته یا ارزش منصفانه با ۱۵٪ رشد."),
                ):
                    st.metric(
                        title,
                        value,
                        f"{(value / plan['price'] - 1) * 100:+.1f}%",
                        format="%,.2f",
                        delta_color="off",
                        delta_description="فاصله از قیمت فعلی",
                        border=True,
                        height="stretch",
                        help=help_text,
                    )
            if plan["zone"] in {"ناحیه خرید", "نزدیک ناحیه خرید"}:
                st.success(plan["summary"], title=f"نقشه‌ی خرید و فروش {symbol}")
            elif plan["zone"] == "ناحیه فروش":
                st.warning(plan["summary"], title=f"نقشه‌ی خرید و فروش {symbol}")
            else:
                st.info(plan["summary"], title=f"نقشه‌ی خرید و فروش {symbol}")
            for caution in plan["cautions"]:
                st.warning(caution)
            with st.grid(4, gap="medium"):
                if plan["fair"] is not None:
                    st.metric(
                        "ارزش منصفانه (برآورد خودمان)",
                        plan["fair"],
                        f"{plan['margin'] * 100:+.1f}%",
                        format="%,.2f",
                        delta_color="off",
                        delta_description="فاصله‌ی قیمت فعلی از ارزش منصفانه",
                        border=True,
                        height="stretch",
                        help="میانه‌ی روش‌های ارزش‌گذاری: عدد گراهام، سود هر سهم ضربدر P/E منطقی و DCF جریان نقد آزاد.",
                    )
                st.metric(
                    "حد ضرر",
                    plan["stop"],
                    f"{(plan['stop'] / plan['price'] - 1) * 100:+.1f}%",
                    format="%,.2f",
                    delta_color="off",
                    delta_description="فاصله از قیمت فعلی",
                    border=True,
                    height="stretch",
                    help="۱٫۵ برابر نوسان روزانه (ATR) زیر کف خرید دوم.",
                )
                st.metric(
                    "حد ضرر متحرک",
                    plan["trailing"],
                    f"{(plan['trailing'] / plan['price'] - 1) * 100:+.1f}%",
                    format="%,.2f",
                    delta_color="off",
                    delta_description="فاصله از قیمت فعلی",
                    border=True,
                    height="stretch",
                    help="۲ برابر ATR زیر بیشترین قیمت ۶۰ روز اخیر؛ با رشد قیمت بالا می‌رود.",
                )
                st.metric(
                    "نوسان روزانه (ATR)",
                    plan["atr"],
                    format="%,.2f",
                    border=True,
                    height="stretch",
                    help="میانگین دامنه‌ی واقعی ۱۴ روز اخیر؛ مبنای فاصله‌ی حد ضرر.",
                )
            levels = pd.DataFrame(plan["levels"])[["عنوان", "قیمت", "فاصله از قیمت فعلی ٪", "نقش"]]
            st.dataframe(
                levels,
                hide_index=True,
                key="trade_plan",
                height=250,
                alt=(
                    f"نقشه‌ی خرید و فروش {symbol}: کف خرید {plan['buy1']:,.2f} و {plan['buy2']:,.2f}،"
                    f" حد ضرر {plan['stop']:,.2f} و هدف فروش {plan['sell1']:,.2f} و {plan['sell2']:,.2f}"
                ),
                column_config={
                    "عنوان": st.column_config.TextColumn(width="medium"),
                    "قیمت": st.column_config.NumberColumn(format="%,.2f"),
                    "فاصله از قیمت فعلی ٪": st.column_config.NumberColumn(format="%+.1f"),
                    "نقش": st.column_config.TextColumn(width="medium"),
                },
            )
            st.caption(
                "نواحی از ارزش منصفانه‌ی برآوردی، میانگین ۲۰۰روزه، کف و سقف ۵۲ هفته و نوسان (ATR) ساخته شده‌اند."
                " روشی تقریبی است و توصیه‌ی قطعی خرید یا فروش نیست."
            )

    with tab_deep:
        deep_item = item.get("deep") or {}
        st.caption(
            "رابطه‌های این نماد با دلار، بازده اوراق ۱۰ ساله، نفت، طلا، نوسان و ین، و نسبت‌های ارزش‌گذاری آن"
            " در کنار بازده اوراق. برای نقشه‌ی کامل بازار به تب «تحلیل عمیق» برو."
        )
        score = deep_item.get("score")
        with st.container(horizontal=True, vertical_alignment="center"):
            if score is not None:
                color = "green" if score >= 60 else "red" if score < 40 else "gray"
                extra_text = (
                    f" · اثر تخمینی ۲۰ روزه {deep_item['expected_20d'] * 100:+.1f}٪"
                    if deep_item.get("expected_20d") is not None
                    else ""
                )
                st.badge(
                    f"امتیاز رابطه‌ی بازار: {score:.0f} از ۱۰۰{extra_text}",
                    color=color,
                    icon=":material/hub:",
                )
                st.caption("از بتای تاریخی نماد به هر محرک و حرکت ۲۰ روزه‌ی همان محرک ساخته شده است.")
        for line in deep_item.get("lines", []):
            st.markdown(f"- {line}")
        if deep_item.get("betas"):
            beta_frame = pd.DataFrame(deep_item["betas"])
            st.dataframe(
                beta_frame,
                hide_index=True,
                key="detail_deep_betas",
                height=min(320, 38 * len(beta_frame) + 44),
                alt=f"حساسیت {symbol} به محرک‌های بازار و اثر تخمینی ۲۰ روزه‌ی هر کدام",
                column_config={
                    "همبستگی": st.column_config.NumberColumn(format="%.2f"),
                    "بتا": st.column_config.NumberColumn(format="%.2f"),
                    "اثر تخمینی ۲۰ روزه ٪": st.column_config.NumberColumn(format="%+.2f"),
                },
            )
        valuation = deep_item.get("valuation") or {}
        if valuation.get("lines"):
            with st.card("خوانش ارزش‌گذاری", icon=":material/balance:"):
                for line in valuation["lines"]:
                    st.markdown(f"- {line}")
        st.caption("روابط آماری با تغییر رژیم اقتصادی عوض می‌شوند؛ این تحلیل‌ها توصیه‌ی قطعی خرید یا فروش نیستند.")
