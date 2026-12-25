"""Deep analysis tab: news impact, intermarket links, rare indicators and P/E."""

from __future__ import annotations

import pandas as pd
import streamlit as st

import deep_analysis as deep
import intelligence as intel
import market_data as md
from intelligence import relative_time
from ui_common import safe_choice

EXTRA_SERIES = (
    ("T10YIE", "تورم انتظاری ۱۰ ساله", "٪", "بازار اوراق انتظار دارد تورم در ۱۰ سال آینده به طور میانگین چقدر باشد؛ بالا رفتن آن به نفع طلا و دارایی‌های سخت است."),
    ("T5YIE", "تورم انتظاری ۵ ساله", "٪", "انتظار تورم میان‌مدت؛ فاصله‌ی آن با تورم ۱۰ ساله نشان می‌دهد بازار تورم را موقت می‌داند یا پایدار."),
    ("DFII10", "بازده واقعی ۱۰ ساله", "٪", "بازده اوراق منهای تورم انتظاری؛ بالا رفتن آن معمولاً فشار سنگینی روی طلا، سهام رشدی و بیت‌کوین می‌گذارد."),
    ("DTWEXBGS", "شاخص دلار گسترده", "شاخص", "ارزش دلار در برابر همه‌ی شرکای تجاری؛ کمتر دیده می‌شود ولی اثرش بر صادرات و بازارهای نوظهور بیشتر است."),
    ("NFCI", "شرایط مالی شیکاگو", "شاخص", "زیر صفر یعنی شرایط مالی راحت‌تر از حالت عادی و بالای صفر یعنی فشار در اعتبار؛ از شاخص‌های کم‌تر دیده‌شده است."),
    ("UMCSENT", "اعتماد مصرف‌کننده", "شاخص", "نظرسنجی دانشگاه میشیگان؛ افت شدید آن معمولاً پیش از ضعف مصرف دیده می‌شود."),
    ("MORTGAGE30US", "نرخ وام مسکن ۳۰ ساله", "٪", "نرخ وام مسکن آمریکا؛ بالا رفتن آن بازار مسکن و بانک‌ها را تحت فشار می‌گذارد."),
    ("DCOILWTICO", "نفت خام WTI (FRED)", "دلار", "قیمت نفت خام آمریکا از FRED؛ جهش آن هم‌زمان با تورم و فشار روی مصرف‌کننده است."),
)


@st.cache_data(ttl=900, show_spinner=False)
def _macro_news() -> dict:
    return intel.analyze_news(md.load_macro_news())


@st.cache_data(ttl=1800, show_spinner=False)
def _pe(symbols: tuple[str, ...]) -> pd.DataFrame:
    return deep.pe_table(symbols)


@st.cache_data(ttl=1800, show_spinner=False)
def _deep_symbol(symbol: str) -> dict:
    close = md.load_close(symbol, "10y")
    info = md.load_info(symbol)
    result = deep.symbol_deep(symbol, close, info)
    news = intel.analyze_news(md.load_news(symbol))
    return {"deep": result, "news": news}


@st.fragment
def deep_panel(symbols: tuple[str, ...]) -> None:
    st.caption(
        "این بخش بازار را به‌صورت یک شبکه می‌بیند: هر خبر با دسته، وزن و سن آن اثرگذاری‌اش سنجیده می‌شود؛"
        " رابطه‌ی دلار، بازده اوراق، نفت، طلا، نوسان و ارزها با هم و با نمادهای تو محاسبه می‌شود؛"
        " و نسبت‌هایی مثل P/E، PEG و بازده جریان نقد در کنار بازده اوراق ۱۰ ساله می‌آید."
    )
    with st.skeleton(height=480):
        ctx = deep.market_context()
        stats = deep.driver_stats(ctx)
        regime = deep.regime_now(stats)
        news = _macro_news()
        extra = md.load_macro_extra()

        st.subheader("محرک‌های اصلی بازار", anchor=False)
        driver_items = [("SPY", "S&P 500"), ("DX-Y.NYB", "شاخص دلار"), ("^TNX", "بازده ۱۰ ساله"), ("CL=F", "نفت"), ("GC=F", "طلا"), ("^VIX", "VIX")]
        with st.grid(6, gap="medium"):
            for key, label in driver_items:
                item = stats.get(key)
                if item is None:
                    continue
                delta = f"{item['change_20d']:+.2f} واحد در ۲۰ روز" if key == "^TNX" else f"{item['change_20d'] * 100:+.1f}٪ در ۲۰ روز"
                st.metric(
                    label,
                    item["last"],
                    delta,
                    format="%.2f",
                    delta_color="off",
                    border=True,
                    height="stretch",
                    help=f"آخرین داده {item['date']:%Y-%m-%d}",
                )
        body = f"رژیم فعلی: {regime['label']}. " + " ".join(regime["lines"])
        if regime["color"] == "green":
            st.success(body, title="جمع‌بندی رابطه‌های بازار")
        elif regime["color"] == "red":
            st.error(body, title="جمع‌بندی رابطه‌های بازار")
        elif regime["color"] == "orange":
            st.warning(body, title="جمع‌بندی رابطه‌های بازار")
        else:
            st.info(body, title="جمع‌بندی رابطه‌های بازار")

        st.subheader("اخبار مؤثر امروز از چند منبع", anchor=False)
        st.caption(
            "منابع: فدرال رزرو، بانک مرکزی اروپا، CNBC اقتصاد و بازارها، MarketWatch و فید خبری یاهو برای"
            " شاخص‌های کلان. هر خبر بر پایه‌ی لحن واژه‌ها، دسته، شدت، تازگی و وزن منبع (خبرهای رسمی فدرال رزرو"
            " و بانک مرکزی اروپا کمی بیشتر از خبرهای عمومی یاهو) وزن دارد؛ اخبار قدیمی‌تر کم‌اثرتر می‌شوند."
        )
        with st.grid(3, gap="medium"):
            st.metric("شاخص تاثیر اخبار", news["impact_index"], format="%d", icon=":material/bolt:", border=True, height="stretch", help="از ۰ تا ۱۰۰؛ میانگین اثر پنج خبر بزرگ‌تر")
            st.metric("لحن وزندار اخبار", round(news["score"] * 100), format="%+d", icon=":material/sentiment_satisfied:", border=True, height="stretch", help="از ۱۰۰− تا ۱۰۰+؛ اخبار مهم‌تر وزن بیشتری دارند")
            st.metric("تعداد خبر بررسی‌شده", news["count"], format="%d", icon=":material/newspaper:", border=True, height="stretch")
        ranked = intel.top_news(news, limit=18, per_source=3)
        if ranked:
            frame = pd.DataFrame(
                [
                    {
                        "زمان": relative_time(item.get("published") or ""),
                        "منبع": item.get("publisher", ""),
                        "عنوان": item.get("title", ""),
                        "دسته": item.get("category", ""),
                        "لحن": item.get("label", ""),
                        "اثر": item.get("impact", 0),
                        "اثر خالص": item.get("signed_impact", 0),
                        "افق اثر": item.get("horizon", ""),
                        "لینک": item.get("url", ""),
                    }
                    for item in ranked[:18]
                ]
            )
            st.dataframe(
                frame,
                hide_index=True,
                key="deep_news_table",
                height=min(520, 38 * len(frame) + 44),
                alt=(
                    f"مهم‌ترین اخبار امروز: {frame.iloc[0]['عنوان']} با اثر {frame.iloc[0]['اثر']} از ۱۰۰؛"
                    f" لحن کلی اخبار {news['label']} است"
                ),
                column_config={
                    "منبع": st.column_config.TextColumn(width="small"),
                    "عنوان": st.column_config.TextColumn(width="large"),
                    "دسته": st.column_config.TextColumn(width="medium"),
                    "لحن": st.column_config.TextColumn(width="small"),
                    "اثر": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%d"),
                    "اثر خالص": st.column_config.NumberColumn(format="%+d", help="مثبت یعنی اثر صعودی و منفی یعنی اثر نزولی"),
                    "افق اثر": st.column_config.TextColumn(width="small"),
                    "لینک": st.column_config.LinkColumn(display_text="باز کردن"),
                },
            )
            top_text = "؛ ".join(
                f"«{item['title']}» ({item['publisher']}، اثر {item['impact']} از ۱۰۰، افق {item['horizon']})"
                for item in ranked[:3]
            )
            st.info(f"سه خبر با بیشترین اثر: {top_text}", icon=":material/campaign:")
        else:
            st.caption("خبری از منابع کلان دریافت نشد.")

        st.subheader("شاخص‌های کمتر دیده‌شده", anchor=False)
        series = extra["series"]
        available = [(code, label, unit, desc, series[code]) for code, label, unit, desc in EXTRA_SERIES if code in series and len(series[code])]
        if available:
            with st.grid(4, gap="medium"):
                for code, label, unit, desc, values in available:
                    last = float(values.iloc[-1])
                    prior = float(values.iloc[-min(21, len(values))])
                    change = last - prior
                    st.metric(
                        label,
                        last,
                        f"{change:+.2f} {unit} در ۲۰ روز",
                        format="%.2f",
                        delta_color="off",
                        border=True,
                        height="stretch",
                        icon=":material/query_stats:",
                        chart_data=[float(value) for value in values.tail(120).tolist()],
                        chart_type="line",
                        help=f"{desc} (سری {code} از FRED؛ آخرین داده {values.index[-1]:%Y-%m-%d})",
                    )
        else:
            st.caption("دریافت شاخص‌های تکمیلی FRED ناموفق بود.")
        for problem in extra["problems"]:
            st.caption(problem)

        st.subheader("رابطه‌ی بازارها", anchor=False)
        corr = deep.correlation_matrix(ctx, 60)
        corr = corr.rename(index=deep.UNIVERSE, columns=deep.UNIVERSE)
        st.caption(
            "همبستگی حرکت روزانه‌ی محرک‌ها در ۶۰ روز کاری اخیر. نزدیک ۱+ یعنی هم‌جهت و نزدیک ۱− یعنی مخالف هم حرکت کرده‌اند."
        )
        st.dataframe(
            corr,
            key="deep_correlation",
            height=min(460, 36 * len(corr) + 44),
            alt="ماتریس همبستگی ۶۰ روزه‌ی شاخص دلار، بازده ۱۰ ساله، نفت، طلا، نوسان، ارزها و بازارهای اصلی",
            column_config={name: st.column_config.NumberColumn(format="%.2f") for name in corr.columns},
        )
        st.caption(
            "میانگین بازده روز بعد از یک رخداد در محرک (درصد). مثلاً اگر بعد از «ترس شدید بازار» طلا معمولاً بالا"
            " رفته باشد، این جدول همان الگوی تاریخی را نشان می‌دهد. تعداد نمونه‌ی کم یعنی نتیجه کم‌اعتبار است."
        )
        st.dataframe(
            deep.event_effects(ctx),
            hide_index=True,
            key="deep_events",
            height=320,
            alt="میانگین بازده روز بعد از رخدادهای دلار، بازده اوراق، نفت و نوسان برای هر بازار",
            column_config={
                deep.UNIVERSE[name]: st.column_config.NumberColumn(format="%+.2f")
                for name in deep.TARGETS
                if name in deep.UNIVERSE
            },
        )
        links = deep.lead_lag(ctx)
        if links:
            st.caption("کدام محرک جلوتر از بقیه حرکت می‌کند؟ تأخیر مثبت یعنی محرک چند روز قبل از بازار مقابل حرکت می‌کند.")
            st.dataframe(
                pd.DataFrame(links),
                hide_index=True,
                key="deep_leadlag",
                height=min(400, 38 * len(links) + 44),
                column_config={"همبستگی": st.column_config.NumberColumn(format="%.2f")},
            )

        st.subheader("P/E و ارزش‌گذاری در کنار بازده اوراق", anchor=False)
        tnx = deep._tnx_last(ctx)
        if symbols:
            pe_frame = _pe(tuple(symbols))
            if len(pe_frame):
                st.caption(
                    "نسبت‌های بنیادی نمادهای تو از یاهو. ستون «بازده سود منهای اوراق ۱۰ ساله» یعنی بازده سود"
                    f" شرکت (۱ تقسیم P/E آینده) منهای بازده اوراق ۱۰ ساله ({tnx:.2f}٪). عدد مثبت یعنی سهام از اوراق ارزان‌تر است."
                    if tnx is not None
                    else "نسبت‌های بنیادی نمادهای تو از یاهو."
                )
                st.dataframe(
                    pe_frame,
                    hide_index=True,
                    key="deep_pe",
                    height=min(420, 38 * len(pe_frame) + 44),
                    alt="جدول P/E، PEG، EV/EBITDA و بازده سود نمادها در کنار بازده اوراق ۱۰ ساله",
                    column_config={
                        "نماد": st.column_config.TextColumn(pinned=True),
                        "P/E": st.column_config.NumberColumn(format="%.1f"),
                        "P/E آینده": st.column_config.NumberColumn(format="%.1f"),
                        "PEG": st.column_config.NumberColumn(format="%.2f"),
                        "P/B": st.column_config.NumberColumn(format="%.2f"),
                        "P/S": st.column_config.NumberColumn(format="%.2f"),
                        "EV/EBITDA": st.column_config.NumberColumn(format="%.1f"),
                        "بازده سود ٪": st.column_config.NumberColumn(format="%.1f"),
                        "بازده FCF ٪": st.column_config.NumberColumn(format="%.1f"),
                        "بازده سود منهای اوراق ۱۰ ساله": st.column_config.NumberColumn(format="%+.1f"),
                        "حاشیه امنیت ٪": st.column_config.NumberColumn(format="%+.1f"),
                        "ROA ٪": st.column_config.NumberColumn(format="%.1f"),
                        "نسبت جاری": st.column_config.NumberColumn(format="%.2f"),
                        "بدهی به حقوق ٪": st.column_config.NumberColumn(format="%.0f"),
                    },
                )
            else:
                st.caption("برای نمادهای فعلی داده‌ی بنیادی (P/E و مانند آن) در یاهو پیدا نشد.")
        else:
            st.caption("برای دیدن جدول P/E، اول نمادی در فیلترهای بالا بنویس.")

        if symbols:
            st.subheader("رابطه‌ی نماد انتخابی با محرک‌ها", anchor=False)
            symbol = safe_choice("نماد برای تحلیل رابطه‌ها", list(symbols), "deep_symbol")
            with st.spinner(f"در حال محاسبه‌ی رابطه‌های {symbol}..."):
                packed = _deep_symbol(symbol)
            item = packed["deep"]
            score = item["score"]
            if score is not None:
                color = "green" if score >= 60 else "red" if score < 40 else "gray"
                st.badge(
                    f"امتیاز رابطه‌ی بازار برای {symbol}: {score:.0f} از ۱۰۰"
                    + (f" · اثر تخمینی ۲۰ روزه {item['expected_20d'] * 100:+.1f}٪" if item["expected_20d"] is not None else ""),
                    color=color,
                    icon=":material/hub:",
                )
            for line in item["lines"]:
                st.markdown(f"- {line}")
            if item["betas"]:
                st.dataframe(
                    pd.DataFrame(item["betas"]),
                    hide_index=True,
                    key="deep_symbol_betas",
                    alt=f"حساسیت {symbol} به دلار، بازده اوراق، نفت، طلا، نوسان و بازار سهام",
                    column_config={
                        "همبستگی": st.column_config.NumberColumn(format="%.2f"),
                        "بتا": st.column_config.NumberColumn(format="%.2f"),
                        "اثر تخمینی ۲۰ روزه ٪": st.column_config.NumberColumn(format="%+.2f"),
                    },
                )
            for line in item["valuation"]["lines"]:
                st.markdown(f"- {line}")
            st.caption(
                "اثر تخمینی از بتای تاریخی نماد به هر محرک و حرکت ۲۰ روزه‌ی همان محرک می‌آید؛ یک برآورد آماری"
                " است و پیش‌بینی قطعی نیست. روابط بازار با تغییر رژیم اقتصادی عوض می‌شوند."
            )
            if packed["news"]["count"]:
                top_news = sorted(packed["news"]["items"], key=lambda row: -row.get("impact", 0))[:4]
                st.caption(
                    f"اخبار {symbol}: لحن {packed['news']['label']} · "
                    + "؛ ".join(
                        f"«{row['title']}» (اثر {row['impact']}, {row['horizon']})" for row in top_news
                    )
                )
        for problem in ctx.get("missing") or []:
            st.caption(f"داده‌ی {deep.UNIVERSE.get(problem, problem)} دریافت نشد و از محاسبه کنار گذاشته شد.")
