"""Dashboard panels: today's summary, market pulse and the recession filter."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from intelligence import (
    inversion_episodes,
    market_brief,
    recession_model,
    risk_reason,
)
from market_data import (
    day_change,
    indicators,
    load_close,
    load_macro,
    load_many,
    load_quote_many,
    signal_rows,
    verdict_label,
)
from ui_common import SNAPSHOT, chart_frame, recession_areas, time_chart


@st.fragment(parallel=True)
def overview_panel() -> None:
    with st.skeleton(height=230):
        macro = load_macro()
        series = macro["series"]
        model = recession_model(
            series.get("T10Y2Y"),
            series.get("T10Y3M"),
            series.get("UNRATE"),
            series.get("ICSA"),
            series.get("BAMLH0A0HYM2"),
        )
        closes, _ = load_many(["SPY", "^VIX"])
        spy = closes.get("SPY")
        vix = closes.get("^VIX")
        verdict = gap = tech_score = None
        if spy is not None and len(spy) >= 260:
            frame = indicators(spy)
            verdict, tech_score = verdict_label([ok for _, ok in signal_rows(frame)])
            last = frame.iloc[-1]
            if pd.notna(last.sma200):
                gap = float(last.close / last.sma200 - 1)
        vix_now = float(vix.iloc[-1]) if vix is not None and len(vix) >= 2 else None
        if model is None and verdict is None:
            st.error("داده‌ی تحلیل دریافت نشد.", title="تحلیل امروز")
            for problem in macro["problems"]:
                st.caption(problem)
            return
        with st.grid(4, gap="medium"):
            if model is not None:
                st.metric(
                    f"ریسک رکود ({model['label']})",
                    float(model["total"]),
                    format="%.0f",
                    icon=":material/trending_down:",
                    chart_data=[float(value) for value in model["history"].tail(180).tolist()],
                    chart_type="line",
                    border=True,
                    height="stretch",
                    help="میانگین وزنی شیب منحنی بازده، قاعده‌ی سهم، ادعاهای بیکاری و اسپرد اوراق پرمخاطره. عدد بالاتر یعنی ریسک بیشتر.",
                )
                spread_series = series.get("T10Y2Y")
                spark = [float(value) for value in spread_series.tail(180).tolist()] if spread_series is not None else None
                st.metric(
                    "اسپرد ۱۰ منهای ۲ ساله",
                    float(model["spread_2y"]),
                    float(model["spread_2y"] - model["spread_2y_previous"]),
                    format="%.2f",
                    delta_color="off",
                    delta_description="تغییر نسبت به روز قبل، واحد درصد",
                    icon=":material/account_balance:",
                    chart_data=spark,
                    chart_type="line",
                    border=True,
                    height="stretch",
                    help=f"آخرین داده {model['as_of']:%Y-%m-%d}",
                )
            if verdict is not None:
                st.metric(
                    f"روند S&P 500 ({tech_score} از ۴ شرط)",
                    verdict,
                    icon=":material/show_chart:",
                    chart_data=[float(value) for value in spy.tail(90).tolist()],
                    chart_type="area",
                    border=True,
                    height="stretch",
                    help="چهار شرط: قیمت و میانگین ۵۰ بالای میانگین ۲۰۰، مکدی مثبت، آر‌اس‌آی زیر ۷۰",
                )
            if vix_now is not None:
                st.metric(
                    "نوسان (VIX)",
                    vix_now,
                    f"{day_change(vix) * 100:+.2f}%",
                    format="%.2f",
                    delta_color="inverse",
                    delta_description="نسبت به دیروز",
                    icon=":material/bolt:",
                    chart_data=[float(value) for value in vix.tail(90).tolist()],
                    chart_type="area",
                    border=True,
                    height="stretch",
                )
        lines = market_brief(model, verdict, tech_score, gap, vix_now)
        if lines:
            body = " ".join(lines)
            if model is None:
                st.info(body, title="جمع‌بندی امروز")
            elif model["total"] >= 65:
                st.error(body, title="جمع‌بندی امروز")
            elif model["total"] >= 45:
                st.warning(body, title="جمع‌بندی امروز")
            else:
                st.success(body, title="جمع‌بندی امروز")


@st.fragment(parallel=True, run_every="60s")
def snapshot_panel() -> None:
    with st.skeleton(height=180):
        snapshot_symbols = tuple(symbol for symbol, *_ in SNAPSHOT)
        series_map, problems = load_many(list(snapshot_symbols))
        quotes = load_quote_many(snapshot_symbols)
        items = []
        for symbol, label, delta_color, icon in SNAPSHOT:
            close = series_map.get(symbol)
            quote = quotes.get(symbol) or {}
            if close is None or len(close) < 2:
                continue
            if quote.get("price"):
                price = float(quote["price"])
                change = price / float(quote["previous"]) - 1 if quote.get("previous") else day_change(close)
                help_text = f"قیمت زنده از یاهو، ساعت {quote.get('fetched') or '—'} (با تأخیر کوتاه)"
            else:
                price = float(close.iloc[-1])
                change = day_change(close)
                help_text = f"آخرین قیمت {close.index[-1]:%Y-%m-%d}"
            items.append((label, close, price, change, delta_color, icon, help_text))
        if not items:
            st.error("قیمت شاخص‌های اصلی دریافت نشد.", title="نبض بازار")
        else:
            with st.grid(len(items), gap="medium"):
                for label, close, price, change, delta_color, icon, help_text in items:
                    st.metric(
                        label,
                        price,
                        f"{change * 100:+.2f}%",
                        format="%,.2f",
                        delta_description="نسبت به دیروز",
                        delta_color=delta_color,
                        chart_data=[float(value) for value in close.tail(90).tolist()],
                        chart_type="area",
                        border=True,
                        height="stretch",
                        icon=icon,
                        help=help_text,
                    )
            st.caption(
                "قیمت‌ها هر ۶۰ ثانیه از یاهو تازه می‌شوند. قیمت لحظه‌ای معمولاً با تأخیر ۱۵ تا ۲۰ دقیقه است."
            )
        for problem in problems:
            st.caption(problem)


@st.fragment(parallel=True)
def recession_panel() -> None:
    with st.skeleton(height=560):
        macro = load_macro()
        series = macro["series"]
        model = recession_model(
            series.get("T10Y2Y"),
            series.get("T10Y3M"),
            series.get("UNRATE"),
            series.get("ICSA"),
            series.get("BAMLH0A0HYM2"),
        )
        if model is None:
            st.error("داده‌ی منحنی بازده از FRED دریافت نشد.", title="فیلتر رکود")
            for problem in macro["problems"]:
                st.caption(problem)
            return
        spread = series.get("T10Y2Y")
        spy_max = None
        try:
            spy_max = load_close("SPY", "max")
        except Exception:  # noqa: BLE001 - the episode table is optional
            spy_max = None
        episodes = inversion_episodes(spread, series.get("USREC"), spy_max)
        yield_range = st.segmented_control(
            "بازه‌ی نمودار منحنی بازده",
            ["کل تاریخ (از ۱۹۷۶)", "از ۱۹۹۰", "۲۰ سال اخیر"],
            default="کل تاریخ (از ۱۹۷۶)",
            required=True,
            key="yield_range",
        )
        if yield_range.startswith("کل"):
            yield_start = "1976-01-01"
        elif "۱۹۹۰" in yield_range:
            yield_start = "1990-01-01"
        else:
            yield_start = (pd.Timestamp.today() - pd.DateOffset(years=20)).strftime("%Y-%m-%d")

        with st.grid(4, gap="medium"):
            st.metric(
                "اسپرد ده‌ساله منهای دوساله",
                float(model["spread_2y"]),
                float(model["spread_2y"] - model["spread_2y_previous"]),
                format="%.2f",
                delta_color="off",
                delta_description="تغییر نسبت به روز قبل، واحد درصد",
                icon=":material/account_balance:",
                chart_data=[float(value) for value in spread.tail(250).tolist()],
                chart_type="line",
                border=True,
                height="stretch",
                help=f"آخرین داده {model['as_of']:%Y-%m-%d}. زیر صفر یعنی وارونه.",
            )
            st.metric(
                f"شاخص ریسک رکود ({model['label']})",
                float(model["total"]),
                format="%.0f",
                icon=":material/warning:",
                chart_data=[float(value) for value in model["history"].tail(250).tolist()],
                chart_type="area",
                border=True,
                height="stretch",
                help="میانگین وزنی پنج جزء جدول پایین. این عدد یک مدل ساده است و پیش‌بینی رسمی نیست.",
            )
            if model["sahm"] is not None:
                st.metric(
                    f"قاعده‌ی سهم ({'فعال' if model['sahm'] >= 0.5 else 'آرام'})",
                    float(model["sahm"]),
                    format="%.2f",
                    icon=":material/groups:",
                    border=True,
                    height="stretch",
                    help="میانگین سه‌ماهه‌ی بیکاری منهای کمترین مقدار آن در دوازده ماه قبل. بالای ۰٫۵ نشانه‌ی رکود است.",
                )
            if model["credit"] is not None and series.get("BAMLH0A0HYM2") is not None:
                oas = series["BAMLH0A0HYM2"]
                st.metric(
                    "اسپرد اوراق پرمخاطره",
                    float(model["credit"]),
                    float(oas.iloc[-1] - oas.iloc[-2]) if len(oas) > 1 else 0.0,
                    format="%.2f",
                    delta_color="off",
                    delta_description="تغییر نسبت به روز قبل، واحد درصد",
                    icon=":material/warning:",
                    border=True,
                    height="stretch",
                    help="اختلاف بازده اوراق شرکتی با ریسک بالا و اوراق خزانه. بالا رفتن آن نشانه‌ی فشار در بازار اعتبار است.",
                )

        body = risk_reason(model)
        title = f"ریسک رکود: {model['label']} ({model['total']:.0f} از ۱۰۰)"
        if model["total"] >= 65:
            st.error(body, title=title)
        elif model["total"] >= 45:
            st.warning(body, title=title)
        elif model["total"] >= 25:
            st.info(body, title=title)
        else:
            st.success(body, title=title)

        components = pd.DataFrame(
            [
                {
                    "جزء": item["label"],
                    "مقدار فعلی": item["value_text"],
                    "ریسک (۰–۱۰۰)": round(item["risk"], 1),
                    "وزن ٪": round(item["weight"] * 100, 0),
                }
                for item in model["components"]
            ]
        )
        st.dataframe(
            components,
            hide_index=True,
            key="risk_components",
            height=215,
            alt=f"اجزای شاخص ریسک رکود؛ عدد نهایی {model['total']:.0f} از ۱۰۰ است",
            column_config={
                "مقدار فعلی": st.column_config.TextColumn(width="medium"),
                "ریسک (۰–۱۰۰)": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.1f"),
                "وزن ٪": st.column_config.NumberColumn(format="%.0f"),
            },
        )

        columns: dict[str, pd.Series] = {}
        if spread is not None:
            columns["ده‌ساله منهای دوساله"] = spread.loc[yield_start:]
        if series.get("T10Y3M") is not None:
            columns["ده‌ساله منهای سه‌ماهه"] = series["T10Y3M"].loc[yield_start:]
        if columns:
            plotted = chart_frame(columns)
            if model["inverted_now"]:
                status = "وارونه"
            elif model["inverted_recently"]:
                status = "مثبت، پس از وارونگی در سه سال اخیر"
            else:
                status = "عادی"
            time_chart(
                plotted,
                list(columns),
                alt=(
                    f"منحنی بازده آمریکا از {yield_start[:4]} تا امروز؛ اسپرد ده‌ساله منهای دوساله الان "
                    f"{model['spread_2y']:+.2f} واحد درصد و وضعیت {status} است"
                ),
                key="chart_yield_curve",
                height=360,
                marks=[{"yAxis": 0, "label": {"formatter": "صفر"}}],
                areas=recession_areas(series.get("USREC"), yield_start),
                value_format="%.2f",
            )
            st.caption(
                "نوارهای کم‌رنگ، دوره‌های رکود رسمی آمریکا هستند (سری USREC از FRED)."
                " اسپرد ده‌ساله منهای دوساله از ۱۹۷۶ و اسپرد سه‌ماهه از ۱۹۸۲ در FRED موجود است."
            )

        st.subheader("بعد از وارونگی‌های گذشته چه شد؟", anchor=False)
        if episodes["rows"]:
            shown = pd.DataFrame(episodes["rows"][-8:])
            shown["فاصله تا رکود (ماه)"] = shown["فاصله تا رکود (ماه)"].map(
                lambda value: "—" if pd.isna(value) else f"{value:.0f}"
            )
            for column in ("بازده S&P تا ۱۲ ماه ٪", "بیشترین افت S&P تا ۲ سال ٪"):
                shown[column] = shown[column].map(
                    lambda value: "—" if pd.isna(value) else f"{value:+.1f}"
                )
            st.dataframe(
                shown,
                hide_index=True,
                key="inversion_episodes",
                alt=episodes["summary"],
                column_config={
                    "کمترین اسپرد": st.column_config.NumberColumn(format="%.2f"),
                    "فاصله تا رکود (ماه)": st.column_config.TextColumn(),
                    "بازده S&P تا ۱۲ ماه ٪": st.column_config.TextColumn(),
                    "بیشترین افت S&P تا ۲ سال ٪": st.column_config.TextColumn(),
                },
            )
            st.caption(episodes["summary"])
            st.caption(
                "رکود از سری USREC در FRED و بازده و افت از قیمت تاریخی S&P 500 محاسبه شده است."
                " تعداد نمونه‌ها کم است و گذشته تضمین آینده نیست."
            )
        else:
            st.caption("وارونگی‌ای با شرایط این جدول پیدا نشد.")
        for problem in macro["problems"]:
            st.caption(problem)
