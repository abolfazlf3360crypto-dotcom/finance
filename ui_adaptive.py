"""Adaptive tab: walk-forward multi-strategy test with a hidden two-year holdout."""

from __future__ import annotations

import streamlit as st

import adaptive
from market_data import load_close
from ui_common import chart_frame, safe_choice, time_chart

HOLDOUT = adaptive.HOLDOUT


@st.cache_data(ttl=1800, show_spinner=False)
def _run(symbol: str, max_dd: float, fee_pct: float) -> dict:
    close = load_close(symbol, "max").dropna()
    return adaptive.run(close, max_dd=max_dd, fee=fee_pct)


@st.fragment
def adaptive_panel(symbols: tuple[str, ...]) -> None:
    if not symbols:
        st.warning("حداقل یک نماد بنویسید تا موتور تطبیقی اجرا شود.", title="موتور تطبیقی")
        return
    st.caption(
        "موتور تطبیقی چنداستراتژی: روند، مومنتوم، بازگشت به میانگین و شکست. هر چند وقت یک بار"
        " هر استراتژی فقط با داده‌ی گذشته دوباره امتحان می‌شود؛ نسخه‌ی بهتر جای قبلی را می‌گیرد"
        " و اگر نسخه‌ی جدید بد عمل کند، به‌طور خودکار به نسخه‌ی قبلی برمی‌گردد. استراتژی ضعیف"
        " در وضعیت فعلی بازار کنار گذاشته می‌شود. دو سال آخر برای آزمون نهایی کنار گذاشته شده است."
    )
    with st.container(horizontal=True, vertical_alignment="bottom"):
        symbol = safe_choice("نماد موتور تطبیقی", list(symbols), "adaptive_symbol")
        max_dd_pct = st.slider("سقف افت سرمایه ٪", 10, 50, 25, key="adaptive_max_dd")
        fee_pct = st.number_input(
            "کارمزد هر معامله ٪", min_value=0.0, max_value=5.0, value=0.1, step=0.05, key="adaptive_fee"
        )
    try:
        close = load_close(symbol, "max").dropna()
    except Exception as error:  # noqa: BLE001 - shown to the user as text
        st.error(f"دریافت داده ناموفق بود: {error}")
        return
    if len(close) < adaptive.MIN_ROWS:
        st.warning("برای این نماد داده‌ی کافی نیست (حدود ۷ سال لازم است).")
        return
    fee = float(fee_pct) / 100
    with st.skeleton(height=420):
        result = _run(symbol, float(max_dd_pct) / 100, fee)
        table, curves = adaptive.report(result, end=-HOLDOUT, fee=fee)
        st.subheader("آزمون گام‌به‌گام (بدون دو سال آخر)", anchor=False)
        st.dataframe(
            table,
            key="adaptive_report",
            alt="مقایسه‌ی موتور تطبیقی با خرید و نگهداری: "
            + "؛ ".join(
                f"{column}: بازده سالانه {table.loc['بازده سالانه ٪', column]:+.1f}٪،"
                f" بیشترین افت {table.loc['بیشترین افت ٪', column]:+.1f}٪"
                for column in table.columns
            ),
        )
        chart = chart_frame({name: curves[name] for name in curves.columns})
        time_chart(
            chart,
            list(curves.columns),
            alt="نمودار ارزش حساب دمو برای موتور تطبیقی و خرید و نگهداری در آزمون گام‌به‌گام",
            key="chart_adaptive_equity",
            height=360,
            value_format="%,.0f",
        )
        st.caption(
            "سقف افت سرمایه یک هدف کنترلی است و تضمین نیست. کارمزد در هر تغییر وضعیت کسر شده است."
        )
        if st.checkbox(
            "نمایش دو سال کنارگذاشته‌شده (اگر بعد از دیدنش تنظیمات را عوض کنی، دیگر آزمون پاک نیست)",
            key="adaptive_show_holdout",
        ):
            holdout_table, _ = adaptive.report(result, begin=-HOLDOUT, fee=fee)
            st.dataframe(holdout_table, key="adaptive_holdout")
        st.subheader(f"انتخاب فعلی: {result['chosen']}", anchor=False)
        st.dataframe(result["health"], hide_index=True, key="adaptive_health")
        st.subheader("تاریخچه‌ی تغییرات", anchor=False)
        events = result["events"].iloc[::-1]
        st.dataframe(events, hide_index=True, key="adaptive_events")
        st.download_button(
            "دانلود تاریخچه",
            events.to_csv(index=False).encode("utf-8-sig"),
            file_name=f"{symbol}_history.csv",
            mime="text/csv",
            icon=":material/download:",
            key="download_adaptive_history",
        )
        st.caption(
            "این آزمون روی داده‌ی گذشته است و تضمین آینده نیست؛ برای سنجش منطق سیستم است، نه توصیه‌ی معامله."
        )
