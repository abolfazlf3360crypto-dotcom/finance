"""Persistent demo-account test tab: forward paper trading that selects the setup."""

from __future__ import annotations

import pandas as pd
import streamlit as st

import paper_lab
from ui_common import chart_frame, time_chart


@st.cache_data(ttl=600, show_spinner=False)
def _refresh(start: str, initial: float, fee_pct: float, symbols: tuple[str, ...]) -> dict:
    return paper_lab.update(list(symbols))


@st.fragment(run_every="300s")
def paper_panel(symbols: tuple[str, ...]) -> None:
    if not symbols:
        st.warning("حداقل یک نماد بنویسید تا آزمون حساب دمو اجرا شود.", title="آزمون دائم دمو")
        return
    state = paper_lab.ensure_state()
    st.caption(
        "این حساب آزمایشی از تاریخ شروع ذخیره‌شده (بار اول ۶ ماه قبل) تا امروز جلو می‌رود: سیگنال هر روز"
        " روی قیمت روز بعد اعمال می‌شود و کارمزد کسر می‌شود. هر روش و هر نماد حساب جدا دارد تا معلوم شود"
        " کدام ستاپ معاملاتی واقعاً کار می‌کند. هر ۵ دقیقه و با هر بار باز کردن داشبورد خودکار به‌روز می‌شود."
    )
    with st.skeleton(height=420):
        try:
            outcome = _refresh(state["start"], float(state["initial"]), float(state["fee_pct"]), tuple(symbols))
        except Exception as error:  # noqa: BLE001 - shown to the user as text
            st.error(f"اجرای آزمون ناموفق بود: {error}", title="آزمون دائم دمو")
            return
        data = outcome["data"]
        pick = outcome["recommendation"]
        ranking, setups = paper_lab.tables(data)
        if not data["methods"]:
            if data["days"] == 0 and data["effective_start"] is None:
                st.info(
                    f"آزمون دائم دمو از {state['start']} ثبت شده و منتظر اولین روز معاملاتی بعد از آن است."
                    " به‌محض رسیدن قیمت جدید، حساب همه‌ی روش‌ها و نمادها ساخته و رتبه‌بندی می‌شود.",
                    title="آزمون دائم دمو",
                    icon=":material/hourglass_top:",
                )
            else:
                st.warning("نمادی با داده‌ی کافی برای حساب دمو پیدا نشد.", title="آزمون دائم دمو")
            for problem in data["problems"]:
                st.caption(problem)
            return
        start_text = data["effective_start"].strftime("%Y-%m-%d") if data["effective_start"] is not None else data["start"]
        as_of_text = data["as_of"].strftime("%Y-%m-%d") if data["as_of"] is not None else "—"
        st.caption(
            f"شروع آزمون: {start_text} · آخرین داده: {as_of_text} · {data['days']} روز کاری"
            f" · سرمایه‌ی اولیه {data['initial']:,.0f} · کارمزد هر معامله {data['fee_pct']}٪"
        )
        if pick is not None:
            with st.grid(4, gap="medium"):
                st.metric("روزهای آزمون", data["days"], format="%d", icon=":material/event:", border=True, height="stretch")
                st.metric(
                    "روش پیشنهادی فعلی",
                    pick["method_label"],
                    icon=":material/emoji_events:",
                    border=True,
                    height="stretch",
                    help="بیشترین شارپ در حساب دمو از تاریخ شروع آزمون",
                )
                top_hold = (data["methods"].get("buy_hold") or {}).get("stats") or {}
                st.metric(
                    "بازده روش پیشنهادی",
                    pick["return_pct"],
                    f"{(pick['return_pct'] or 0) - (top_hold.get('بازده کل ٪') or 0):+.1f} نسبت به خرید و نگهداری",
                    format="%+.1f%%",
                    delta_color="off",
                    border=True,
                    height="stretch",
                )
                st.metric(
                    "بازده خرید و نگهداری",
                    top_hold.get("بازده کل ٪"),
                    format="%+.1f%%",
                    border=True,
                    height="stretch",
                )
            body = pick["reason"] + f" ستاپ پیشنهادی: {pick['symbol_text']}."
            if pick["provisional"]:
                st.warning(body, title="ستاپ معاملاتی فعلی", icon=":material/hourglass_top:")
            else:
                st.info(body, title="ستاپ معاملاتی فعلی", icon=":material/insights:")
        st.subheader("رتبه‌بندی روش‌ها در حساب دمو", anchor=False)
        st.dataframe(
            ranking,
            hide_index=True,
            key="paper_ranking",
            height=min(420, 38 * len(ranking) + 44),
            alt="رتبه‌بندی روش‌ها در حساب دمو از تاریخ شروع آزمون: "
            + "؛ ".join(f"{row['روش']} بازده {row['بازده کل ٪']:+.1f}٪" for _, row in ranking.iterrows()),
            column_config={
                "روش": st.column_config.TextColumn(pinned=True, width="medium"),
                "بازده کل ٪": st.column_config.NumberColumn(format="%+.1f"),
                "بازده سالانه ٪": st.column_config.NumberColumn(format="%+.1f"),
                "بیشترین افت ٪": st.column_config.NumberColumn(format="%.1f"),
                "شارپ": st.column_config.NumberColumn(format="%.2f"),
                "معاملات": st.column_config.NumberColumn(format="%d"),
                "نرخ برد ٪": st.column_config.NumberColumn(format="%.1f"),
                "ضریب سود": st.column_config.NumberColumn(format="%.2f"),
                "روزهای در بازار ٪": st.column_config.NumberColumn(format="%.1f"),
                "امتیاز": st.column_config.NumberColumn(format="%.2f", help="شارپ؛ نسبت بازده به نوسان در دوره‌ی آزمون"),
            },
        )
        curves = {data["labels"].get(method, method): account["equity"] for method, account in data["methods"].items()}
        chart = chart_frame(curves)
        time_chart(
            chart,
            list(curves),
            alt="نمودار ارزش حساب دمو برای همه‌ی روش‌ها از تاریخ شروع آزمون تا امروز",
            key="chart_paper_equity",
            height=360,
            value_format="%,.0f",
        )
        st.caption("هر خط ارزش حساب یک روش از تاریخ شروع آزمون است. خط‌های کوتاه‌تر یعنی آن روش در آن روزها معامله‌ای نداشته است.")

        st.subheader("ستاپ هر روش و نماد", anchor=False)
        st.caption(
            "وضعیت فعلی یعنی همین امروز آن روش روی آن نماد «در بازار» است یا «نقد». ردیف‌ها بر پایه‌ی شارپ"
            " دوره‌ی آزمون مرتب شده‌اند؛ ردیف‌های بالاتر برای ستاپ معاملاتی فعلی مناسب‌ترند."
        )
        if len(setups):
            st.dataframe(
                setups,
                hide_index=True,
                key="paper_setups",
                height=min(520, 38 * len(setups) + 44),
                alt="ستاپ هر روش و نماد در حساب دمو: "
                + "؛ ".join(
                    f"{row['روش']} روی {row['نماد']} ({row['وضعیت فعلی']}) بازده {row['بازده کل ٪']:+.1f}٪"
                    for _, row in setups.head(6).iterrows()
                ),
                column_config={
                    "روش": st.column_config.TextColumn(pinned=True, width="medium"),
                    "نماد": st.column_config.TextColumn(pinned=True),
                    "وضعیت فعلی": st.column_config.TextColumn(width="small"),
                    "تاریخ تغییر وضعیت": st.column_config.TextColumn(width="small"),
                    "بازده کل ٪": st.column_config.NumberColumn(format="%+.1f"),
                    "بازده سالانه ٪": st.column_config.NumberColumn(format="%+.1f"),
                    "بیشترین افت ٪": st.column_config.NumberColumn(format="%.1f"),
                    "شارپ": st.column_config.NumberColumn(format="%.2f"),
                    "معاملات": st.column_config.NumberColumn(format="%d"),
                    "نرخ برد ٪": st.column_config.NumberColumn(format="%.1f"),
                },
            )
            st.download_button(
                "دانلود جدول ستاپ‌ها (CSV)",
                setups.to_csv(index=False).encode("utf-8-sig"),
                file_name="paper-setups.csv",
                mime="text/csv",
                icon=":material/download:",
                key="download_paper_setups",
            )
        picks_again = st.button("به‌روزرسانی حالا", icon=":material/refresh:", key="paper_refresh")
        if picks_again:
            _refresh.clear()
            st.rerun(scope="fragment")
        st.subheader("تاریخچه‌ی انتخاب روزانه", anchor=False)
        log = pd.DataFrame(state.get("log") or [])
        if len(log):
            st.dataframe(log.iloc[::-1], hide_index=True, key="paper_log")
            st.download_button(
                "دانلود تاریخچه‌ی آزمون (CSV)",
                log.to_csv(index=False).encode("utf-8-sig"),
                file_name="paper-log.csv",
                mime="text/csv",
                icon=":material/download:",
                key="download_paper_log",
            )
        else:
            st.caption("هنوز تاریخچه‌ای ثبت نشده است؛ بعد از هر روز کاری یک ردیف اضافه می‌شود.")
        with st.expander("شروع دوباره‌ی آزمون (تاریخچه پاک می‌شود)"):
            st.caption(
                "تاریخ شروع آزمون ذخیره می‌شود تا نتیجه واقعاً رو به جلو باشد. اگر از نو شروع کنی،"
                " همه‌ی حساب‌ها از امروز با سرمایه و کارمزد جدید ساخته می‌شوند و تاریخچه پاک می‌شود."
            )
            new_initial = st.number_input(
                "سرمایه‌ی اولیه‌ی جدید", min_value=1000.0, max_value=10_000_000.0, value=float(state["initial"]), step=10_000.0, key="paper_new_initial"
            )
            new_fee = st.number_input(
                "کارمزد هر معامله ٪", min_value=0.0, max_value=5.0, value=float(state["fee_pct"]), step=0.05, key="paper_new_fee"
            )
            if st.button("شروع دوباره از امروز", icon=":material/restart_alt:", key="paper_reset"):
                paper_lab.reset(initial=float(new_initial), fee_pct=float(new_fee))
                _refresh.clear()
                st.rerun(scope="fragment")
        st.caption(
            "این آزمون روی داده‌ی گذشته و آینده‌ی نزدیک است و تضمین سود نیست. سیگنال‌های خبری در آن نیستند."
            " برای مقایسه‌ی بلندمدت روش‌ها از تب «بک تست و حساب دمو» استفاده کن."
        )
        for problem in data["problems"]:
            st.caption(problem)
