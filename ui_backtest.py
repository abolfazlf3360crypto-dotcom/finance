"""Backtest lab: compare every method on the demo account over the chosen range."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from adaptive_optimizer import optimize_rsi_walk_forward
from market_data import indicators

from backtest_engine import METHOD_LABELS, annual_returns, backtest_methods, drawdown_series
from settings_tools import load_plugins
from ui_common import safe_choice, time_chart


BT_STATS_COLUMNS = (
    "ارزش نهایی",
    "بازده کل ٪",
    "بازده سالانه ٪",
    "بیشترین افت ٪",
    "نوسان ٪",
    "شارپ",
    "معاملات",
    "نرخ برد ٪",
    "ضریب سود",
    "میانگین بازده معامله ٪",
    "بهترین معامله ٪",
    "بدترین معامله ٪",
    "میانگین روزهای نگهداری",
    "روزهای در بازار ٪",
)


def stats_column_config(first: str) -> dict:
    return {
        first: st.column_config.TextColumn(pinned=True, width="medium"),
        "ارزش نهایی": st.column_config.NumberColumn(format="%,.0f"),
        "بازده کل ٪": st.column_config.NumberColumn(format="%+.1f"),
        "بازده سالانه ٪": st.column_config.NumberColumn(format="%+.1f"),
        "بیشترین افت ٪": st.column_config.NumberColumn(format="%.1f"),
        "نوسان ٪": st.column_config.NumberColumn(format="%.1f"),
        "شارپ": st.column_config.NumberColumn(format="%.2f"),
        "معاملات": st.column_config.NumberColumn(format="%d"),
        "نرخ برد ٪": st.column_config.NumberColumn(format="%.1f"),
        "ضریب سود": st.column_config.NumberColumn(format="%.2f"),
        "میانگین بازده معامله ٪": st.column_config.NumberColumn(format="%+.2f"),
        "بهترین معامله ٪": st.column_config.NumberColumn(format="%+.1f"),
        "بدترین معامله ٪": st.column_config.NumberColumn(format="%+.1f"),
        "میانگین روزهای نگهداری": st.column_config.NumberColumn(format="%.0f"),
        "روزهای در بازار ٪": st.column_config.NumberColumn(format="%.1f"),
    }


@st.fragment
def backtest_panel(symbols: tuple[str, ...]) -> None:
    if not symbols:
        st.warning("حداقل یک نماد بنویسید تا بک‌تست اجرا شود.", title="بک‌تست و حساب دمو")
        return
    st.caption(
        "آزمایشگاه بک‌تست: هر روش تحلیل با حساب دمو مجازی روی همه‌ی نمادهای انتخابی معامله می‌کند"
        " و با خرید و نگهداری و با بازه‌های زمانی مختلف مقایسه می‌شود. معامله در پایان روز بعد از"
        " سیگنال انجام می‌شود و کارمزد در هر خرید و فروش کم می‌شود."
    )
    ranges = {"۳ سال": 3, "۵ سال": 5, "۱۰ سال": 10, "کل تاریخ (۲۶ سال)": None}
    with st.container(horizontal=True, vertical_alignment="bottom"):
        years_label = st.selectbox("بازه‌ی بک‌تست", list(ranges), index=1, key="bt_years")
        initial = st.number_input(
            "سرمایه‌ی اولیه‌ی حساب دمو",
            min_value=1000.0,
            max_value=10_000_000.0,
            value=100000.0,
            step=10000.0,
            key="bt_initial",
        )
        fee_pct = st.number_input(
            "کارمزد هر معامله ٪", min_value=0.0, max_value=5.0, value=0.1, step=0.05, key="bt_fee"
        )
        use_fair = st.checkbox(
            "ارزش‌گذاری در سیستم کامل",
            value=True,
            key="bt_fair",
            help="در سیستم کامل، خرید فقط وقتی مجاز است که قیمت زیر ارزش منصفانه‌ی برآوردی باشد."
            " ارزش منصفانه با داده‌ی فعلی شرکت ساخته شده و برای گذشته ثابت فرض شده است؛"
            " فرضی ساده با خطای شناخته‌شده.",
        )
        single = st.checkbox(
            "فقط یک نماد",
            value=False,
            key="bt_single",
            help="به‌جای همه‌ی نمادهای فهرست، بک‌تست را فقط روی یک نماد اجرا کن.",
        )
    if single:
        single_symbol = safe_choice("نماد بک‌تست", list(symbols), "bt_single_symbol")
        chosen = [single_symbol]
    else:
        chosen = list(symbols)
    years = ranges[years_label]
    plugins = [p for p in load_plugins() if p["signal"] is not None and p["error"] is None]
    labels_preview = dict(METHOD_LABELS)
    for plugin in plugins:
        labels_preview[plugin["name"]] = f"کد: {plugin['title']}"
    if "bt_methods_pick" in st.session_state:
        stored = [key for key in st.session_state["bt_methods_pick"] if key in labels_preview]
        if stored != st.session_state["bt_methods_pick"]:
            st.session_state["bt_methods_pick"] = stored
    picked = st.multiselect(
        "روش‌های تست (هر کدام را نخواهی بردار)",
        list(labels_preview),
        default=list(labels_preview),
        format_func=lambda key: labels_preview.get(key, key),
        key="bt_methods_pick",
    )
    if not picked:
        st.info("حداقل یک روش برای بک‌تست انتخاب کن.")
        return
    with st.skeleton(height=420):
        data = backtest_methods(
            chosen,
            years=years,
            initial=float(initial),
            fee_pct=float(fee_pct) / 100,
            use_fair=use_fair,
            methods=picked,
        )
        problems = data["problems"]
        results = data["results"]
        labels = data["labels"]
        methods = data["methods"]
        closes = data["closes"]
        if not results or not closes:
            st.warning("نمادی با سابقه‌ی کافی برای بک‌تست پیدا نشد.", title="بک‌تست و حساب دمو")
            for problem in problems:
                st.caption(problem)
            return
        rows = [{"روش": labels[method], **result["stats"]} for method, result in results.items()]
        table = pd.DataFrame(rows)[["روش", *BT_STATS_COLUMNS]]
        st.subheader(f"مقایسه‌ی روش‌ها از {min(closes[s].index[0] for s in closes):%Y-%m-%d} تا {max(closes[s].index[-1] for s in closes):%Y-%m-%d}", anchor=False)
        st.dataframe(
            table,
            hide_index=True,
            key="backtest_methods",
            height=min(560, 38 * len(table) + 44),
            alt=(
                f"نتیجه‌ی حساب دمو در بازه‌ی {years_label}: "
                + "؛ ".join(f"{row['روش']} بازده کل {row['بازده کل ٪']:+.1f}٪" for _, row in table.iterrows())
            ),
            column_config=stats_column_config("روش"),
        )
        benchmark = results.get("buy_hold", {}).get("stats") or {}
        ranked = table.dropna(subset=["بازده کل ٪"]).sort_values("بازده کل ٪", ascending=False)
        if len(ranked):
            best = ranked.iloc[0]
            text = f"در این بازه، روش «{best['روش']}» با بازده کل {best['بازده کل ٪']:+.1f}٪ بهترین نتیجه را داشت."
            if benchmark:
                text += (
                    f" خرید و نگهداری {benchmark['بازده کل ٪']:+.1f}٪ بازده و"
                    f" {benchmark['بیشترین افت ٪']:+.1f}٪ بیشترین افت را داشت."
                )
            st.info(text, icon=":material/emoji_events:")

        curves = {
            labels[method]: result["equity"] for method, result in results.items() if len(result["equity"])
        }
        combined = pd.concat(curves, axis=1).sort_index().ffill()
        combined.index.name = "date"
        st.subheader("ارزش حساب دمو در طول زمان", anchor=False)
        time_chart(
            combined.reset_index(),
            list(combined.columns),
            alt="نمودار ارزش حساب دمو برای هر روش در طول بازه‌ی بک‌تست",
            key="chart_backtest_equity",
            height=380,
            value_format="%,.0f",
        )
        st.caption("هر خط ارزش کل حساب دمو در پایان هر روز است. کارمزد در هر تغییر وضعیت کسر شده است.")

        st.subheader("افت سرمایه از سقف قبلی", anchor=False)
        drawdowns = {
            labels[method]: drawdown_series(result["equity"]) * 100
            for method, result in results.items()
            if len(result["equity"])
        }
        down = pd.concat(drawdowns, axis=1).sort_index().ffill()
        down.index.name = "date"
        time_chart(
            down.reset_index(),
            list(down.columns),
            alt="نمودار افت سرمایه از سقف قبلی برای هر روش در طول بازه‌ی بک‌تست، بر حسب درصد",
            key="chart_backtest_drawdown",
            height=260,
            value_format="%.1f",
        )
        st.caption("هر چه خط پایین‌تر برود، افت از بیشترین ارزش قبلی حساب بیشتر بوده است.")

        st.subheader("بازده هر سال", anchor=False)
        annual = pd.DataFrame(
            {
                labels[method]: annual_returns(result["equity"])
                for method, result in results.items()
                if len(result["equity"])
            }
        ).round(1)
        annual.index.name = "سال"
        st.dataframe(
            annual,
            key="backtest_annual",
            alt="جدول بازده درصدی هر روش در هر سال از بازه‌ی بک‌تست",
            column_config={name: st.column_config.NumberColumn(format="%+.1f") for name in annual.columns},
        )
        st.caption(
            "بازده هر سال از ارزش حساب در پایان آن سال نسبت به پایان سال قبل محاسبه شده است؛"
            " برای اولین سال از سرمایه‌ی اولیه."
        )

        method_key = safe_choice(
            "روش برای جزئیات و معاملات",
            methods,
            "bt_method",
            format_func=lambda key: labels.get(key, key),
        )
        result = results[method_key]
        per_symbol = result.get("per_symbol") or {}
        if per_symbol:
            st.subheader(f"نتیجه‌ی هر نماد با روش «{labels[method_key]}»", anchor=False)
            stats_table = pd.DataFrame([{"نماد": symbol, **stats} for symbol, stats in per_symbol.items()])
            stats_table = stats_table[["نماد", *BT_STATS_COLUMNS]]
            st.dataframe(
                stats_table,
                hide_index=True,
                key="backtest_symbol_stats",
                height=min(420, 38 * len(stats_table) + 44),
                alt=(
                    f"نتیجه‌ی روش {labels[method_key]} برای هر نماد: "
                    + "؛ ".join(
                        f"{row['نماد']} بازده {row['بازده کل ٪']:+.1f}٪" for _, row in stats_table.iterrows()
                    )
                ),
                column_config=stats_column_config("نماد"),
            )
            st.caption("سرمایه‌ی اولیه بین نمادها مساوی تقسیم شده؛ بازده هر نماد به سهم خودش است.")
        symbol_key = safe_choice("نماد معاملات", ["همه"] + list(closes), "bt_symbol")
        trades = result["trades"]
        if symbol_key != "همه":
            trades = trades[trades["نماد"] == symbol_key]
        st.subheader(f"معاملات روش «{labels[method_key]}»", anchor=False)
        if len(trades):
            st.dataframe(
                trades,
                hide_index=True,
                key="backtest_trades",
                height=min(420, 38 * len(trades) + 44),
                alt=f"{len(trades)} معامله‌ی روش {labels[method_key]}",
                column_config={
                    "نماد": st.column_config.TextColumn(pinned=True),
                    "قیمت خرید": st.column_config.NumberColumn(format="%,.2f"),
                    "قیمت فروش": st.column_config.NumberColumn(format="%,.2f"),
                    "روزهای نگهداری": st.column_config.NumberColumn(format="%d"),
                    "بازده ٪": st.column_config.NumberColumn(format="%+.1f"),
                },
            )
            st.download_button(
                "دانلود معاملات این روش (CSV)",
                trades.to_csv(index=False).encode("utf-8-sig"),
                file_name=f"trades-{method_key}.csv",
                mime="text/csv",
                icon=":material/download:",
                key="download_trades",
            )
        else:
            st.caption("این روش با این فیلتر در این بازه معامله‌ای انجام نداد و پول نقد ماند.")
        st.download_button(
            "دانلود جدول مقایسه‌ی روش‌ها (CSV)",
            table.to_csv(index=False).encode("utf-8-sig"),
            file_name="backtest-results.csv",
            mime="text/csv",
            icon=":material/download:",
            key="download_results",
        )
        st.caption(
            "بک‌تست روی داده‌ی گذشته است و تضمین آینده نیست. سیگنال خبری در بک‌تست نیست و"
            " ارزش‌گذاری بنیادی با داده‌ی فعلی شرکت سنجیده می‌شود. این تست برای سنجش منطق سیستم است، نه توصیه‌ی معامله."
        )
        for problem in problems:
            st.caption(problem)

        st.divider()
        st.subheader("بهینه‌سازی تطبیقی پارامترهای استراتژی RSI", anchor=False)
        st.caption(
            "این ابزار پارامترهای RSI را در محدوده‌ی محدود جست‌وجو می‌کند؛ "
            "۶۰٪ میانی تاریخچه برای اعتبارسنجی زمانی و ۲۰٪ پایانی فقط برای آزمون نهایی نگه داشته می‌شود. "
            "پارامترها خودکار روی معامله‌ی واقعی اعمال نمی‌شوند."
        )
        optimizer_symbol = safe_choice("نماد بهینه‌سازی", list(closes), "bt_optimizer_symbol")
        if st.button("اجرای بهینه‌سازی Walk-forward", key="run_rsi_optimizer",
                     icon=":material/tune:"):
            try:
                opt_frame = indicators(closes[optimizer_symbol])
                report = optimize_rsi_walk_forward(opt_frame, fee_pct=float(fee_pct) / 100)
            except (ValueError, KeyError) as exc:
                st.warning(str(exc))
            else:
                st.write("**پارامتر منتخب:**", report["params"])
                st.write("**وضعیت انتخاب:**", "پارامتر جایگزین در اعتبارسنجی بهتر بود." if report["status"] == "candidate_selected" else "پارامتر پایه حفظ شد.")
                st.write("**آزمون نهایی خارج از نمونه:**")
                holdout_table = pd.DataFrame([
                    {"مدل": "پارامتر منتخب", **report["holdout"]["candidate"]},
                    {"مدل": "RSI پایه (30/70)", **report["holdout"]["baseline"]},
                ])
                st.dataframe(holdout_table, hide_index=True, use_container_width=True)
                if report["holdout_pass"]:
                    st.info("آزمون نهایی از حداقل شروط داخلی عبور کرد؛ این نتیجه هنوز مجوز معامله‌ی واقعی نیست.")
                else:
                    st.warning("آزمون نهایی ضعیف است؛ این پارامترها را فعال نکن. نسخه‌ی پایه حفظ شود.")
                st.caption(report["warning"])
