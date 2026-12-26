from __future__ import annotations

import os

import streamlit as st

from settings_tools import load_watchlist
from ui_adaptive import adaptive_panel
from ui_ai import ai_panel
from ui_backtest import backtest_panel
from ui_common import HORIZONS, WINDOWS, apply_style, parse_symbols
from ui_dashboard import overview_panel, recession_panel, snapshot_panel
from ui_deep import deep_panel
from ui_markets import markets_panel
from ui_paper import paper_panel
from ui_settings import settings_panel

try:
    _safe_setting = st.secrets.get("APP_CLOUD_SAFE_MODE", "true")
except Exception:
    _safe_setting = os.getenv("APP_CLOUD_SAFE_MODE", "true")
CLOUD_SAFE_MODE = str(_safe_setting).strip().lower() not in {"0", "false", "no", "off"}

st.set_page_config(page_title="دیده‌بان بازار", layout="wide")
apply_style()

st.title("دیده‌بان بازار", icon=":material/monitoring:", anchor=False, text_alignment="right")
st.caption(
    "تحلیل کلان، فیلتر رکود، بنیادی و تکنیکال، نقشه‌ی خرید و فروش، تحلیل عمیق رابطه‌ها و اخبار،"
    " هوش مصنوعی، بک‌تست، آزمون دائم دمو و تنظیمات."
    " قیمت، بنیادی و اخبار از یاهو، شاخص‌های اقتصادی از FRED و خبرهای کلان از چند فید است."
)

if "pending_symbols" in st.session_state:
    st.session_state["symbols"] = st.session_state.pop("pending_symbols")
    try:
        st.query_params.pop("symbols", None)
    except Exception:  # noqa: BLE001 - the URL may carry no such key
        pass
watch_toast = st.session_state.pop("watch_toast", None)
if watch_toast:
    st.toast(watch_toast, icon=":material/check_circle:")
watch_symbols = load_watchlist()
filters = st.columns([2.3, 1.4, 1.2, 0.9], vertical_alignment="bottom")
with filters[0]:
    symbols_text = st.text_input(
        "نمادها",
        ", ".join(watch_symbols),
        key="symbols",
        bind="query-params",
        help="نماد ژاپن را با پسوند .T بنویسید و نمادها را با ویرگول جدا کنید. فهرست ذخیره‌شده در «تنظیمات › سهام‌های من» ساخته می‌شود.",
    )
with filters[1]:
    window_label = st.segmented_control(
        "پنجره‌ی نمودار",
        list(WINDOWS),
        default="۱ سال",
        required=True,
        key="window",
        bind="query-params",
    )
with filters[2]:
    horizon_label = st.segmented_control(
        "افق تحلیل",
        list(HORIZONS),
        default="۶۰ روز",
        required=True,
        key="horizon",
        bind="query-params",
    )
with filters[3]:
    if st.button(
        "به‌روزرسانی قیمت",
        icon=":material/refresh:",
        key="refresh_prices",
        help="پاک کردن داده‌های کش‌شده و دریافت دوباره‌ی قیمت‌ها و شاخص‌های اقتصادی",
    ):
        st.cache_data.clear()
        st.rerun()

chosen = parse_symbols(symbols_text)
chosen_tuple = tuple(chosen)
horizon_days = HORIZONS[horizon_label]

tab_dash, tab_deep, tab_ai, tab_bt, tab_paper, tab_adaptive, tab_settings = st.tabs(
    ["داشبورد", "تحلیل عمیق", "هوش مصنوعی", "بک تست و حساب دمو", "آزمون دائم دمو", "موتور تطبیقی", "تنظیمات"]
)

with tab_dash:
    st.header("تحلیل امروز", icon=":material/insights:", anchor=False, text_alignment="right")
    st.caption("خلاصه‌ی خودکار وضعیت کلان و روند بازار در یک نگاه.")
    with st.skeleton(height=230):
        overview_panel()

    st.header("نبض بازار", icon=":material/vital_signs:", anchor=False, text_alignment="right")
    with st.skeleton(height=180):
        snapshot_panel()

    st.header("فیلتر رکود: اختلاف بازده ۲ ساله و ۱۰ ساله", icon=":material/trending_down:", anchor=False, text_alignment="right")
    st.caption(
        "وقتی بازده اوراق ده‌ساله از دوساله کمتر شود (اسپرد منفی)، منحنی بازده وارونه است."
        " این فیلتر وارونگی را با بیکاری، ادعاهای بیکاری و بازار اعتبار ترکیب می‌کند تا یک شاخص ریسک ۰ تا ۱۰۰ بسازد،"
        " و نشان می‌دهد بعد از وارونگی‌های تاریخی چه اتفاقی افتاده است."
    )
    with st.skeleton(height=560):
        recession_panel()

    st.header("سهام آمریکا و ژاپن", icon=":material/candlestick_chart:", anchor=False, text_alignment="right")
    if not chosen:
        st.warning("حداقل یک نماد بنویسید تا فهرست و نمودارها ساخته شود.", title="نمادها")
    else:
        with st.skeleton(height=420):
            markets_panel(chosen_tuple, WINDOWS[window_label], horizon_days)

with tab_deep:
    st.header("تحلیل عمیق: اخبار، رابطه‌ی بازارها و ارزش‌گذاری", icon=":material/hub:", anchor=False, text_alignment="right")
    deep_panel(chosen_tuple)

with tab_ai:
    st.header("تحلیل با هوش مصنوعی", icon=":material/auto_awesome:", anchor=False, text_alignment="right")
    if CLOUD_SAFE_MODE:
        st.warning("عامل هوش مصنوعی در نسخه‌ی ابری غیرفعال است؛ نسخه‌ی فعلی امکان تغییر فایل‌های برنامه و اجرای کد شخصی دارد.")
    else:
        ai_panel(chosen_tuple, horizon_days)

with tab_bt:
    st.header("بک تست و حساب دمو", icon=":material/science:", anchor=False, text_alignment="right")
    backtest_panel(chosen_tuple)

with tab_paper:
    st.header("آزمون دائم حساب دمو تا مشخص شدن ستاپ معاملاتی", icon=":material/play_circle:", anchor=False, text_alignment="right")
    paper_panel(chosen_tuple)

with tab_adaptive:
    st.header("موتور تطبیقی چنداستراتژی", icon=":material/autorenew:", anchor=False, text_alignment="right")
    adaptive_panel(chosen_tuple)

with tab_settings:
    st.header("تنظیمات و کدها", icon=":material/settings:", anchor=False, text_alignment="right")
    settings_panel(chosen_tuple, horizon_days)
