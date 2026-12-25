"""Settings tab: package download, my stocks, current code and custom code."""

from __future__ import annotations

import streamlit as st

from settings_tools import (
    PLUGIN_TEMPLATE,
    build_zip,
    custom_code,
    delete_custom,
    language_of,
    load_plugins,
    load_watchlist,
    read_source,
    run_analyze,
    save_custom,
    source_options,
)
from ui_common import (
    add_watchlist_clicked,
    build_context,
    remove_watchlist_clicked,
    safe_choice,
)


@st.fragment
def settings_panel(symbols: tuple[str, ...], horizon: int) -> None:
    st.subheader("دانلود کل پکیج (دانلود همه‌ی سایت)", anchor=False)
    with st.container(border=True):
        st.caption(
            "یک فایل ZIP از کل سایت: همه‌ی کدهای پایتون، فایل‌های اصلی و شخصی، تنظیمات ظاهر و سرور،"
            " راهنمای اجرا و اسکریپت‌های شروع. کلید API (ai_config.json) و پوشه‌های کش داخلش نیست."
        )
        st.download_button(
            "دانلود کل پکیج (ZIP)",
            build_zip(),
            file_name="dideban-bazaar.zip",
            mime="application/zip",
            icon=":material/folder_zip:",
            key="download_all",
        )

    st.subheader("سهام‌های من (افزودن سهام جدید)", anchor=False)
    st.caption(
        "هر نماد یاهو را می‌توانی اضافه کنی: سهام آمریکا و ژاپن، شاخص، صندوق، ارز دیجیتال."
        " این فهرست ذخیره می‌ماند و در فیلتر نمادها، تحلیل، هوش مصنوعی و بک‌تست استفاده می‌شود."
    )
    watch_message = st.session_state.pop("watch_message", None)
    if watch_message:
        kind, text = watch_message
        if kind == "success":
            st.success(text)
        elif kind == "info":
            st.info(text)
        else:
            st.error(text)
    with st.container(horizontal=True, vertical_alignment="bottom"):
        st.text_input(
            "نماد جدید",
            key="watch_new",
            placeholder="مثلاً TSLA یا 0700.HK یا BTC-USD",
            help="نماد را همان‌طور که در یاهو فایننس است بنویس.",
        )
        st.button("افزودن سهام", icon=":material/add:", key="watch_add", on_click=add_watchlist_clicked)
    watch = load_watchlist()
    st.caption("فهرست فعلی (برای حذف، روی نماد بزن):")
    with st.container(horizontal=True):
        for item in watch:
            st.button(
                item,
                key=f"watch_rm_{item}",
                icon=":material/close:",
                help="حذف این نماد از فهرست",
                on_click=remove_watchlist_clicked,
                args=(item,),
            )

    st.subheader("کدهای فعلی", anchor=False)
    options = source_options()
    if options:
        labels = dict(options)
        choice = safe_choice(
            "فایل", [name for name, _ in options], "settings_file", format_func=lambda name: labels.get(name, name)
        )
        code_text = read_source(choice)
        st.download_button(
            "دانلود همین فایل",
            code_text,
            file_name=choice.split("/")[-1],
            mime="text/plain",
            icon=":material/download:",
            key=f"download_{choice}",
        )
        st.code(code_text, language=language_of(choice), line_numbers=True, height=520)

    st.subheader("افزودن کد جدید", anchor=False)
    st.caption(
        "کد شخصی در پوشه‌ی custom/ ذخیره می‌شود و در «کدهای فعلی» و دانلود کل سیستم می‌آید."
        " اگر تابع analyze(context) داشته باشد، در بخش پایین اجرا می‌شود."
        " اگر تابع signal(frame, info) داشته باشد، به‌عنوان یک روش جدید در بک‌تست اضافه می‌شود."
        " نمونه‌ی context: symbol، price، frame (قیمت و شاخص‌ها)، info، fund، plan، forecast، macro."
    )
    write_tab, upload_tab = st.tabs(["نوشتن کد", "بارگذاری فایل .py"])
    with write_tab:
        with st.form("custom_code_form", border=True):
            name = st.text_input("نام فایل", placeholder="my_filter.py")
            code = st.text_area("کد پایتون", value=PLUGIN_TEMPLATE, height=340)
            submitted = st.form_submit_button("ذخیره‌ی کد", icon=":material/save:")
        if submitted:
            ok, message = save_custom(name, code)
            if ok:
                st.success(f"فایل custom/{message} ذخیره شد.")
                st.rerun(scope="fragment")
            else:
                st.error(message)
    with upload_tab:
        uploaded = st.file_uploader("فایل پایتون", type=["py"], key="custom_upload")
        if uploaded is not None and st.button("ذخیره‌ی فایل بارگذاری‌شده", icon=":material:upload:"):
            try:
                content = uploaded.getvalue().decode("utf-8")
            except UnicodeDecodeError:
                st.error("فایل باید متن UTF-8 باشد.")
            else:
                ok, message = save_custom(uploaded.name, content)
                if ok:
                    st.success(f"فایل custom/{message} ذخیره شد.")
                    st.rerun(scope="fragment")
                else:
                    st.error(message)

    st.subheader("کدهای شخصی من", anchor=False)
    st.caption("کدهای شخصی روی همین سرور اجرا می‌شوند؛ فقط کدی را اضافه کن که خودت نوشته یا بررسی کرده‌ای.")
    plugins = load_plugins()
    if not plugins:
        st.caption("هنوز کد شخصی نداری. از بخش بالا یکی اضافه کن.")
        return
    symbol = safe_choice("نماد برای اجرای کد", list(symbols), "code_symbol") if symbols else None
    if symbol is None:
        st.caption("برای اجرای کد، اول در فیلترهای بالا یک نماد معتبر بنویس.")
    for plugin in plugins:
        output_key = f"plugin_output_{plugin['name']}"
        tags = []
        if plugin["analyze"]:
            tags.append("analyze دارد")
        if plugin["signal"]:
            tags.append("signal دارد؛ در بک‌تست می‌آید")
        title = plugin["name"]
        if plugin["title"] and plugin["title"] != plugin["name"][:-3]:
            title = f"{plugin['name']} — {plugin['title']}"
        with st.expander(title, expanded=output_key in st.session_state):
            if tags:
                st.caption(" · ".join(tags))
            if plugin["error"]:
                st.error(f"خطا در بارگذاری کد: {plugin['error']}")
            st.code(custom_code(plugin["name"]), language="python", line_numbers=True)
            with st.container(horizontal=True):
                if st.button(
                    "اجرا روی نماد",
                    key=f"run_{plugin['name']}",
                    icon=":material/play_arrow:",
                    disabled=plugin["analyze"] is None or symbol is None,
                ):
                    ctx = build_context(symbol, horizon) if symbol else None
                    if ctx is None:
                        st.session_state[output_key] = "داده‌ی کافی برای این نماد نیست."
                    else:
                        st.session_state[output_key] = run_analyze(plugin["analyze"], ctx)
                if st.button("حذف فایل", key=f"delete_{plugin['name']}", icon=":material/delete:"):
                    delete_custom(plugin["name"])
                    st.session_state.pop(output_key, None)
                    st.rerun(scope="fragment")
            output = st.session_state.get(output_key)
            if output:
                st.markdown(output)
