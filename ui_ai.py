"""AI tab: connect an API key, chat with the dashboard agent and analyze one symbol."""

from __future__ import annotations

import streamlit as st

import local_analyst
from ai_advisor import (
    PRESETS,
    AIError,
    analysis_messages,
    ask,
    clear_config,
    context_payload,
    load_config,
    masked_key,
    save_config,
    stamp,
)
from ai_agent import run_agent
from settings_tools import load_watchlist
from ui_common import build_context, safe_choice


@st.fragment
def ai_panel(symbols: tuple[str, ...], horizon: int) -> None:
    if st.session_state.pop("ai_key_reset", False):
        st.session_state["ai_key"] = ""
    config = load_config()
    st.caption(
        "کلید API خودت را وصل کن تا هوش مصنوعی همین داده‌های داشبورد را تحلیل کند و تصمیم مستقل بدهد."
        " کلید فقط روی همین کامپیوتر در فایل ai_config.json می‌ماند و در دانلود ZIP نمی‌آید."
    )
    if config["api_key"]:
        st.success(f"کلید ذخیره شده است ({masked_key(config['api_key'])}).", icon=":material/key:")
    else:
        st.info("هنوز کلیدی ذخیره نشده است. کلید را در بخش زیر وارد و ذخیره کن.", icon=":material/key_off:")
    with st.expander("تنظیمات اتصال و کلید API", expanded=not bool(config["api_key"])):
        if "ai_provider" not in st.session_state:
            st.session_state["ai_provider"] = config["provider"]
            st.session_state["ai_base"] = config["base_url"]
            st.session_state["ai_model"] = config["model"]

        def apply_preset() -> None:
            preset = PRESETS.get(st.session_state.get("ai_provider"), {"base": "", "model": ""})
            st.session_state["ai_base"] = preset["base"]
            st.session_state["ai_model"] = preset["model"]

        cols = st.columns([1.2, 1.6, 1.2], vertical_alignment="bottom")
        with cols[0]:
            st.selectbox("سرویس‌دهنده", list(PRESETS), key="ai_provider", on_change=apply_preset)
        with cols[1]:
            st.text_input(
                "نشانی API",
                key="ai_base",
                placeholder="https://api.openai.com/v1",
                help="نشانی سازگار با OpenAI؛ بیشتر سرویس‌ها به /v1 ختم می‌شوند.",
            )
        with cols[2]:
            st.text_input("مدل", key="ai_model", placeholder="gpt-4o-mini")
        with st.container(horizontal=True, vertical_alignment="bottom"):
            typed_key = st.text_input(
                "کلید API",
                key="ai_key",
                type="password",
                placeholder=masked_key(config["api_key"]) or "sk-...",
                help="کلید فقط در همین مرورگر می‌ماند و بعد از ذخیره در فایل محلی نگه داشته می‌شود.",
            )
            if st.button(
                "ذخیره‌ی کلید و تنظیمات",
                icon=":material/save:",
                disabled=not (typed_key.strip() or config["api_key"]),
            ):
                save_config(
                    {
                        "provider": st.session_state["ai_provider"],
                        "base_url": st.session_state["ai_base"],
                        "model": st.session_state["ai_model"],
                        "api_key": typed_key.strip() or config["api_key"],
                    }
                )
                st.rerun(scope="fragment")
            if st.button("پاک کردن کلید", icon=":material/delete:", disabled=not bool(config["api_key"])):
                clear_config()
                st.session_state["ai_key_reset"] = True
                st.rerun(scope="fragment")

    config = load_config()
    st.subheader("پرسش از دستیار محلی (بدون کلید API)", anchor=False)
    st.caption(
        "این دستیار بدون اینترنت و بدون کلید جواب می‌دهد: از قیمت، بنیادی، نسبت‌های P/E، اخبار وزندار،"
        " رابطه‌ی دلار و طلا و نفت و بازده اوراق، و نتیجه‌ی آزمون دائم دمو."
        " موضوع‌هایی مثل «P/E»، «اخبار»، «رابطه‌ی دلار و طلا»، «ستاپ دمو» یا «تحلیل کن» را بپرس."
    )
    if symbols:
        with st.container(horizontal=True, vertical_alignment="bottom"):
            local_symbol = safe_choice("نماد", list(symbols), "local_symbol")
            local_question = st.text_input(
                "سوال تو",
                key="local_question",
                placeholder="مثلاً: P/E این سهم چطور است؟ | کدام ستاپ دمو بهتر است؟ | رابطه‌ی دلار و طلا چیست؟",
            )
            local_clicked = st.button("بپرس", icon=":material/quiz:", key="local_ask")
        if local_clicked:
            if not local_question.strip():
                st.info("سوال را بنویس.")
            else:
                with st.spinner("دارم پاسخ را از داده‌های داشبورد می‌سازم..."):
                    try:
                        local_text = local_analyst.answer(local_question.strip(), local_symbol, horizon)
                    except Exception as error:  # noqa: BLE001 - shown to the user as text
                        st.error(f"ساخت پاسخ ناموفق بود: {error}", title="دستیار محلی")
                    else:
                        st.session_state["local_answer"] = {
                            "question": local_question.strip(),
                            "symbol": local_symbol,
                            "text": local_text,
                            "time": stamp(),
                        }
        local = st.session_state.get("local_answer")
        if local:
            with st.card(
                f"پاسخ محلی برای: {local['question']}",
                icon=":material/quiz:",
                caption=f"نماد {local['symbol']} · {local['time']}",
            ):
                st.markdown(local["text"])
                st.download_button(
                    "دانلود پاسخ",
                    local["text"],
                    file_name=f"local-{local['symbol']}.md",
                    mime="text/markdown",
                    icon=":material/download:",
                    key="download_local",
                )
        st.caption("دستیار محلی قواعد ساده دارد و از داده‌های خود داشبورد پاسخ می‌سازد؛ تحلیل بازتر با مدل، در بخش بعدی و با کلید API است.")
    else:
        st.caption("برای پرسش محلی، اول در فیلترهای بالا یک نماد بنویس.")

    st.divider()
    st.subheader("فرمان به هوش مصنوعی (عامل داشبورد)", anchor=False)
    st.caption(
        "به زبان خودت فرمان بده؛ عامل خودش در داشبورد کار می‌کند: سهام اضافه یا حذف می‌کند،"
        " کد را می‌خواند و تغییر می‌دهد، بک‌تست می‌گیرد، رابطه‌های بازار و اخبار مؤثر را می‌بیند،"
        " آزمون دائم دمو را می‌خواند و نماد را تحلیل می‌کند."
        " هر کاری که کرد در «کارهای انجام‌شده» می‌بینی و نسخه‌ی قبلی هر فایل در پوشه‌ی backups می‌ماند."
    )
    with st.container(horizontal=True, vertical_alignment="bottom"):
        command = st.text_input(
            "فرمان تو",
            key="agent_command",
            placeholder="مثلاً: بک تست ۵ ساله بگیر | سهام TSLA را اضافه کن | در کد ... تغییر بده",
            help="مثال‌ها: «بک تست از کل تاریخ بگیر»، «TSLA را اضافه کن»، «فلتری جدید بنویس که ...».",
        )
        run_clicked = st.button(
            "اجرا کن",
            icon=":material/smart_toy:",
            type="primary",
            key="agent_run",
            disabled=not bool(config["api_key"]),
        )
        if st.button("پاک کردن گفتگو", icon=":material/delete_sweep:", key="agent_clear"):
            st.session_state.pop("agent_history", None)
            st.session_state.pop("agent_chat", None)
            st.rerun(scope="fragment")
    if not config["api_key"]:
        st.info("برای فرمان دادن به عامل، اول کلید API را در بخش بالا ذخیره کن.", icon=":material/key:")
    elif run_clicked and command.strip():
        history = st.session_state.setdefault("agent_history", [])
        chat_log = st.session_state.setdefault("agent_chat", [])
        chat_log.append({"role": "user", "text": command.strip(), "time": stamp()})
        agent_result = None
        with st.spinner(f"عامل با {config['model']} دارد کار می‌کند..."):
            try:
                agent_result = run_agent(config, history, command.strip())
            except AIError as exc:
                st.error(str(exc), title="خطای هوش مصنوعی")
            else:
                chat_log.append(
                    {
                        "role": "assistant",
                        "text": agent_result["text"],
                        "actions": agent_result["actions"],
                        "changed": agent_result["changed"],
                        "model": config["model"],
                        "time": stamp(),
                    }
                )
        if agent_result is not None:
            if "watchlist" in agent_result["changed"]:
                st.session_state["pending_symbols"] = ", ".join(load_watchlist())
            if agent_result["changed"]:
                st.toast("تغییرات ذخیره شد؛ داشبورد دوباره بارگذاری شد.", icon=":material/check_circle:")
                st.rerun()
            else:
                st.rerun(scope="fragment")
    for entry in st.session_state.get("agent_chat", [])[-10:]:
        if entry["role"] == "user":
            with st.container(border=True):
                st.markdown(f"**فرمان من:** {entry['text']}")
        else:
            with st.card(
                "پاسخ عامل",
                icon=":material/smart_toy:",
                caption=f"مدل {entry.get('model', '')} · {entry.get('time', '')}",
            ):
                st.markdown(entry["text"])
                if entry.get("actions"):
                    with st.expander(f"کارهای انجام‌شده ({len(entry['actions'])})"):
                        for action in entry["actions"]:
                            st.caption(action)
                if entry.get("changed"):
                    st.caption("فایل‌ها یا فهرست تغییرکرده: " + "، ".join(entry["changed"]))
    st.divider()
    if not symbols:
        st.warning("حداقل یک نماد بنویسید تا تحلیل هوش مصنوعی ممکن شود.", title="هوش مصنوعی")
        return
    st.subheader("تحلیل نماد با هوش مصنوعی", anchor=False)
    with st.container(horizontal=True, vertical_alignment="bottom"):
        symbol = safe_choice("نماد برای تحلیل", list(symbols), "ai_symbol")
        question = st.text_input(
            "سوال اختیاری",
            key="ai_question",
            placeholder="مثلاً: کف خرید امن کجاست؟",
            help="خالی بگذاری، تحلیل کامل خواسته می‌شود.",
        )
        clicked = st.button(
            "تحلیل کن",
            icon=":material/auto_awesome:",
            type="primary",
            disabled=not bool(config["api_key"]),
        )
    if not config["api_key"]:
        st.info("برای تحلیل با هوش مصنوعی، اول کلید API را در بخش بالا ذخیره کن.", icon=":material/key:")
    if clicked:
        with st.spinner(f"در حال تحلیل {symbol} با {config['model']}..."):
            ctx = build_context(symbol, horizon)
            if ctx is None:
                st.warning(f"داده‌ی کافی برای {symbol} نیست.", title="هوش مصنوعی")
            else:
                messages = analysis_messages(context_payload(ctx), question)
                try:
                    answer = ask(config, messages)
                except AIError as exc:
                    st.error(str(exc), title="خطای هوش مصنوعی")
                else:
                    st.session_state["ai_answer"] = {
                        "symbol": symbol,
                        "text": answer,
                        "model": config["model"],
                        "time": stamp(),
                        "zone": ctx["plan"].get("zone"),
                        "label": ctx["composite"]["label"],
                    }
    answer = st.session_state.get("ai_answer")
    if answer:
        with st.card(
            f"پاسخ هوش مصنوعی برای {answer['symbol']}",
            icon=":material/auto_awesome:",
            caption=f"مدل {answer['model']} · {answer['time']}",
        ):
            st.markdown(answer["text"])
            st.download_button(
                "دانلود پاسخ",
                answer["text"],
                file_name=f"ai-{answer['symbol']}.md",
                mime="text/markdown",
                icon=":material/download:",
            )
        st.caption(
            "پاسخ هوش مصنوعی ممکن است اشتباه باشد؛ آن را با داده‌های داشبورد و ریسک خودت بسنج."
            " توصیه‌ی قطعی خرید یا فروش نیست."
        )
