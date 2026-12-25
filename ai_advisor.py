"""Optional AI analysis through any OpenAI-compatible chat API.

The user connects their own API key in the app. The key and address are kept
in `ai_config.json` next to the app (never in the source, never in the ZIP
download). Data sent to the AI comes from the same numbers the dashboard shows.
"""

from __future__ import annotations

import json
import math
import os
import stat
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
CONFIG_PATH = APP_DIR / "ai_config.json"

PRESETS = {
    "OpenAI": {"base": "https://api.openai.com/v1", "model": "gpt-4o-mini"},
    "OpenRouter": {"base": "https://openrouter.ai/api/v1", "model": "openai/gpt-4o-mini"},
    "Groq": {"base": "https://api.groq.com/openai/v1", "model": "llama-3.3-70b-versatile"},
    "DeepSeek": {"base": "https://api.deepseek.com/v1", "model": "deepseek-chat"},
    "Google Gemini": {
        "base": "https://generativelanguage.googleapis.com/v1beta/openai",
        "model": "gemini-2.0-flash",
    },
    "سرویس دیگر (سازگار با OpenAI)": {"base": "", "model": ""},
}

SYSTEM_PROMPT = (
    "تو یک تحلیلگر مالی مستقل و محتاط هستی که برای یک سرمایه‌گذار شخصی کار می‌کند. "
    "هدف او خرید در کف قیمت و فروش در سقف قیمت است. فقط بر پایه‌ی داده‌های زیر و "
    "محاسبه‌ی خودت تصمیم بگیر و به توصیه‌ی کارگزاری‌ها، تحلیلگران یا قیمت هدف آن‌ها "
    "تکیه نکن. اگر داده‌ای نیست، صریح بگو. پاسخ را فارسی، کوتاه و با سرفصل‌های زیر بنویس "
    "و در هر بخش عدد مشخص بده:\n"
    "۱. تصمیم: یکی از «خرید»، «فروش»، «نگهداری» یا «صبر» با یک دلیل اصلی.\n"
    "۲. تحلیل بنیادی مستقل: کیفیت کسب‌وکار، بدهی، رشد و ارزش‌گذاری. ارزش منصفانه‌ای که "
    "سیستم با عدد گراهام، P/E منطقی و DCF برآورد کرده را نقد کن و اگر لازم است عدد خودت را "
    "با روشی که می‌نویسی بده. نسبت‌هایی مثل P/E، PEG، EV/EBITDA و بازده سود را با بازده اوراق "
    "۱۰ ساله مقایسه کن.\n"
    "۳. تحلیل تکنیکال: روند، آر‌اس‌آی، مکدی، حمایت و مقاومت.\n"
    "۴. اخبار و رابطه‌های بازار: مهم‌ترین خبرهای مؤثر با وزن تاثیر و افق اثرشان را بگو و "
    "حساسیت نماد به دلار، بازده اوراق، نفت، طلا و نوسان (بتا و اثر تخمینی) را توضیح بده.\n"
    "۵. نقشه‌ی خرید و فروش: کف خرید (پله‌ای)، حد ضرر و هدف‌های فروش با عدد.\n"
    "۶. ریسک‌ها و سناریوی بدبینانه.\n"
    "۷. جمع‌بندی در دو خط.\n"
    "در پایان بنویس که این تحلیل توصیه‌ی قطعی خرید یا فروش نیست."
)


class AIError(Exception):
    """Raised when the AI service cannot be reached or returns an error."""


def _clean(value) -> str:
    return str(value or "").strip()


def load_config() -> dict:
    """Saved settings, with environment variables as a fallback."""
    config = {"provider": "OpenAI", "base_url": "", "model": "", "api_key": ""}
    try:
        saved = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        if isinstance(saved, dict):
            for key in config:
                if saved.get(key):
                    config[key] = str(saved[key])
    except (OSError, ValueError):
        pass
    if not config["api_key"]:
        config["api_key"] = _clean(os.environ.get("AI_API_KEY") or os.environ.get("OPENAI_API_KEY"))
    if not config["base_url"]:
        config["base_url"] = _clean(os.environ.get("AI_BASE_URL"))
    if not config["model"]:
        config["model"] = _clean(os.environ.get("AI_MODEL"))
    if config["provider"] not in PRESETS:
        config["provider"] = "OpenAI"
    preset = PRESETS[config["provider"]]
    if not config["base_url"]:
        config["base_url"] = preset["base"]
    if not config["model"]:
        config["model"] = preset["model"]
    return config


def save_config(config: dict) -> None:
    """Write the settings to a private file next to the app."""
    data = {key: _clean(config.get(key)) for key in ("provider", "base_url", "model", "api_key")}
    CONFIG_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    try:
        CONFIG_PATH.chmod(stat.S_IRUSR | stat.S_IWUSR)
    except OSError:
        pass


def clear_config() -> None:
    """Remove the saved key and address."""
    try:
        CONFIG_PATH.unlink()
    except FileNotFoundError:
        pass


def masked_key(key: str) -> str:
    key = _clean(key)
    if not key:
        return ""
    if len(key) <= 8:
        return "••••"
    return f"••••{key[-4:]}"


def chat(
    config: dict,
    messages: list[dict],
    *,
    temperature: float = 0.3,
    tools: list[dict] | None = None,
    timeout: int = 180,
) -> dict:
    """Send a chat request and return the assistant message (text and tool calls)."""
    base = _clean(config.get("base_url"))
    model = _clean(config.get("model"))
    key = _clean(config.get("api_key"))
    if not key:
        raise AIError("کلید API وارد نشده است.")
    if not model:
        raise AIError("نام مدل وارد نشده است.")
    if not base.startswith(("https://", "http://")):
        raise AIError("نشانی API باید با https:// شروع شود.")
    url = base.rstrip("/") + "/chat/completions"
    payload: dict = {"model": model, "messages": messages, "temperature": temperature}
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"
    request = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {key}",
            "Accept": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = json.loads(response.read().decode("utf-8", errors="replace"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:300].replace("\n", " ")
        raise AIError(f"سرویس خطا داد (کد {exc.code}): {detail}") from exc
    except urllib.error.URLError as exc:
        raise AIError(f"ارتباط با سرویس برقرار نشد: {exc.reason}") from exc
    except (TimeoutError, ValueError, OSError) as exc:
        raise AIError(f"پاسخ سرویس خوانده نشد: {exc}") from exc
    try:
        message = body["choices"][0]["message"]
    except (KeyError, IndexError, TypeError) as exc:
        raise AIError("ساختار پاسخ سرویس شناسایی نشد.") from exc
    if not isinstance(message, dict):
        raise AIError("ساختار پاسخ سرویس شناسایی نشد.")
    content = message.get("content")
    if isinstance(content, list):
        content = "".join(str(part.get("text", "")) for part in content if isinstance(part, dict))
    calls = message.get("tool_calls") or []
    if not isinstance(calls, list):
        calls = []
    return {"role": "assistant", "content": str(content or "").strip(), "tool_calls": calls}


def ask(config: dict, messages: list[dict], *, temperature: float = 0.3, timeout: int = 120) -> str:
    """Send a chat request and return the answer text."""
    message = chat(config, messages, temperature=temperature, timeout=timeout)
    answer = message["content"]
    if not answer:
        raise AIError("سرویس پاسخ خالی برگرداند.")
    return answer


def _round(value, digits: int = 2):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return round(number, digits)


def _pct(value, digits: int = 1):
    number = _round(value, digits + 2)
    return None if number is None else round(number * 100, digits)


def context_payload(ctx: dict) -> dict:
    """JSON-safe snapshot of one symbol for the AI prompt."""
    symbol = ctx["symbol"]
    close = ctx["close"]
    frame = ctx["frame"]
    fund = ctx["fund"]
    plan = ctx["plan"]
    forecast = ctx.get("forecast")
    composite = ctx["composite"]
    macro = ctx.get("macro")
    news = ctx["news"]
    last = frame.iloc[-1]
    price = float(last["close"])
    year = close.tail(252)
    payload = {
        "نماد": symbol,
        "تاریخ_آخرین_داده": close.index[-1].strftime("%Y-%m-%d"),
        "قیمت_فعلی": _round(price),
        "تغییر_یک_روز_٪": _pct(price / float(close.iloc[-2]) - 1) if len(close) > 1 else None,
        "سقف_۵۲هفته": _round(year.max()),
        "کف_۵۲هفته": _round(year.min()),
        "افت_از_سقف_۵۲هفته_٪": _pct(price / float(year.max()) - 1),
        "تکنیکال": {
            "شرط‌ها": {name: bool(ok) for name, ok in ctx["signals"]},
            "امتیاز": f"{ctx['tech_score']} از ۴ ({ctx['tech_label']})",
            "RSI": _round(last.get("rsi"), 1),
            "هیستوگرام_مکدی": _round(last.get("macd_hist"), 3),
            "میانگین_۵۰روزه": _round(last.get("sma50")),
            "میانگین_۲۰۰روزه": _round(last.get("sma200")),
            "ATR_۱۴روزه": _round(last.get("atr")),
            "فاصله_از_میانگین_۲۰۰روزه_٪": _pct(price / float(last["sma200"]) - 1)
            if _round(last.get("sma200"))
            else None,
        },
        "بنیادی": {
            "امتیاز": f"{fund['passed']} از {fund['available']} شرط",
            "شرط‌ها": {name: bool(ok) for name, ok in fund["conditions"]},
            "شاخص‌ها": {name: value for name, value in fund["metrics"]},
            "ارزش_منصفانه_برآوردی_سیستم": _round(fund.get("fair")),
            "حاشیه_امنیت_٪": _pct(fund.get("margin")),
            "روش‌های_ارزش‌گذاری": [
                {
                    "روش": item["روش"],
                    "ارزش_هر_سهم": _round(item["ارزش هر سهم"]),
                    "توضیح": item["توضیح"],
                }
                for item in fund.get("methods", [])
            ],
        },
        "نقشه_خرید_فروش_سیستم": {
            "ناحیه_فعلی": plan.get("zone"),
            "سطوح": [
                {"عنوان": row["عنوان"], "قیمت": row["قیمت"], "فاصله_٪": row["فاصله از قیمت فعلی ٪"]}
                for row in plan.get("levels", [])
            ],
            "توضیح": plan.get("summary"),
            "هشدارها": plan.get("cautions", []),
        },
        "پیش‌بینی_آنالوگ": None
        if forecast is None
        else {
            "افق_روز": ctx.get("horizon"),
            "احتمال_رشد_٪": _pct(forecast["prob_up"], 0),
            "میانه_بازده_٪": _pct(forecast["median_return"]),
            "بازه_۱۰٪": _pct(forecast["p10_return"]),
            "بازه_۹۰٪": _pct(forecast["p90_return"]),
            "تعداد_روزهای_مشابه": forecast["neighbors"],
        },
        "اخبار": {
            "لحن": news["label"] if news["count"] else "خبری پیدا نشد",
            "عنوان‌ها": [item.get("title", "") for item in (news.get("items") or [])[:6]],
        },
        "محیط_کلان": None
        if macro is None
        else {
            "ریسک_رکود_۰_۱۰۰": _round(macro["total"], 0),
            "سطح": macro["label"],
            "اسپرد_۱۰_منهای_۲_سال": _round(macro["spread_2y"]),
            "قاعده_سهم": _round(macro.get("sahm")),
            "اسپرد_اوراق_پرمخاطره": _round(macro.get("credit")),
        },
        "امتیاز_کل": {
            "عدد": None if composite["score"] is None else _round(composite["score"], 0),
            "نظر": composite["label"],
            "اجزا": composite["parts"],
        },
    }
    deep = ctx.get("deep") or {}
    if deep:
        valuation = deep.get("valuation") or {}
        payload["تحلیل_عمیق"] = {
            "امتیاز_رابطه_بازار_۰_۱۰۰": deep.get("score"),
            "اثر_تخمینی_۲۰روزه_٪": _pct(deep.get("expected_20d")),
            "رابطه_با_محرک‌ها": deep.get("betas") or [],
            "خوانش_رابطه": deep.get("lines") or [],
            "نسبت‌های_ارزش‌گذاری": {
                "P/E": _round(valuation.get("pe")),
                "P/E_آینده": _round(valuation.get("forward_pe")),
                "PEG": _round(valuation.get("peg")),
                "P/S": _round(valuation.get("ps")),
                "EV/EBITDA": _round(valuation.get("ev_ebitda")),
                "P/B": _round(valuation.get("pb")),
                "بازده_سود_٪": _round(valuation.get("earnings_yield")),
                "بازده_FCF_٪": _round(valuation.get("fcf_yield")),
                "بازده_سود_منهای_اوراق_۱۰ساله": _round(valuation.get("premium_vs_10y")),
                "نسبت_جاری": _round(valuation.get("current_ratio")),
                "ROA_٪": _round(valuation.get("roa")),
            },
            "خوانش_ارزش‌گذاری": valuation.get("lines") or [],
        }
    return payload


def analysis_messages(payload: dict, question: str = "") -> list[dict]:
    """Chat messages: system role plus the data snapshot and the user question."""
    lines = [
        "داده‌های این نماد از داشبورد (قیمت، تکنیکال، بنیادی، ارزش‌گذاری، نقشه‌ی خرید و فروش،",
        "پیش‌بینی تاریخی، اخبار و محیط کلان) در ادامه آمده است:",
        "```json",
        json.dumps(payload, ensure_ascii=False, indent=1),
        "```",
    ]
    if _clean(question):
        lines.append("")
        lines.append("سوال مشخص کاربر: " + _clean(question))
    else:
        lines.append("")
        lines.append("تحلیل کامل و تصمیم خودت را بر پایه‌ی همین داده‌ها بده.")
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "\n".join(lines)},
    ]


def stamp() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M")
