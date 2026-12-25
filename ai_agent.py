"""AI agent: a chat that acts inside the dashboard.

The model reads the user's command, calls the tools below and gets each result
back before it answers. Tools cover the whole dashboard: source files (read and
write with a syntax check and a backup), the symbol list, the demo-account
backtest, symbol analysis, custom code plugins and the live market snapshot.
"""

from __future__ import annotations

import importlib
import json
import sys
from datetime import datetime
from pathlib import Path

import adaptive
import ai_advisor as advisor
import backtest_engine as engine
import deep_analysis as deep
import intelligence as intel
import market_data as md
import paper_lab
import settings_tools as store

AGENT_PROMPT = (
    "تو عامل اجرایی داشبورد «دیده‌بان بازار» هستی و برای سرمایه‌گذار شخصی کار می‌کنی. "
    "هر فرمان کاربر را با ابزارها واقعاً انجام بده؛ حدس نزن و نتیجه‌ای را از خودت نساز. "
    "ابزارها: فهرست و خواندن فایل‌های کد، نوشتن فایل کد (فایل‌های اصلی یا custom/NAME.py)، "
    "دیدن، اضافه و حذف کردن نمادها، گرفتن بک‌تست از حساب دمو، اجرای موتور تطبیقی، تحلیل یک نماد، اجرای کد شخصی، "
    "دیدن وضعیت لحظه‌ای بازار، تحلیل عمیق یک نماد با رابطه‌های دلار و طلا و نفت و بازده اوراق و نسبت P/E، "
    "دیدن اخبار مؤثر با وزن تاثیر، و خواندن آزمون دائم حساب دمو که ستاپ معاملاتی فعلی را مشخص می‌کند. "
    "قواعد: پیش از تغییر هر فایل کد، اول آن را بخوان و سپس نسخه‌ی کامل و درست فایل را بنویس. "
    "برای اضافه کردن سهام از add_symbol استفاده کن. برای «بک‌تست بگیر» از backtest استفاده کن و "
    "نتیجه‌ی واقعی ابزار را با عدد بگو. برای سوال از رابطه‌ی بازارها یا P/E از deep استفاده کن و "
    "برای «کدام ستاپ الان بهتر است» از paper_lab استفاده کن. اگر ابزار خطا داد، خطا را بگو و در صورت امکان اصلاح کن. "
    "اگر داده‌ای در دسترس نیست صریح بگو. پاسخ نهایی را فارسی، کوتاه و با ذکر کارهای انجام‌شده "
    "و اعداد کلیدی بنویس. هدف کاربر خرید در کف و فروش در سقف است."
)
MODULE_NAMES = {
    "ai_advisor.py": "ai_advisor",
    "ui_common.py": "ui_common",
    "ui_dashboard.py": "ui_dashboard",
    "ui_markets.py": "ui_markets",
    "ui_ai.py": "ui_ai",
    "ui_backtest.py": "ui_backtest",
    "ui_settings.py": "ui_settings",
    "settings_tools.py": "settings_tools",
    "market_data.py": "market_data",
    "intelligence.py": "intelligence",
    "backtest_engine.py": "backtest_engine",
    "adaptive.py": "adaptive",
    "ui_adaptive.py": "ui_adaptive",
    "deep_analysis.py": "deep_analysis",
    "paper_lab.py": "paper_lab",
    "local_analyst.py": "local_analyst",
    "ui_paper.py": "ui_paper",
    "ui_deep.py": "ui_deep",
}
TOOL_TITLES = {
    "list_files": "فهرست فایل‌ها",
    "read_file": "خواندن فایل",
    "write_file": "نوشتن فایل",
    "list_symbols": "فهرست نمادها",
    "add_symbol": "افزودن نماد",
    "remove_symbol": "حذف نماد",
    "backtest": "بک‌تست",
    "adaptive": "موتور تطبیقی",
    "analyze_symbol": "تحلیل نماد",
    "run_plugin": "اجرای کد شخصی",
    "market_now": "وضعیت بازار",
    "deep": "تحلیل عمیق و رابطه بازارها",
    "news_impact": "اخبار مؤثر",
    "paper_lab": "آزمون دائم دمو",
}
MAX_OUTPUT = 9000


def _tool(name: str, description: str, properties: dict | None = None, required: list[str] | None = None) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties or {},
                "required": required or [],
            },
        },
    }


TOOLS = [
    _tool("list_files", "فهرست فایل‌های کد داشبورد (فایل‌های اصلی و کدهای شخصی)."),
    _tool(
        "read_file",
        "خواندن متن کامل یک فایل کد. مسیر مثل app.py یا custom/my_filter.py است.",
        {"path": {"type": "string", "description": "مسیر نسبی فایل"}},
        ["path"],
    ),
    _tool(
        "write_file",
        "ذخیره‌ی فایل کد. فقط فایل‌های اصلی پایتون (app.py، ui_*.py، market_data.py، intelligence.py، "
        "backtest_engine.py، adaptive.py، ai_advisor.py، ai_agent.py، settings_tools.py) یا custom/NAME.py مجاز است. "
        "کد باید کامل و بدون خطای نحو باشد؛ نسخه‌ی قبلی در پوشه‌ی backups ذخیره می‌شود.",
        {
            "path": {"type": "string", "description": "مسیر نسبی فایل، مثلاً custom/my_filter.py"},
            "code": {"type": "string", "description": "محتوای کامل فایل پایتون"},
            "reason": {"type": "string", "description": "دلیل کوتاه تغییر"},
        },
        ["path", "code"],
    ),
    _tool("list_symbols", "دیدن فهرست نمادهای ذخیره‌شده‌ی کاربر."),
    _tool(
        "add_symbol",
        "اضافه کردن یک نماد یاهو (سهام، شاخص، صندوق، ارز دیجیتال) به فهرست کاربر. مثال: TSLA، 0700.HK، BTC-USD، ^GSPC",
        {"symbol": {"type": "string", "description": "نماد یاهو"}},
        ["symbol"],
    ),
    _tool(
        "remove_symbol",
        "حذف یک نماد از فهرست کاربر.",
        {"symbol": {"type": "string", "description": "نماد یاهو"}},
        ["symbol"],
    ),
    _tool(
        "backtest",
        "گرفتن بک‌تست از حساب دمو مجازی: هر روش تحلیل و سیستم کامل روی نمادها. "
        "خروجی: بازده کل، بازده سالانه، بیشترین افت، شارپ، تعداد معاملات و نرخ برد هر روش.",
        {
            "symbols": {"type": "string", "description": "نمادها با ویرگول؛ خالی یعنی فهرست نمادهای کاربر"},
            "years": {
                "type": "string",
                "description": "بازه: ۳، ۵، ۱۰ یا all برای کل تاریخ داده (بیش از ۲۶ سال)",
            },
            "use_fair": {"type": "boolean", "description": "ارزش‌گذاری در سیستم کامل (پیش‌فرض درست)"},
            "fee_pct": {"type": "number", "description": "کارمزد هر معامله به درصد (پیش‌فرض ۰٫۱)"},
            "methods": {"type": "string", "description": "نام روش‌ها با ویرگول؛ خالی یعنی همه"},
        },
    ),
    _tool(
        "adaptive",
        "اجرای موتور تطبیقی چنداستراتژی روی یک نماد با آزمون گام‌به‌گام: چهار استراتژی "
        "(روند، مومنتوم، بازگشت، شکست) هر چند وقت یک بار فقط با داده‌ی گذشته دوباره انتخاب می‌شوند. "
        "خروجی: مقایسه‌ی موتور تطبیقی با خرید و نگهداری در آزمون و در دو سال کنارگذاشته، "
        "انتخاب فعلی، سلامت استراتژی‌ها و تغییرات اخیر.",
        {
            "symbol": {"type": "string", "description": "نماد یاهو؛ خالی یعنی اولین نماد فهرست کاربر"},
            "max_dd": {"type": "number", "description": "سقف افت سرمایه به درصد (پیش‌فرض ۲۵)"},
        },
    ),
    _tool(
        "analyze_symbol",
        "تحلیل کامل یک نماد با داده‌های داشبورد: قیمت، تکنیکال، بنیادی، ارزش منصفانه، "
        "نقشه‌ی خرید و فروش، پیش‌بینی آنالوگ، اخبار و ریسک رکود.",
        {"symbol": {"type": "string", "description": "نماد یاهو"}},
        ["symbol"],
    ),
    _tool(
        "market_now",
        "وضعیت لحظه‌ای بازار: اسپرد ۱۰ منهای ۲ ساله از ۱۹۷۶ تا امروز، ریسک رکود، روند S&P 500 و "
        "قیمت‌های زنده‌ی نمادهای کاربر.",
    ),
    _tool(
        "run_plugin",
        "اجرای تابع analyze یک کد شخصی در پوشه‌ی custom روی یک نماد.",
        {
            "name": {"type": "string", "description": "نام فایل کد شخصی مثل my_filter.py"},
            "symbol": {"type": "string", "description": "نماد یاهو"},
        },
        ["name", "symbol"],
    ),
    _tool(
        "deep",
        "تحلیل عمیق: وضعیت دلار، بازده ۱۰ ساله، نفت، طلا، VIX و ین؛ رژیم فعلی بازار؛ همبستگی و بتای "
        "یک نماد با هر محرک و اثر تخمینی ۲۰ روزه؛ نسبت‌های P/E، PEG، EV/EBITDA و بازده سود در کنار "
        "بازده اوراق ۱۰ ساله؛ و اثر تاریخی رخدادها (مثل جهش نفت یا ترس بازار) روی هر بازار.",
        {"symbol": {"type": "string", "description": "نماد یاهو برای بخش رابطه‌ها و ارزش‌گذاری؛ خالی یعنی فقط بازار"}},
    ),
    _tool(
        "news_impact",
        "اخبار مؤثر از فدرال رزرو، بانک مرکزی اروپا، CNBC، MarketWatch و یاهو با لحن، دسته، وزن تاثیر "
        "از ۱۰۰ و افق اثر هر خبر؛ به‌علاوه اخبار یک نماد اگر داده شود.",
        {"symbol": {"type": "string", "description": "نماد یاهو؛ اختیاری"}},
    ),
    _tool(
        "paper_lab",
        "آزمون دائم حساب دمو: از تاریخ شروع ذخیره‌شده هر روش و هر نماد را رو به جلو معامله می‌کند و "
        "رتبه‌بندی، بهترین ستاپ‌های روش و نماد، وضعیت فعلی (در بازار یا نقد) و پیشنهاد ستاپ را می‌دهد.",
        {
            "action": {
                "type": "string",
                "description": "status برای دیدن نتیجه (پیش‌فرض) یا reset برای شروع دوباره از امروز",
            }
        },
    ),
]


def _compact(payload, limit: int = MAX_OUTPUT) -> str:
    text = json.dumps(payload, ensure_ascii=False, default=str)
    if len(text) <= limit:
        return text
    return text[:limit] + " … (خروجی بریده شد)"


def _resolve(relative: str) -> Path | None:
    relative = (relative or "").strip().replace("\\", "/")
    path = (store.APP_DIR / relative).resolve()
    if store.APP_DIR not in path.parents:
        return None
    return path


def _read_file(args: dict) -> str:
    relative = str(args.get("path") or "").strip().replace("\\", "/")
    path = _resolve(relative)
    if path is None or not path.is_file() or path.name == "ai_config.json":
        return f"فایل پیدا نشد: {relative}"
    if path.suffix not in {".py", ".txt", ".toml", ".md", ".sh", ".bat"}:
        return "فقط فایل‌های متنی خوانده می‌شوند."
    text = store.read_source(str(path.relative_to(store.APP_DIR)))
    if len(text) > 16000:
        return text[:16000] + "\n… (ادامه بریده شد)"
    return text


def _write_file(args: dict, changed: list[str]) -> str:
    relative = str(args.get("path") or "").strip().replace("\\", "/")
    code = args.get("code")
    if not isinstance(code, str) or not code.strip():
        return "کد خالی است؛ چیزی ذخیره نشد."
    if relative.startswith("custom/"):
        name = store.clean_name(relative.split("/", 1)[1])
        if not name:
            return "نام فایل نامعتبر است. فقط حرف انگلیسی، عدد و زیرخط."
        relative = f"custom/{name}"
        target = store.APP_DIR / "custom" / name
    else:
        allowed = {item[0] for item in store.CORE_FILES if item[0].endswith(".py")}
        if relative not in allowed:
            return (
                "نوشتن فقط برای فایل‌های اصلی پایتون یا custom/NAME.py مجاز است. "
                f"مسیرهای مجاز: {', '.join(sorted(allowed))} یا custom/NAME.py"
            )
        target = store.APP_DIR / relative
    try:
        compile(code, str(target), "exec")
    except SyntaxError as exc:
        return f"خطای نحو در کد؛ ذخیره نشد: {exc.msg} (خط {exc.lineno})"
    try:
        if target.exists():
            backup_dir = store.APP_DIR / "backups"
            backup_dir.mkdir(exist_ok=True)
            stamp_text = datetime.now().strftime("%Y%m%d-%H%M%S")
            backup_name = f"{stamp_text}-{relative.replace('/', '_')}.bak"
            (backup_dir / backup_name).write_text(target.read_text(encoding="utf-8"), encoding="utf-8")
        target.parent.mkdir(exist_ok=True)
        target.write_text(code, encoding="utf-8")
    except OSError as exc:
        return f"ذخیره نشد: {exc}"
    changed.append(relative)
    module_name = MODULE_NAMES.get(relative)
    if module_name and module_name in sys.modules:
        try:
            importlib.invalidate_caches()
            importlib.reload(sys.modules[module_name])
        except Exception as exc:  # noqa: BLE001 - keep the saved file, report the reload error
            return f"فایل {relative} ذخیره شد ولی بارگذاری دوباره خطا داد: {type(exc).__name__}: {exc}"
    if relative == "ai_agent.py":
        return f"فایل {relative} ذخیره شد. برای اعمال تغییر این فایل، برنامه را یک بار از نو اجرا کن."
    return f"فایل {relative} ذخیره شد ({len(code.splitlines())} خط)."


def _symbol_context(symbol: str, horizon: int = 60) -> dict | None:
    """Same data bundle the dashboard builds for one symbol."""
    symbol = (symbol or "").strip().upper()
    close = md.load_close(symbol, "10y")
    if close is None or len(close) < 260:
        return None
    bars = md.load_bars(symbol, "10y")
    frame = md.indicators(close, bars)
    info = md.load_info(symbol)
    fund = intel.fundamental_view(info)
    news = intel.analyze_news(md.load_news(symbol))
    macro = md.load_macro()
    series = macro["series"]
    model = intel.recession_model(
        series.get("T10Y2Y"),
        series.get("T10Y3M"),
        series.get("UNRATE"),
        series.get("ICSA"),
        series.get("BAMLH0A0HYM2"),
    )
    risk = float(model["total"]) if model is not None else None
    signals = md.signal_rows(frame)
    tech_label, tech_score = md.verdict_label([ok for _, ok in signals])
    deep_info = deep.symbol_deep(symbol, close, info)
    comp = intel.composite_score(
        tech_score / 4 * 100,
        fund["score_pct"],
        news["score"] if news["count"] else None,
        risk,
        deep_info["score"],
    )
    forecast = intel.analog_forecast(close, horizon)
    plan = intel.trade_plan(frame, fund, risk, comp["label"])
    return {
        "symbol": symbol,
        "horizon": horizon,
        "close": close,
        "bars": bars,
        "frame": frame,
        "info": info,
        "fund": fund,
        "news": news,
        "macro": model,
        "signals": signals,
        "tech_label": tech_label,
        "tech_score": tech_score,
        "composite": comp,
        "forecast": forecast,
        "plan": plan,
        "risk": risk,
        "deep": deep_info,
    }


def _tool_backtest(args: dict) -> str:
    raw_symbols = str(args.get("symbols") or "").replace("،", ",")
    symbols = [part.strip().upper() for part in raw_symbols.split(",") if part.strip()]
    if not symbols:
        symbols = store.load_watchlist()
    raw_years = str(args.get("years") if args.get("years") is not None else "5").strip().lower()
    if raw_years in {"all", "max", "کل", "همه", "کل تاریخ"}:
        years = None
    else:
        try:
            years = max(1, min(30, int(float(raw_years))))
        except ValueError:
            years = 5
    try:
        fee_pct = max(0.0, min(5.0, float(args.get("fee_pct") if args.get("fee_pct") is not None else 0.1))) / 100
    except (TypeError, ValueError):
        fee_pct = 0.001
    use_fair = bool(args.get("use_fair", True))
    raw_methods = str(args.get("methods") or "").replace("،", ",")
    methods = [part.strip() for part in raw_methods.split(",") if part.strip()] or None
    data = engine.backtest_methods(
        symbols, years=years, fee_pct=fee_pct, use_fair=use_fair, methods=methods, initial=100_000.0
    )
    rows = []
    for method in data["methods"]:
        stats = data["results"].get(method, {}).get("stats", {})
        if stats:
            rows.append({"روش": data["labels"].get(method, method), **stats})
    return _compact(
        {
            "بازه": "کل تاریخ داده" if years is None else f"{years} سال",
            "سرمایه اولیه": 100_000,
            "کارمزد هر معامله ٪": round(fee_pct * 100, 3),
            "نتیجه": rows,
            "مشکلات": data["problems"],
        }
    )


def _tool_adaptive(args: dict) -> str:
    symbol = str(args.get("symbol") or "").strip().upper()
    if not symbol:
        watch = store.load_watchlist()
        symbol = watch[0] if watch else "SPY"
    if not store.valid_symbol(symbol):
        return "نماد معتبر نیست."
    close = md.load_close(symbol, "max").dropna()
    if len(close) < adaptive.MIN_ROWS:
        return f"داده‌ی کافی برای {symbol} نیست (حدود ۷ سال لازم است)."
    try:
        max_dd = float(args.get("max_dd") if args.get("max_dd") is not None else 25)
    except (TypeError, ValueError):
        max_dd = 25.0
    max_dd = max(5.0, min(80.0, max_dd)) / 100
    result = adaptive.run(close, max_dd=max_dd)
    table, _ = adaptive.report(result, end=-adaptive.HOLDOUT)
    holdout, _ = adaptive.report(result, begin=-adaptive.HOLDOUT)
    return _compact(
        {
            "نماد": symbol,
            "بازه": f"{close.index[0]:%Y-%m-%d} تا {close.index[-1]:%Y-%m-%d}",
            "سقف افت ٪": round(max_dd * 100, 1),
            "آزمون بدون دو سال آخر": table.round(2).to_dict(),
            "دو سال کنارگذاشته": holdout.round(2).to_dict(),
            "انتخاب فعلی": result["chosen"],
            "سلامت استراتژی‌ها": result["health"].to_dict("records"),
            "تغییرات اخیر": result["events"].tail(8).to_dict("records"),
        }
    )


def _tool_deep(args: dict) -> str:
    ctx = deep.market_context()
    stats = deep.driver_stats(ctx)
    regime = deep.regime_now(stats)
    payload: dict = {
        "تاریخ_داده": None if ctx["as_of"] is None else ctx["as_of"].strftime("%Y-%m-%d"),
        "رژیم_بازار": {"عنوان": regime["label"], "خوانش": regime["lines"]},
        "محرک‌ها": {
            item["label"]: {
                "مقدار": round(item["last"], 2),
                "تغییر_۲۰روزه": round(item["change_20d"], 3),
                "واحد": item["unit"],
            }
            for item in stats.values()
        },
        "اثر_تاریخی_رخدادها_روز_بعد": deep.event_effects(ctx).round(2).to_dict("records"),
        "ارتباط_جلوتر_بودن_محرک‌ها": deep.lead_lag(ctx),
    }
    missing = ctx.get("missing") or []
    if missing:
        payload["داده‌های_ناموجود"] = [deep.UNIVERSE.get(symbol, symbol) for symbol in missing]
    symbol = str(args.get("symbol") or "").strip().upper()
    if symbol:
        if not store.valid_symbol(symbol):
            return "نماد معتبر نیست."
        close = md.load_close(symbol, "10y")
        if close is None or len(close.dropna()) < 60:
            return f"داده‌ی کافی برای {symbol} پیدا نشد."
        info = md.load_info(symbol)
        item = deep.symbol_deep(symbol, close, info, ctx)
        payload["نماد"] = symbol
        payload["امتیاز_رابطه_۰_۱۰۰"] = item["score"]
        payload["اثر_تخمینی_۲۰روزه_٪"] = None if item["expected_20d"] is None else round(item["expected_20d"] * 100, 2)
        payload["رابطه_با_محرک‌ها"] = item["betas"]
        payload["خوانش_رابطه"] = item["lines"]
        payload["خوانش_ارزش‌گذاری"] = item["valuation"]["lines"]
        payload["نسبت‌ها"] = {
            key: None if item["valuation"][key] is None else round(item["valuation"][key], 2)
            for key in (
                "pe",
                "forward_pe",
                "peg",
                "ps",
                "ev_ebitda",
                "pb",
                "roa",
                "fcf_yield",
                "earnings_yield",
                "premium_vs_10y",
                "fair",
                "margin",
            )
        }
    return _compact(payload, 12000)


def _tool_news(args: dict) -> str:
    macro = intel.analyze_news(md.load_macro_news())
    top = intel.top_news(macro, limit=12, per_source=3)
    payload: dict = {
        "شاخص_تاثیر_اخبار_۰_۱۰۰": macro["impact_index"],
        "لحن_وزندار": round(macro["score"], 2),
        "خلاصه_لحن": macro["label"],
        "تعداد_خبر": macro["count"],
        "مهم‌ترین_اخبار": [
            {
                "عنوان": item["title"],
                "منبع": item.get("publisher", ""),
                "دسته": item.get("category"),
                "لحن": item.get("label"),
                "اثر_۰_۱۰۰": item.get("impact"),
                "افق_اثر": item.get("horizon"),
                "زمان": item.get("published", ""),
            }
            for item in top
        ],
    }
    symbol = str(args.get("symbol") or "").strip().upper()
    if symbol and store.valid_symbol(symbol):
        own = intel.analyze_news(md.load_news(symbol))
        payload["نماد"] = symbol
        payload["لحن_نماد"] = own["label"] if own["count"] else "خبری پیدا نشد"
        payload["اخبار_نماد"] = [
            {
                "عنوان": item["title"],
                "لحن": item.get("label"),
                "اثر_۰_۱۰۰": item.get("impact"),
                "افق_اثر": item.get("horizon"),
            }
            for item in sorted(own["items"], key=lambda row: -row.get("impact", 0))[:8]
        ]
    return _compact(payload, 12000)


def _tool_paper(args: dict) -> str:
    action = str(args.get("action") or "status").strip().lower()
    if action in {"reset", "restart", "شروع دوباره"}:
        state = paper_lab.reset()
        return _compact({"نتیجه": "آزمون دائم حساب دمو از امروز دوباره شروع شد.", "تاریخ_شروع": state["start"]})
    return _compact(paper_lab.summary(), 12000)


def _tool_analyze(args: dict) -> str:
    symbol = str(args.get("symbol") or "").strip().upper()
    if not store.valid_symbol(symbol):
        return "نماد معتبر نیست."
    ctx = _symbol_context(symbol, 60)
    if ctx is None:
        return f"داده‌ی کافی برای {symbol} پیدا نشد."
    return _compact(advisor.context_payload(ctx), 12000)


def _tool_plugin(args: dict) -> str:
    name = store.clean_name(str(args.get("name") or ""))
    symbol = str(args.get("symbol") or "").strip().upper()
    if not name:
        return "نام فایل کد شخصی معتبر نیست."
    plugin = next((item for item in store.load_plugins() if item["name"] == name), None)
    if plugin is None:
        return f"کد شخصی {name} پیدا نشد. اول با list_files فهرست را ببین."
    if plugin["analyze"] is None:
        return f"کد {name} تابع analyze ندارد. {plugin.get('error') or ''}".strip()
    ctx = _symbol_context(symbol, 60)
    if ctx is None:
        return f"داده‌ی کافی برای {symbol} پیدا نشد."
    return str(store.run_analyze(plugin["analyze"], ctx))[:MAX_OUTPUT]


def _tool_market() -> str:
    macro = md.load_macro()
    series = macro["series"]
    model = intel.recession_model(
        series.get("T10Y2Y"),
        series.get("T10Y3M"),
        series.get("UNRATE"),
        series.get("ICSA"),
        series.get("BAMLH0A0HYM2"),
    )
    payload: dict = {}
    spread = series.get("T10Y2Y")
    if spread is not None and len(spread):
        payload["اسپرد_۱۰_منهای_۲"] = {
            "آخرین": round(float(spread.iloc[-1]), 2),
            "تاریخ_آخرین": spread.index[-1].strftime("%Y-%m-%d"),
            "شروع_داده": spread.index[0].strftime("%Y-%m-%d"),
            "تعداد_روز": int(len(spread)),
        }
    if model is not None:
        payload["ریسک_رکود"] = {
            "عدد": round(float(model["total"]), 1),
            "سطح": model["label"],
            "تاریخ": model["as_of"].strftime("%Y-%m-%d"),
        }
    try:
        spy = md.load_close("SPY", "10y")
        if spy is not None and len(spy) >= 260:
            frame = md.indicators(spy)
            label, score = md.verdict_label([ok for _, ok in md.signal_rows(frame)])
            payload["روند_SPY"] = {
                "نظر": label,
                "امتیاز_از_۴": score,
                "قیمت": round(float(spy.iloc[-1]), 2),
                "تاریخ": spy.index[-1].strftime("%Y-%m-%d"),
            }
    except Exception:  # noqa: BLE001 - the trend line is optional
        pass
    watch = store.load_watchlist()
    try:
        quotes = md.load_quote_many(tuple(watch))
    except Exception:  # noqa: BLE001 - live prices are optional
        quotes = {}
    live = {}
    for symbol, quote in quotes.items():
        price = quote.get("price")
        if not price:
            continue
        previous = quote.get("previous") or price
        live[symbol] = {
            "قیمت": round(price, 2),
            "تغییر_روز_٪": round((price / previous - 1) * 100, 2),
            "ساعت_دریافت": quote.get("fetched"),
        }
    if live:
        payload["قیمت‌های_زنده"] = live
    if macro["problems"]:
        payload["مشکلات_داده"] = macro["problems"]
    return _compact(payload)


def execute_tool(name: str, args: dict, changed: list[str]) -> str:
    """Run one tool call and return its result as text for the model."""
    try:
        if name == "list_files":
            return _compact({"فایل‌ها": [path for path, _ in store.source_options()]})
        if name == "read_file":
            return _read_file(args)
        if name == "write_file":
            return _write_file(args, changed)
        if name == "list_symbols":
            return _compact({"نمادهای_فهرست": store.load_watchlist()})
        if name == "add_symbol":
            before = store.load_watchlist()
            ok, message, items = store.add_symbol(str(args.get("symbol") or ""))
            if ok and items != before:
                changed.append("watchlist")
            return _compact({"نتیجه": message, "نمادها": items})
        if name == "remove_symbol":
            before = store.load_watchlist()
            items = store.remove_symbol(str(args.get("symbol") or ""))
            if items != before:
                changed.append("watchlist")
            return _compact({"نتیجه": "فهرست نمادها به‌روز شد.", "نمادها": items})
        if name == "backtest":
            return _tool_backtest(args)
        if name == "adaptive":
            return _tool_adaptive(args)
        if name == "analyze_symbol":
            return _tool_analyze(args)
        if name == "market_now":
            return _tool_market()
        if name == "run_plugin":
            return _tool_plugin(args)
        if name == "deep":
            return _tool_deep(args)
        if name == "news_impact":
            return _tool_news(args)
        if name == "paper_lab":
            return _tool_paper(args)
    except Exception as exc:  # noqa: BLE001 - the model sees the error and can react
        return f"خطای ابزار {name}: {type(exc).__name__}: {exc}"
    return f"ابزار ناشناخته: {name}"


def _short(args: dict) -> str:
    shown = {key: value for key, value in (args or {}).items() if key != "code"}
    text = json.dumps(shown, ensure_ascii=False, default=str)
    return text if len(text) <= 160 else text[:160] + "…"


def _trim(history: list[dict], limit: int = 36) -> None:
    while len(history) > limit:
        cut = next((index for index, item in enumerate(history) if index > 0 and item.get("role") == "user"), None)
        if cut is None:
            break
        del history[:cut]


def run_agent(config: dict, history: list[dict], command: str, *, max_steps: int = 8) -> dict:
    """Run one user command with tool calls. `history` is updated in place."""
    history.append({"role": "user", "content": command})
    actions: list[str] = []
    changed: list[str] = []
    for _ in range(max_steps):
        messages = [{"role": "system", "content": AGENT_PROMPT}, *history]
        message = advisor.chat(config, messages, tools=TOOLS, timeout=180)
        calls = message.get("tool_calls") or []
        if not calls:
            text = message.get("content") or ""
            history.append({"role": "assistant", "content": text})
            _trim(history)
            return {"text": text or "پاسخ خالی بود.", "actions": actions, "changed": list(dict.fromkeys(changed))}
        history.append({"role": "assistant", "content": message.get("content") or "", "tool_calls": calls})
        for call in calls:
            function = call.get("function") or {}
            name = str(function.get("name") or "")
            raw = function.get("arguments") or "{}"
            try:
                args = json.loads(raw) if isinstance(raw, str) else dict(raw)
            except ValueError:
                args = {}
            if not isinstance(args, dict):
                args = {}
            result = execute_tool(name, args, changed)
            history.append(
                {
                    "role": "tool",
                    "tool_call_id": str(call.get("id") or ""),
                    "content": result,
                }
            )
            actions.append(f"{TOOL_TITLES.get(name, name)}: {_short(args)}")
    _trim(history)
    return {
        "text": "عامل در تعداد مرحله‌ی مجاز به پاسخ نهایی نرسید. فرمان را ساده‌تر بده یا دوباره امتحان کن.",
        "actions": actions,
        "changed": list(dict.fromkeys(changed)),
    }
