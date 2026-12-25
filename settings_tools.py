"""Settings helpers: list and show source files, download a ZIP of the system,
and store/run user-written code files in the `custom` folder.

A custom file may define:
  analyze(context: dict) -> str | dict | list   shown in the settings panel
  signal(frame, info) -> Series of 0/1 per day  added as a method in the backtest
"""

from __future__ import annotations

import importlib.util
import io
import json
import re
import sys
import zipfile
from pathlib import Path

import pandas as pd

APP_DIR = Path(__file__).resolve().parent
CUSTOM_DIR = APP_DIR / "custom"
SKIP_DIRS = {"__pycache__", ".venv", ".git", ".pytest_cache", ".mypy_cache", "backups"}
SKIP_FILES = {"ai_config.json"}
CORE_FILES = (
    ("app.py", "رابط کاربری داشبورد"),
    ("market_data.py", "دریافت داده و شاخص‌های تکنیکال"),
    ("intelligence.py", "مدل‌های تحلیل، ارزش‌گذاری و نقشه‌ی خرید و فروش"),
    ("backtest_engine.py", "موتور بک‌تست و حساب دمو"),
    ("adaptive.py", "موتور تطبیقی چنداستراتژی"),
    ("deep_analysis.py", "تحلیل عمیق: رابطه‌ی بازارها، اخبار وزندار و ارزش‌گذاری"),
    ("paper_lab.py", "آزمون دائم حساب دمو"),
    ("local_analyst.py", "دستیار محلی بدون کلید API"),
    ("ai_advisor.py", "اتصال به هوش مصنوعی"),
    ("ai_agent.py", "عامل هوش مصنوعی (چت فرمان و ابزارها)"),
    ("ui_common.py", "ابزارهای مشترک رابط کاربری"),
    ("ui_dashboard.py", "پنل‌های داشبورد و فیلتر رکود"),
    ("ui_markets.py", "فهرست سهام و جزئیات نماد"),
    ("ui_ai.py", "بخش هوش مصنوعی و عامل"),
    ("ui_backtest.py", "آزمایشگاه بک‌تست"),
    ("ui_adaptive.py", "بخش موتور تطبیقی"),
    ("ui_deep.py", "بخش تحلیل عمیق"),
    ("ui_paper.py", "بخش آزمون دائم دمو"),
    ("ui_settings.py", "بخش تنظیمات"),
    ("settings_tools.py", "تنظیمات، دانلود و کدهای شخصی"),
    ("requirements.txt", "بسته‌های لازم"),
    (".streamlit/config.toml", "تنظیمات ظاهر و سرور"),
    ("README.md", "راهنمای نصب و اجرا"),
)
WATCHLIST_PATH = APP_DIR / "watchlist.json"
DEFAULT_WATCHLIST = ["SPY", "AAPL", "MSFT", "NVDA", "^N225", "7203.T", "6758.T"]
PLUGIN_TEMPLATE = '''"""کد شخصی من — توضیح کوتاه"""


def analyze(context: dict):
    """تحلیل متنی این کد برای نماد انتخاب‌شده."""
    frame = context["frame"]
    last = frame.iloc[-1]
    price = float(last["close"])
    rsi = last["rsi"]
    rsi_text = "—" if rsi != rsi else f"{float(rsi):.0f}"
    return f"{context['symbol']}: قیمت {price:,.2f} | RSI {rsi_text} | ناحیه {context['plan']['zone']}"


def signal(frame, info):
    """اختیاری: برای هر روز ۰ (نقد) یا ۱ (بازار). اگر باشد، در بک‌تست می‌آید."""
    return (frame["close"] > frame["sma200"]).astype(float)
'''


def clean_name(name: str) -> str:
    """Return a safe Python file name or an empty string."""
    name = (name or "").strip()
    if name and not name.endswith(".py"):
        name += ".py"
    stem = name[:-3] if name.endswith(".py") else name
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", stem):
        return ""
    return stem + ".py"


def clean_symbol(text: str) -> str:
    return (text or "").strip().upper().replace(" ", "")


def valid_symbol(symbol: str) -> bool:
    return bool(re.fullmatch(r"[A-Z0-9^][A-Z0-9.\-=^]{0,14}", symbol or ""))


def load_watchlist() -> list[str]:
    """Saved symbol list, or the default list when nothing is saved."""
    try:
        saved = json.loads(WATCHLIST_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        saved = None
    if isinstance(saved, list):
        items = [clean_symbol(item) for item in saved if isinstance(item, str)]
        items = [item for item in items if valid_symbol(item)]
        if items:
            return list(dict.fromkeys(items))
    return list(DEFAULT_WATCHLIST)


def save_watchlist(symbols: list[str]) -> list[str]:
    items = [clean_symbol(item) for item in symbols]
    items = list(dict.fromkeys(item for item in items if valid_symbol(item)))
    WATCHLIST_PATH.write_text(json.dumps(items, ensure_ascii=False, indent=1), encoding="utf-8")
    return items


def add_symbol(symbol: str) -> tuple[bool, str, list[str]]:
    """Add one symbol to the saved list: (ok, message, list)."""
    code = clean_symbol(symbol)
    if not valid_symbol(code):
        return False, "نماد معتبر نیست. مثال: TSLA، 0700.HK، BTC-USD، ^GSPC", load_watchlist()
    items = load_watchlist()
    if code in items:
        return True, f"{code} از قبل در فهرست هست.", items
    items.append(code)
    return True, f"{code} به فهرست اضافه شد.", save_watchlist(items)


def remove_symbol(symbol: str) -> list[str]:
    items = [item for item in load_watchlist() if item != clean_symbol(symbol)]
    if not items:
        items = list(DEFAULT_WATCHLIST)
    return save_watchlist(items)


def source_options() -> list[tuple[str, str]]:
    """Core files plus custom files that exist: (relative path, label)."""
    options: list[tuple[str, str]] = []
    for name, title in CORE_FILES:
        if (APP_DIR / name).exists():
            options.append((name, f"{name} — {title}"))
    for path in custom_files():
        options.append((f"custom/{path.name}", f"custom/{path.name} — کد شخصی"))
    return options


def read_source(relative: str) -> str:
    path = (APP_DIR / relative).resolve()
    if APP_DIR not in path.parents and path != APP_DIR:
        return ""
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        return f"خواندن فایل ممکن نشد: {exc}"


def language_of(relative: str) -> str:
    if relative.endswith(".py"):
        return "python"
    if relative.endswith(".toml"):
        return "toml"
    if relative.endswith(".md"):
        return "markdown"
    return "text"


def custom_files() -> list[Path]:
    if not CUSTOM_DIR.exists():
        return []
    return sorted(path for path in CUSTOM_DIR.glob("*.py") if path.is_file())


def save_custom(original_name: str, code: str) -> tuple[bool, str]:
    """Create or replace a custom code file. Core files cannot be overwritten."""
    name = clean_name(original_name)
    if not name:
        return False, "نام فایل باید فقط حرف انگلیسی، عدد و زیرخط باشد؛ مثلاً my_filter.py"
    if (APP_DIR / name).exists() or name == "ai_config.json":
        return False, "این نام برای فایل اصلی برنامه است؛ نام دیگری انتخاب کنید."
    CUSTOM_DIR.mkdir(exist_ok=True)
    (CUSTOM_DIR / name).write_text(code or "", encoding="utf-8")
    return True, name


def delete_custom(name: str) -> bool:
    clean = clean_name(name)
    if not clean:
        return False
    path = CUSTOM_DIR / clean
    try:
        path.unlink()
        return True
    except FileNotFoundError:
        return False


def custom_code(name: str) -> str:
    path = CUSTOM_DIR / clean_name(name)
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return ""


def _load_module(path: Path):
    module_name = f"custom_code_{path.stem}"
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError("فایل پایتون شناسایی نشد.")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def load_plugins() -> list[dict]:
    """Load every custom file and return its callable parts or its error."""
    plugins: list[dict] = []
    for path in custom_files():
        entry = {"name": path.name, "title": path.stem, "analyze": None, "signal": None, "error": None}
        try:
            module = _load_module(path)
        except Exception as exc:  # noqa: BLE001 - shown to the user as text
            entry["error"] = f"{type(exc).__name__}: {exc}"
            plugins.append(entry)
            continue
        doc = (getattr(module, "__doc__", "") or "").strip().splitlines()
        if doc:
            entry["title"] = doc[0][:60]
        analyze = getattr(module, "analyze", None)
        signal = getattr(module, "signal", None)
        entry["analyze"] = analyze if callable(analyze) else None
        entry["signal"] = signal if callable(signal) else None
        plugins.append(entry)
    return plugins


def plugin_signature(plugins: list[dict]) -> tuple:
    """Files and modification times, used to detect changes between runs."""
    stamp = []
    for path in custom_files():
        try:
            stamp.append((path.name, path.stat().st_mtime_ns))
        except OSError:
            continue
    return tuple(stamp)


def plugin_positions(signal, frame: pd.DataFrame, info: dict) -> pd.Series | None:
    """Call a plugin's signal and align the result with the price frame."""
    try:
        raw = signal(frame.copy(), dict(info or {}))
    except Exception:  # noqa: BLE001 - a broken plugin must not stop the backtest
        return None
    if not isinstance(raw, pd.Series) or raw.empty:
        return None
    aligned = raw.astype(float).reindex(frame.index).ffill().fillna(0.0).clip(0.0, 1.0)
    return aligned


def run_analyze(analyze, context: dict) -> str:
    """Run a plugin's analyze function and turn its result into text."""
    try:
        result = analyze(context)
    except Exception as exc:  # noqa: BLE001 - shown to the user as text
        return f"خطا در اجرای کد: {type(exc).__name__}: {exc}"
    if isinstance(result, str):
        return result
    if result is None:
        return "کد نتیجه‌ای برنگرداند."
    try:
        return json.dumps(result, ensure_ascii=False, indent=2, default=str)
    except (TypeError, ValueError):
        return str(result)


def build_zip() -> bytes:
    """ZIP of the whole app except caches, the virtualenv and the API key file."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(APP_DIR.rglob("*")):
            if not path.is_file():
                continue
            relative = path.relative_to(APP_DIR)
            if any(part in SKIP_DIRS for part in relative.parts):
                continue
            if path.name in SKIP_FILES or path.suffix == ".pyc":
                continue
            archive.write(path, Path("dideban-bazaar") / relative)
    return buffer.getvalue()
