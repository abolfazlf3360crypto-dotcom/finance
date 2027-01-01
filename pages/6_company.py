from pathlib import Path

import pandas as pd
import streamlit as st
import yfinance as yf

THESES = Path(__file__).resolve().parent.parent / "theses.csv"
st.set_page_config(page_title="شرکت", layout="wide")
st.title("فاندامنتال، تقویم و فرضیه‌ی معامله")
symbol = st.text_input("نماد", "NVDA").strip().upper()
info, calendar, price = {}, {}, None
try:
    ticker = yf.Ticker(symbol)
    info = ticker.info or {}
except Exception as error:  # noqa: BLE001
    st.warning(f"داده‌ی بنیادی دریافت نشد: {error}")

try:
    calendar = ticker.calendar
except Exception as error:  # noqa: BLE001
    calendar = {}
    st.caption(f"تقویم گزارش سود دریافت نشد: {error}")

try:
    prices = ticker.history(period="5d").get("Close", pd.Series(dtype=float)).dropna()
    price = float(prices.iloc[-1]) if not prices.empty else None
except Exception as error:  # noqa: BLE001
    st.caption(f"قیمت اخیر دریافت نشد: {error}")


def show(key, percent=False):
    value = info.get(key)
    if value is None:
        return "—"
    return f"{value * 100:.1f}%" if percent else f"{value:,.1f}"


fcf, cap = info.get("freeCashflow"), info.get("marketCap")
rows = {"رشد درآمد (سالانه)": show("revenueGrowth", True), "حاشیه‌ی سود عملیاتی": show("operatingMargins", True),
        "بازده جریان نقد آزاد": f"{fcf / cap * 100:.1f}%" if fcf and cap and info.get("currency") == info.get("financialCurrency") else "—",
        "P/E گذشته": show("trailingPE"), "P/E آینده (برآورد تحلیلگران)": show("forwardPE")}
st.table(pd.DataFrame(rows.items(), columns=["شاخص", "مقدار"]))
if isinstance(calendar, pd.DataFrame):
    if "Earnings Date" in calendar.index:
        raw_dates = calendar.loc["Earnings Date"].dropna().tolist()
    elif "Earnings Date" in calendar.columns:
        raw_dates = calendar["Earnings Date"].dropna().tolist()
    else:
        raw_dates = []
elif isinstance(calendar, dict):
    raw_dates = calendar.get("Earnings Date", [])
    if isinstance(raw_dates, pd.Series):
        raw_dates = raw_dates.dropna().tolist()
    elif not isinstance(raw_dates, (list, tuple)):
        raw_dates = [] if raw_dates is None else [raw_dates]
else:
    raw_dates = []
st.write("گزارش سود بعدی:", str(raw_dates[0]) if raw_dates else "نامشخص")

st.subheader("فرضیه‌ی معامله")
saved = pd.read_csv(THESES) if THESES.exists() else pd.DataFrame(columns=["symbol", "why", "invalid_below", "date"])
why = st.text_area("چرا می‌خرم؟")
below = st.number_input("فرضیه باطل است اگر قیمت زیر این برود", 0.0)
if st.button("ثبت") and why and below > 0:
    row = {"symbol": symbol, "why": why, "invalid_below": below, "date": str(pd.Timestamp.today().date())}
    saved = pd.concat([saved, pd.DataFrame([row])], ignore_index=True)
    saved.to_csv(THESES, index=False)
mine = saved[saved.symbol == symbol]
st.dataframe(mine, hide_index=True)
if price and len(mine) and price < float(mine.invalid_below.iloc[-1]):
    st.error(f"قیمت {price:.2f} زیر سطح ابطال است؛ فرضیه را دوباره بررسی کن.")
