from pathlib import Path

import pandas as pd
import streamlit as st

import risk

st.set_page_config(page_title="ریسک", layout="wide")
st.title("مدیریت ریسک و سرمایه")
path = Path(__file__).resolve().parent.parent / "journal" / "portfolio.csv"
capital = st.number_input("سرمایه (دلار)", 100.0, value=10000.0)
if path.exists():
    data = pd.read_csv(path)
    for method, group in data.groupby("method"):
        latest = group[group.date == group.date.max()]
        latest = latest[latest.weight > 0]
        st.subheader(f"{method} — ثبت‌شده در {group.date.max()}")
        st.dataframe(latest.assign(**{"مبلغ $": (latest.weight * capital).round(0),
                                      "سهم ٪": (latest.weight * 100).round(1)})
                     [["symbol", "سهم ٪", "مبلغ $"]], hide_index=True)
        st.write(f"نقد: {100 - latest.weight.sum() * 100:.1f}%")
else:
    st.info("هنوز سبدی ثبت نشده است. بعد از اجرای بعدی، git pull بزن.")

st.subheader("اندازه‌ی یک معامله بر اساس حد ضرر")
price = st.number_input("قیمت ورود", 0.01, value=100.0)
stop = st.number_input("حد ضرر", 0.01, value=92.0)
loss = st.slider("حداکثر زیان از کل سرمایه ٪", 0.25, 3.0, 1.0, 0.25)
units = risk.size_by_stop(capital, price, stop, loss)
st.metric("تعداد واحد", f"{units:.4f}", f"ارزش {units * price:,.0f} $", delta_color="off")
st.caption("برای سهام ژاپن قیمت‌ها را به دلار وارد کن. حد ضرر در جهش قیمت تضمین نمی‌شود.")
