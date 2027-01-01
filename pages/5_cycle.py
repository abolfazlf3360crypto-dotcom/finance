import streamlit as st

import cycle
from market_data import load_close

st.set_page_config(page_title="چرخه‌ی اقتصادی", layout="wide")
st.title("چرخه‌ی شش‌مرحله‌ای")
try:
    table, stage, up = cycle.current(load_close)
    now, month = int(stage.iloc[-1]), stage.index[-1]
except Exception as error:  # noqa: BLE001
    st.error(f"داده دریافت نشد: {error}")
    st.stop()
st.metric(f"مرحله در پایان {month:%Y-%m}", now or "نامشخص")
for column, (key, name) in zip(st.columns(3), cycle.NAMES.items()):
    column.metric(f"{name} ({cycle.ASSETS[key]})", "صعودی" if up[key].iloc[-1] else "نزولی")
st.line_chart(stage.tail(60))
st.subheader("آزمون تاریخی: ماه بعد از هر مرحله چه شد؟")
st.dataframe(cycle.history(table, stage), hide_index=True)
st.caption("مرحله از روند قیمت خوانده می‌شود، نه از داده‌ی رکود و رونق. صفر یعنی ترکیب خارج از نمودار. "
           "وارد سیگنال خرید نمی‌شود.")
