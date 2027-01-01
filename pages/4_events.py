import pandas as pd
import streamlit as st

import events
from market_data import load_close

st.set_page_config(page_title="رویدادها", layout="wide")
st.title("پشت خبر: رویداد تا سهم")
items = events.load()
event = items[st.selectbox("رویداد", list(items), format_func=lambda k: items[k]["title"])]
st.info(event["status"])
st.markdown(" ← ".join(event["chain"]))
for text, url in event["facts"]:
    st.markdown(f"- {text} ([منبع]({url}))")

rows = []
for symbol, score in sorted(event["impact"].items(), key=lambda x: x[1]):
    row = {"نماد": symbol, "اثر برآوردی (۳- تا ۳+)": score}
    if event["since"]:
        try:
            close = load_close(symbol, "1y").dropna()
            row["حرکت واقعی از رویداد ٪"] = events.reaction(close, event["since"])
        except Exception:  # noqa: BLE001
            row["حرکت واقعی از رویداد ٪"] = None
    rows.append(row)
st.dataframe(pd.DataFrame(rows), hide_index=True)
st.caption("امتیاز اثر قضاوت است، نه اندازه‌گیری؛ در events.json قابل ویرایش است. حرکت قیمت علت‌های دیگری هم دارد.")

portfolio = events.ROOT / "journal" / "portfolio.csv"
if portfolio.exists():
    data = pd.read_csv(portfolio)
    for method, group in data.groupby("method"):
        latest = group[group.date == group.date.max()]
        score, unknown = events.exposure(event["impact"], dict(zip(latest.symbol, latest.weight)))
        st.metric(f"حساسیت سبد {method}", f"{score:+.2f}", help="میانگین وزنی امتیازها؛ نقد صفر است")
        if unknown:
            st.caption("بدون امتیاز: " + "، ".join(unknown))

news_file = events.ROOT / "journal" / "news.csv"
if news_file.exists():
    found = events.mentions(pd.read_csv(news_file), event["keywords"])
    st.subheader(f"خبرهای ثبت‌شده‌ی مرتبط: {len(found)}")
    st.dataframe(found[["seen", "symbol", "title"]].tail(30), hide_index=True)
