"""Results of the nightly forward test, read from the journal folder."""
from datetime import date
from pathlib import Path

import pandas as pd
import streamlit as st

JOURNAL = Path(__file__).resolve().parent.parent / "journal"
st.set_page_config(page_title="نتیجه‌ی آزمون", layout="wide")
st.title("نتیجه‌ی آزمون رو به جلو")


def read(name):
    path = JOURNAL / name
    return pd.read_csv(path) if path.exists() and path.stat().st_size else pd.DataFrame()


signals = read("signals.csv")
if signals.empty:
    st.info("هنوز داده‌ای ثبت نشده است.")
    st.stop()

last = date.fromisoformat(str(signals.recorded.max())[:10])
age = (date.today() - last).days
(st.error if age > 2 else st.success)(f"آخرین ثبت: {last} ({age} روز پیش)")
st.caption("برای دیدن داده‌ی تازه، اول git pull بزن.")
problems = JOURNAL / "problems.txt"
if problems.exists() and problems.read_text(encoding="utf-8").strip():
    st.warning("خطاهای آخرین اجرا:")
    st.code(problems.read_text(encoding="utf-8"))

results = read("results.csv")
if not results.empty:
    st.subheader("ستاپ‌ها")
    only = st.checkbox("فقط نامزدها (candidate)")
    shown = results[results.status == "candidate"] if only else results
    st.dataframe(shown.sort_values(["days", "return_%"], ascending=False), hide_index=True)
    st.caption("candidate اثبات نیست: بین ده‌ها ترکیب، بعضی شانسی خوب می‌شوند.")

report = JOURNAL / "report.md"
if report.exists():
    with st.expander("گزارش کامل (خبرها و سبدها)"):
        st.markdown(report.read_text(encoding="utf-8"))

scores = read("scores.csv")
if not scores.empty:
    st.subheader("امتیاز داشبورد در طول زمان")
    symbol = st.selectbox("نماد", sorted(scores.symbol.unique()))
    history = scores[scores.symbol == symbol]
    st.line_chart(history.set_index("bar")["score"])
    st.dataframe(history.iloc[::-1], hide_index=True)
