"""Event -> supply chain -> holdings. Impact scores are judgements, not measurements."""
import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent


def load():
    return json.loads((ROOT / "events.json").read_text(encoding="utf-8"))


def mentions(news, keywords):
    """Headlines that match, as an early warning."""
    if news.empty:
        return news
    pattern = r"\b(" + "|".join(map(re.escape, keywords)) + r")"
    return news[news.title.str.contains(pattern, case=False, regex=True, na=False)].drop_duplicates("title")


def exposure(impact, weights):
    """Portfolio-weighted score; holdings without a score are listed as unknown."""
    score = sum(weights[s] * impact.get(s, 0) for s in weights)
    return score, [s for s, w in weights.items() if w > 0 and s not in impact]


def reaction(close, since):
    """Actual move from the last close before the event date to now."""
    before = close[close.index < pd.Timestamp(since)]
    if before.empty or len(close) == len(before):
        return None
    return float(close.iloc[-1] / before.iloc[-1] - 1) * 100
