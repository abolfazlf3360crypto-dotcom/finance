"""Bounded, walk-forward parameter research for the RSI strategy.

This module never places orders or silently changes a live strategy. It selects
a candidate only after validation folds and reports a separate untouched
holdout result. The holdout is diagnostic, not a guarantee of future returns.
"""
from __future__ import annotations

from itertools import product

import numpy as np
import pandas as pd


DEFAULT_PARAMS = {"entry_rsi": 30, "exit_rsi": 70}


def _positions(rsi: pd.Series, entry_rsi: int, exit_rsi: int) -> pd.Series:
    """Long/cash state machine; signals at close are applied next session."""
    state = 0.0
    values: list[float] = []
    for value in rsi:
        if pd.isna(value):
            values.append(state)
            continue
        if state == 0.0 and value <= entry_rsi:
            state = 1.0
        elif state == 1.0 and value >= exit_rsi:
            state = 0.0
        values.append(state)
    return pd.Series(values, index=rsi.index, dtype="float64")


def _metrics(close: pd.Series, positions: pd.Series, start: int, end: int,
             fee_pct: float) -> dict:
    """Evaluate next-day returns inside [start, end), including turnover costs."""
    prices = close.astype(float)
    returns = prices.pct_change().fillna(0.0)
    weights = positions.reindex(prices.index).shift(1).fillna(0.0)
    turnover = weights.diff().abs()
    if len(turnover):
        turnover.iloc[0] = abs(float(weights.iloc[0]))
    net = (weights * returns - turnover * fee_pct).iloc[start:end].dropna()
    if len(net) < 30:
        return {"score": -1e9, "cagr": None, "sharpe": None,
                "max_drawdown": None, "trades": 0, "observations": len(net)}
    equity = (1.0 + net).cumprod()
    years = len(net) / 252.0
    final = float(equity.iloc[-1])
    cagr = final ** (1.0 / years) - 1.0 if final > 0 and years > 0 else -1.0
    std = float(net.std())
    sharpe = float(net.mean() / std * np.sqrt(252)) if std > 0 else 0.0
    max_dd = float((equity / equity.cummax() - 1.0).min())
    trades = int(np.ceil(float(turnover.iloc[start:end].sum()) / 2.0))
    # Prefer sustainable growth, penalize deep drawdowns and unstable volatility.
    score = cagr - 0.75 * abs(max_dd) + 0.025 * np.clip(sharpe, -3.0, 3.0)
    return {"score": float(score), "cagr": float(cagr),
            "sharpe": float(sharpe), "max_drawdown": float(max_dd),
            "trades": trades, "observations": len(net)}


def optimize_rsi_walk_forward(
    frame: pd.DataFrame,
    *,
    fee_pct: float = 0.001,
    min_trades: int = 3,
    validation_folds: int = 3,
) -> dict:
    """Search a small bounded RSI grid, validate chronologically, then hold out.

    The first 20% is warm-up/context, the next 60% is split into chronological
    validation folds, and the final 20% is untouched until candidate selection.
    No random shuffling is used. Only a modest grid is searched to limit
    multiple-testing/overfit risk.
    """
    if "close" not in frame or "rsi" not in frame:
        raise ValueError("frame must contain close and rsi columns")
    data = frame[["close", "rsi"]].dropna()
    n = len(data)
    if n < 500:
        raise ValueError("برای بهینه‌سازی معتبر RSI حداقل ۵۰۰ مشاهده‌ی روزانه لازم است.")
    close, rsi = data["close"], data["rsi"]
    start = int(n * 0.20)
    holdout_start = int(n * 0.80)
    if holdout_start - start < 180 or n - holdout_start < 60:
        raise ValueError("طول تاریخچه برای تفکیک اعتبارسنجی و آزمون نهایی کافی نیست.")

    boundaries = np.linspace(start, holdout_start, validation_folds + 1, dtype=int)
    candidates = [
        {"entry_rsi": entry, "exit_rsi": exit_}
        for entry, exit_ in product((20, 25, 30, 35), (60, 65, 70, 75))
        if exit_ - entry >= 30
    ]
    baseline = DEFAULT_PARAMS.copy()
    evaluated = []
    for params in candidates:
        pos = _positions(rsi, **params)
        folds = [
            _metrics(close, pos, int(boundaries[i]), int(boundaries[i + 1]), fee_pct)
            for i in range(validation_folds)
        ]
        valid_folds = [m for m in folds if m["cagr"] is not None and m["trades"] >= min_trades]
        avg_score = float(np.mean([m["score"] for m in valid_folds])) if len(valid_folds) == validation_folds else -1e9
        evaluated.append({"params": params, "validation_score": avg_score,
                          "validation_folds": folds})

    base_row = next(row for row in evaluated if row["params"] == baseline)
    best = max(evaluated, key=lambda row: row["validation_score"])
    # Avoid switching for tiny/noisy improvements.
    accepted = (
        best["params"] != baseline
        and best["validation_score"] > base_row["validation_score"] + 0.01
        and best["validation_score"] > -1e8
    )
    selected = best if accepted else base_row
    selected_positions = _positions(rsi, **selected["params"])
    baseline_positions = _positions(rsi, **baseline)
    holdout = {
        "candidate": _metrics(close, selected_positions, holdout_start, n, fee_pct),
        "baseline": _metrics(close, baseline_positions, holdout_start, n, fee_pct),
    }
    # The holdout never chooses parameters; it can only flag a weak result.
    holdout_pass = (
        holdout["candidate"]["cagr"] is not None
        and holdout["candidate"]["max_drawdown"] is not None
        and holdout["candidate"]["cagr"] >= 0
        and holdout["candidate"]["max_drawdown"] > -0.35
    )
    return {
        "status": "candidate_selected" if accepted else "baseline_kept",
        "params": selected["params"],
        "baseline_params": baseline,
        "validation_score": selected["validation_score"],
        "baseline_validation_score": base_row["validation_score"],
        "holdout": holdout,
        "holdout_pass": bool(holdout_pass),
        "candidate_count": len(candidates),
        "validation_folds": selected["validation_folds"],
        "observations": n,
        "holdout_start": str(data.index[holdout_start].date()),
        "warning": "این خروجی پژوهشی است؛ تا عبور از آزمون‌های بیشتر، برای معامله‌ی واقعی فعال نشود.",
    }
