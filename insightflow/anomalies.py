"""Anomaly detection that explains itself.

Two detectors: (1) unusual days/weeks/months versus the same weekday in recent weeks (robust, MAD-based), and
(2) products that stop selling for far longer than chance allows (likely stock-out or delisting).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .engine import Engine


def _mad(v: np.ndarray) -> float:
    return float(np.nanmedian(np.abs(v - np.nanmedian(v))))


def detect_series_anomalies(y: pd.Series, freq: str = "D", z_thresh: float = 4.0, min_rel: float = 0.20) -> pd.DataFrame:
    cols = ["date", "actual", "expected", "deviation_pct", "score", "kind"]
    if len(y) < 35:
        return pd.DataFrame(columns=cols)
    y = y.astype(float)
    if freq == "D":
        exp = pd.Series(np.nan, index=y.index)
        for wd in range(7):
            g = y[y.index.weekday == wd]
            exp.loc[g.index] = g.shift(1).rolling(6, min_periods=3).median()
        win, minp = 90, 20
    else:
        w = 8 if freq == "W" else 6
        exp = y.shift(1).rolling(w, min_periods=4).median()
        win, minp = 26, 8
    rel = (y - exp) / exp.where(exp > 0)
    scale = rel.shift(1).rolling(win, min_periods=minp).apply(_mad, raw=True) * 1.4826
    score = rel / scale.where(scale > 0)
    flag = (score.abs() > z_thresh) & (rel.abs() > min_rel)
    out = pd.DataFrame({"date": y.index[flag.to_numpy()], "actual": y[flag].to_numpy(), "expected": exp[flag].to_numpy(),
                        "deviation_pct": (rel[flag] * 100).to_numpy(), "score": score[flag].to_numpy()})
    out["kind"] = np.where(out["deviation_pct"] > 0, "spike", "drop")
    return out.reindex(columns=cols).sort_values("score", key=lambda s: s.abs(), ascending=False).reset_index(drop=True)


def detect_stockouts(eng: Engine, min_gap_days: int = 5, max_chance: float = 0.05, window: int = 90,
                     min_history_days: int = 28) -> pd.DataFrame:
    """Runs of no sales that chance alone would very rarely produce.

    A run is flagged when, given how often the product normally sells, the expected number of such gaps
    anywhere in the history is below `max_chance` (5%). Slow sellers are therefore never flagged on thin evidence.
    """
    cols = ["product", "start", "end", "days", "prior_sell_rate", "est_lost_revenue", "ongoing"]
    if not eng.has("product"):
        return pd.DataFrame(columns=cols)
    df = eng.q("SELECT date, COALESCE(product, '(blank)') AS product, COUNT(*) AS lines, SUM(revenue) AS rev "
               "FROM orders WHERE revenue > 0 GROUP BY 1, 2")
    if df.empty:
        return pd.DataFrame(columns=cols)
    days = pd.date_range(eng.min_date, eng.as_of, freq="D")
    lines = df.pivot_table(index="date", columns="product", values="lines", aggfunc="sum").reindex(days).fillna(0.0)
    rev = df.pivot_table(index="date", columns="product", values="rev", aggfunc="sum").reindex(days).fillna(0.0)
    rows = []
    for p in lines.columns:
        sold = lines[p].to_numpy() > 0
        n, i = len(sold), 0
        while i < n:
            if sold[i]:
                i += 1
                continue
            j = i
            while j < n and not sold[j]:
                j += 1
            L = j - i
            if L >= min_gap_days and i >= min_history_days:
                lo = max(0, i - window)
                r = float(sold[lo:i].mean())
                if r >= 0.3 and n * r * (1 - r) ** L < max_chance:
                    rows.append({"product": p, "start": days[i], "end": days[j - 1], "days": L, "prior_sell_rate": r * 100,
                                 "est_lost_revenue": float(rev[p].iloc[lo:i].mean() * L), "ongoing": j == n})
            i = j
    return pd.DataFrame(rows, columns=cols).sort_values("start", ascending=False).reset_index(drop=True)
