"""Turn transactions into regular time series (zero-filled, partial edge periods dropped)."""
from __future__ import annotations

import pandas as pd

from .engine import Engine

GRAIN = {"D": "day", "W": "week", "M": "month"}
PANDAS_FREQ = {"D": "D", "W": "7D", "M": "MS"}


def to_series(eng: Engine, metric: str = "revenue", freq: str = "D", filters: dict | None = None,
              complete_only: bool = True) -> tuple[pd.Series, list[str]]:
    """Return (series, notes). Missing periods are zero (no sales); incomplete first/last periods are dropped."""
    df, _ = eng.breakdown(metric, by=GRAIN[freq], filters=filters)
    notes: list[str] = []
    if df.empty:
        return pd.Series(dtype=float), ["No data for this selection."]
    s = df.set_index(GRAIN[freq])[metric].astype(float).sort_index()
    lo, hi = pd.Timestamp(eng.min_date), pd.Timestamp(eng.as_of)
    if complete_only:
        if freq == "W":
            if lo.weekday() != 0:
                s, lo = s[s.index > lo], None
                notes.append("Dropped the first week because the data starts mid-week.")
            if hi.weekday() != 6:
                s = s[s.index + pd.Timedelta(days=6) <= hi]
                notes.append("Dropped the last week because the data ends mid-week.")
        elif freq == "M":
            if lo.day != 1:
                s = s[s.index > lo]
                notes.append("Dropped the first month because the data starts mid-month.")
            if hi != hi + pd.offsets.MonthEnd(0):
                s = s[s.index + pd.offsets.MonthEnd(0) <= hi]
                notes.append("Dropped the last month because the data ends mid-month.")
    if s.empty:
        return s, notes + ["Not enough complete periods."]
    full = pd.date_range(s.index.min(), s.index.max(), freq=PANDAS_FREQ[freq])
    s = s.reindex(full).fillna(0.0)
    s.index.name = "date"
    return s, notes
