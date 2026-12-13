"""Customer value segments (RFM), concentration and a win-back list. No labels needed, so it works on any sales file."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .engine import Engine

SEGMENT_ORDER = ["Champions", "Loyal", "New / promising", "Needs attention", "At risk", "Hibernating"]


def customer_table(eng: Engine) -> pd.DataFrame:
    if not eng.has("customer_id"):
        return pd.DataFrame()
    n_orders = "COUNT(DISTINCT order_id)" if eng.has("order_id") else "COUNT(*)"
    t = eng.q(f"SELECT customer_id, MIN(date) AS first_order, MAX(date) AS last_order, {n_orders} AS orders, "
              "SUM(revenue) AS revenue FROM orders WHERE revenue > 0 AND customer_id IS NOT NULL GROUP BY 1")
    d = eng.q("SELECT customer_id, date FROM orders WHERE revenue > 0 AND customer_id IS NOT NULL GROUP BY 1, 2")
    d = d.sort_values(["customer_id", "date"])
    d["gap"] = d.groupby("customer_id")["date"].diff().dt.days
    med = d.groupby("customer_id")["gap"].median().rename("typical_gap_days")
    t = t.merge(med, on="customer_id", how="left")
    t["days_since_last"] = (pd.Timestamp(eng.as_of) - t["last_order"]).dt.days
    return t


def _score(x: pd.Series, higher_is_better: bool = True) -> pd.Series:
    pr = x.rank(method="average", pct=True)
    s = np.ceil(pr * 5).clip(1, 5)
    return s if higher_is_better else 6 - s


def _label(r: int, f: int) -> str:
    if r >= 4 and f >= 4:
        return "Champions"
    if r >= 3 and f >= 3:
        return "Loyal"
    if r >= 4 and f <= 2:
        return "New / promising"
    if r <= 2 and f >= 3:
        return "At risk"
    if r == 3:
        return "Needs attention"
    return "Hibernating"


def rfm(eng: Engine) -> tuple[pd.DataFrame, pd.DataFrame]:
    t = customer_table(eng)
    if t.empty:
        return t, pd.DataFrame()
    t["R"] = _score(t["days_since_last"], higher_is_better=False)
    t["F"] = _score(t["orders"])
    t["M"] = _score(t["revenue"])
    t["segment"] = [_label(int(r), int(f)) for r, f in zip(t["R"], t["F"])]
    g = t.groupby("segment").agg(customers=("customer_id", "count"), revenue=("revenue", "sum"),
                                 avg_orders=("orders", "mean"), avg_days_since_last=("days_since_last", "mean"))
    g["share_of_customers"] = g["customers"] / g["customers"].sum() * 100
    g["share_of_revenue"] = g["revenue"] / g["revenue"].sum() * 100
    g = g.reindex([s for s in SEGMENT_ORDER if s in g.index]).reset_index()
    return t, g


def winback_list(eng: Engine, min_orders: int = 3, overdue_x: float = 2.0, min_days: int = 21, top: int = 5000) -> pd.DataFrame:
    t = customer_table(eng)
    if t.empty:
        return t
    t = t[(t["orders"] >= min_orders) & t["typical_gap_days"].notna()].copy()
    t["overdue_x"] = t["days_since_last"] / t["typical_gap_days"].clip(lower=1)
    t = t[(t["overdue_x"] >= overdue_x) & (t["days_since_last"] >= min_days)]
    t["expected_by"] = t["last_order"] + pd.to_timedelta(t["typical_gap_days"], unit="D")
    cols = ["customer_id", "orders", "revenue", "last_order", "typical_gap_days", "days_since_last", "overdue_x"]
    return t.sort_values("revenue", ascending=False).head(top)[cols].reset_index(drop=True)


def concentration(eng: Engine, top_share: float = 0.10) -> dict | None:
    t = customer_table(eng)
    if t.empty:
        return None
    t = t.sort_values("revenue", ascending=False)
    k = max(1, int(round(len(t) * top_share)))
    return {"customers": len(t), "top_n": k, "top_share_of_revenue": float(t["revenue"].head(k).sum() / t["revenue"].sum() * 100)}
