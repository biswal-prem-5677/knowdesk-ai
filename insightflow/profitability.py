"""Which products (or regions, channels...) sell a lot but earn little? Simple, auditable quadrant analysis."""
from __future__ import annotations

import pandas as pd

from .engine import Engine
from .metrics import METRICS
from .periods import Period


def quadrant(eng: Engine, dim: str = "product", period: Period | None = None, top_share: float = 0.4,
             thin_pp: float = 8.0, rich_pp: float = 10.0) -> dict:
    """Flag high-revenue members whose margin is `thin_pp` points below the overall margin."""
    profit, margin = eng.metric_expr("profit"), eng.metric_expr("margin_pct")
    sql = (f"SELECT COALESCE({dim}, '(blank)') AS {dim}, SUM(revenue) AS revenue, {profit} AS profit, {margin} AS margin_pct\n"
           f"FROM orders {eng.where(period)}\nGROUP BY 1")
    df = eng.q(sql)
    overall = eng.kpis(period, ["margin_pct"])["margin_pct"]
    df["revenue_rank"] = df["revenue"].rank(pct=True)
    df["flag"] = ""
    hi = df["revenue_rank"] >= 1 - top_share
    lo = df["revenue_rank"] <= top_share
    df.loc[hi & (df["margin_pct"] <= overall - thin_pp), "flag"] = "High sales, thin margin"
    df.loc[lo & (df["margin_pct"] >= overall + rich_pp), "flag"] = "Low sales, rich margin"
    df = df.sort_values("revenue", ascending=False).reset_index(drop=True)
    return {"table": df.drop(columns="revenue_rank"), "overall_margin": overall, "sql": sql, "dim": dim}
