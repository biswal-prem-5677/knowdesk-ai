"""Restock suggestions from product-level demand forecasts and a simple stock sheet. Transparent reorder maths."""
from __future__ import annotations

import math

import pandas as pd

from .periods import Period


def restock_plan(stock: pd.DataFrame, demand: dict[str, dict], as_of, z: float = 1.65, review_days: int = 7) -> pd.DataFrame:
    """`demand[product] = {"mu_week": forecast units/week, "sigma_week": typical weekly forecast error}`."""
    rows = []
    for _, r in stock.iterrows():
        d = demand.get(r["product"])
        if not d or d["mu_week"] <= 0:
            continue
        per_day = d["mu_week"] / 7
        lead, on_hand = float(r.get("lead_time_days", 7) or 7), float(r["stock_on_hand"])
        cover = on_hand / per_day
        horizon = lead + review_days
        target = per_day * horizon + z * d["sigma_week"] * math.sqrt(horizon / 7)
        qty = max(0, math.ceil(target - on_hand))
        status = "Reorder now" if cover < lead else ("Reorder soon" if cover < horizon else "OK")
        rows.append({"product": r["product"], "stock_on_hand": int(on_hand), "lead_time_days": int(lead),
                     "forecast_per_day": per_day, "days_of_cover": cover,
                     "stock_runs_out": (pd.Timestamp(as_of) + pd.Timedelta(days=cover)).normalize(),
                     "suggested_order_qty": qty if status != "OK" else 0, "status": status})
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    rank = {"Reorder now": 0, "Reorder soon": 1, "OK": 2}
    return out.sort_values(["status", "days_of_cover"], key=lambda s: s.map(rank) if s.name == "status" else s).reset_index(drop=True)
