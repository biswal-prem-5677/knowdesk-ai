"""What-if arithmetic. Transparent assumptions, no pretence of causal modelling."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .engine import Engine
from .periods import Period


@dataclass
class ScenarioResult:
    table: pd.DataFrame
    assumptions: list[str]
    breakeven_volume_pct: float | None
    facts: dict = field(default_factory=dict)
    sql: str = ""


def base_numbers(eng: Engine, period: Period) -> tuple[dict, str]:
    sel = ["SUM(revenue) AS revenue", "SUM(quantity) AS units" if eng.has("quantity") else "NULL AS units"]
    if eng.has("cost"):
        sel += ["SUM(CASE WHEN cost IS NOT NULL THEN revenue END) AS costed_revenue", "SUM(cost) AS cost"]
    sql = f"SELECT {', '.join(sel)} FROM orders WHERE {period.sql()}"
    r = eng.q(sql).iloc[0].to_dict()
    return {k: (None if pd.isna(v) else float(v)) for k, v in r.items()}, sql


def run_scenario(base: dict, price_pct: float = 0.0, volume_pct: float = 0.0, cost_pct: float = 0.0,
                 elasticity: float = 0.0) -> ScenarioResult:
    p, v, c = price_pct / 100, volume_pct / 100, cost_pct / 100
    f = (1 + v) * (1 + elasticity * p)             # total volume factor
    rev0 = base["revenue"]
    rev1 = rev0 * (1 + p) * f
    rows = [("Revenue", rev0, rev1, "money")]
    margin0 = None
    be = None
    facts = {"base_revenue": rev0, "scenario_revenue": rev1, "volume_factor": f}
    if base.get("units") is not None:
        rows.append(("Units sold", base["units"], base["units"] * f, "int"))
    if base.get("cost") is not None and base.get("costed_revenue"):
        crev0, cost0 = base["costed_revenue"], base["cost"]
        prof0 = crev0 - cost0
        crev1, cost1 = crev0 * (1 + p) * f, cost0 * f * (1 + c)
        prof1 = crev1 - cost1
        margin0 = prof0 / crev0
        rows += [("Cost of goods", cost0, cost1, "money"), ("Gross profit", prof0, prof1, "money"),
                 ("Gross margin %", margin0 * 100, prof1 / crev1 * 100 if crev1 else np.nan, "pct")]
        facts.update(base_profit=prof0, scenario_profit=prof1)
        if p != 0 and (margin0 + p) > 0:
            be = -p / (margin0 + p) * 100
            facts["breakeven_volume_pct"] = be
    df = pd.DataFrame([{"Metric": m, "Current": a, "Scenario": b, "Change": b - a,
                        "Change %": (b - a) / abs(a) * 100 if a else np.nan, "kind": k} for m, a, b, k in rows])
    notes = [f"Starts from the actual numbers of the chosen period (revenue {rev0:,.0f}).",
             f"Volume changes by {v * 100:+.1f}% (your input) and by {elasticity * p * 100:+.1f}% from the price change "
             f"(assumed price elasticity {elasticity:+.1f}; 0 means customers do not react to price).",
             "Costs per unit are held constant unless you changed them. Fixed costs, ad spend and competitor reactions are not modelled.",
             "This is arithmetic on your assumptions, not a prediction of how customers will behave."]
    return ScenarioResult(df, notes, be, facts)
