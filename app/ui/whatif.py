"""What-if: transparent arithmetic on your own numbers."""
from __future__ import annotations

import streamlit as st

from insightflow import fmt
from insightflow.periods import days_period
from insightflow.scenarios import base_numbers, run_scenario

from . import common as C


def render() -> None:
    C.page_header("Test a decision", "What-if", "Change price, volume or cost and see the effect on your own recent numbers. This is arithmetic on your assumptions, not a prediction.")
    if not C.need_data("whatif"):
        return
    S = C.state()
    eng = S.ctx.engine
    n = st.select_slider("Base period (most recent days)", [30, 60, 90], value=30, key="wi_n")
    c = st.columns(4)
    price = c[0].slider("Price change %", -20, 20, 5, key="wi_price")
    vol = c[1].slider("Volume change % (your own estimate)", -30, 30, 0, key="wi_vol")
    cost = c[2].slider("Unit cost change %", -20, 20, 0, key="wi_cost")
    el = c[3].slider("Price elasticity", -3.0, 0.0, -1.0, 0.1, key="wi_el", help="% change in volume for each +1% in price. 0 = customers ignore price; -1 = a 1% rise loses 1% of volume.")
    p = days_period(eng.as_of, n)
    base, _ = base_numbers(eng, p)
    r = run_scenario(base, price, vol, cost, el)
    t = r.table.copy()
    kinds = dict(zip(t["Metric"], t["kind"]))
    rows = []
    for _, x in t.iterrows():
        k = kinds[x["Metric"]]
        rows.append({"Measure": x["Metric"], "Current": fmt.fmt_value(x["Current"], k), "Scenario": fmt.fmt_value(x["Scenario"], k),
                     "Change": (f"{x['Change']:+.1f} pts" if k == "pct" else fmt.pct(x["Change %"], 1, True))})
    import pandas as pd
    C.show_df(pd.DataFrame(rows))
    if r.breakeven_volume_pct is not None and price:
        C.callout("good" if (el * price / 100 + vol / 100) > r.breakeven_volume_pct / 100 else "warn",
                  f"A {price:+d}% price change keeps gross profit level only if volume changes by {r.breakeven_volume_pct:+.1f}%. With your assumptions, volume changes by {((1 + vol / 100) * (1 + el * price / 100) - 1) * 100:+.1f}%.")
    with st.expander("Assumptions"):
        for a in r.assumptions:
            st.markdown(f"- {a}")
