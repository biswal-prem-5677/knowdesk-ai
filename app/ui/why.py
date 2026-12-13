"""Why did it change? Contributions, price/volume/mix and the evidence."""
from __future__ import annotations

import streamlit as st

from insightflow import fmt, viz
from insightflow.metrics import METRICS
from insightflow.periods import like_for_like, month_period

from . import common as C


def render() -> None:
    C.page_header("Why it happened", "Why it changed", "Splits any change into where it came from. These are contributions, not proof of cause.")
    if not C.need_data("why"):
        return
    S = C.state()
    ctx, eng = S.ctx, S.ctx.engine
    months = list(ctx.series("revenue", "M")[0].index)[::-1]
    if len(months) < 2:
        C.callout("warn", "At least two complete months of data are needed.")
        return
    c1, c2 = st.columns([2, 1])
    labels = [m.strftime("%B %Y") for m in months]
    sel = c1.selectbox("Month to explain", labels, index=0, key="why_month")
    metric = c2.selectbox("Metric", [k for k in ["revenue", "profit", "units", "orders"] if k in eng.available_metrics()],
                          format_func=lambda k: METRICS[k].label, key="why_metric")
    m = months[labels.index(sel)]
    cur0 = month_period(m.year, m.month)
    cur, base = like_for_like(cur0, eng.as_of)
    if base.start < eng.min_date:
        C.callout("warn", "There is no earlier month to compare with.")
        return
    rep = ctx.drivers(metric, cur, base)
    C.callout("bad" if rep.delta < 0 else "good", rep.narrative[0])
    kind = METRICS[metric].kind
    left, right = st.columns([3, 2], gap="large")
    first = next((d for d in ("product", "region", "category", "channel") if d in rep.contributions), None)
    with left:
        if first:
            t = rep.contributions[first]
            top = t[~t[first].astype(str).str.startswith("All other")].head(6)
            C.show_fig(viz.waterfall(top, first, base.label, rep.base_value, cur.label, rep.cur_value, f"What moved {METRICS[metric].label.lower()} (by {first})"), key="why_wf")
    with right:
        st.markdown("**The story in numbers**")
        for line in rep.narrative[1:]:
            st.markdown(f"- {line}")
        if rep.stockouts is not None and len(rep.stockouts):
            C.callout("warn", "Sales gaps found: " + "; ".join(f"{r['product']} ({int(r['days'])} days from {r['start']:%d %b})" for _, r in rep.stockouts.head(3).iterrows()))
    tabs = st.tabs([f"By {d}" for d in rep.contributions] + (["Price / volume / mix"] if rep.pvm else []) + (["Discounting"] if rep.discount_by is not None else []))
    for tab, (d, t) in zip(tabs, rep.contributions.items()):
        with tab:
            C.show_fig(viz.delta_bars(t.head(10), d, "delta", f"Change in {METRICS[metric].label.lower()} by {d}"), key=f"why_d_{d}")
            C.show_df(C.pretty(t, money=["base", "current", "delta"] if kind == "money" else [], integer=["base", "current", "delta"] if kind == "int" else [],
                               pct=["pct_change", "share_of_change"], rename={"base": base.label, "current": cur.label, "delta": "Change", "pct_change": "Change %", "share_of_change": "Share of net change"}))
    i = len(rep.contributions)
    if rep.pvm:
        with tabs[i]:
            p = rep.pvm
            cc = st.columns(5)
            for col, (lab, k) in zip(cc, [("Price & discounts", "price"), ("Volume", "volume"), ("Product mix", "mix"), ("New / lost products", "new_lost"), ("Total change", "total")]):
                col.metric(lab, fmt.signed_money(p[k]))
            st.caption("Price = change in average selling price × current units. Volume = change in units at last period's average price. Mix = shift towards cheaper or dearer products. The four parts add up exactly to the total change.")
            if rep.orders_aov:
                o = rep.orders_aov
                st.markdown(f"**Orders vs order size:** {fmt.signed_money(o['order_effect'])} from the number of orders ({fmt.number(o['orders_base'])} → {fmt.number(o['orders_cur'])}) and {fmt.signed_money(o['aov_effect'])} from average order value ({fmt.money(o['aov_base'])} → {fmt.money(o['aov_cur'])}).")
            for d, t in rep.pvm_by.items():
                st.markdown(f"**Price and volume effects by {d}**")
                C.show_df(C.pretty(t, money=["price", "volume_and_mix", "new_lost", "total"], rename={"volume_and_mix": "Volume & mix", "new_lost": "New / lost"}))
        i += 1
    if rep.discount_by is not None:
        with tabs[i]:
            d = rep.discount_by
            C.show_df(C.pretty(d, pct=["base_%", "current_%"], pts=["change_pp"], rename={"base_%": f"Discount rate {base.label}", "current_%": f"Discount rate {cur.label}", "change_pp": "Change"}))
    with st.expander("Caveats"):
        for c in rep.caveats:
            st.markdown(f"- {c}")
