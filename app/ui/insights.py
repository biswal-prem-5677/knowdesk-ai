"""Insights: evidence-backed recommendations, unusual days, customers and profitability."""
from __future__ import annotations

import html

import pandas as pd
import streamlit as st

from insightflow import fmt, viz
from insightflow.metrics import DIM_LABELS
from insightflow.recommend import build_recommendations

from . import common as C


def render() -> None:
    C.page_header("What to do next", "Insights", "Findings are computed from your data with fixed rules. Each one states its evidence and how confident we are.")
    if not C.need_data("insights"):
        return
    S = C.state()
    ctx, eng = S.ctx, S.ctx.engine
    tabs = st.tabs(["Recommendations", "Unusual days & gaps", "Customers", "Profitability"])
    with tabs[0]:
        recs = ctx.cached(("recs", ctx.last_month().start), lambda: build_recommendations(ctx))
        C.callout("warn", "These are associations found in your data, not proof of cause. Confirm with your own records before acting.")
        for r in recs:
            with st.container(border=True):
                st.markdown(f"<span class='if-pill {r.confidence}'>{r.confidence} confidence</span> &nbsp; <b>{html.escape(r.title)}</b>", unsafe_allow_html=True)
                st.write(r.what_happened)
                for e in r.evidence[:4]:
                    st.markdown(f"- {e}")
                st.caption(f"Why it matters: {r.why_it_matters}")
                if r.next_steps:
                    st.markdown("**What to check or do**")
                    for s in r.next_steps:
                        st.markdown(f"- {s}")
                st.caption(f"Confidence: {r.confidence_reason}")
    with tabs[1]:
        z = st.slider("Sensitivity (lower finds more)", 3.0, 6.0, 4.0, 0.5, key="an_z")
        an = ctx.anomalies(z)
        series, _ = ctx.series("revenue", "D")
        C.show_fig(viz.anomalies(series, an), key="an_chart")
        if len(an):
            C.show_df(C.pretty(an, money=["actual", "expected"], pct=["deviation_pct"], decimals=["score"], dates=["date"],
                               rename={"actual": "Actual", "expected": "Normal for that weekday", "deviation_pct": "Deviation", "score": "Strength", "kind": "Type"}))
        else:
            st.caption("No unusual days at this sensitivity.")
        so = ctx.stockouts()
        st.markdown("**Products that stopped selling for unusually long** (chance alone would almost never do this)")
        if len(so):
            C.show_df(C.pretty(so, money=["est_lost_revenue"], decimals=["prior_sell_rate"], dates=["start", "end"],
                               rename={"prior_sell_rate": "Normally sells on % of days", "est_lost_revenue": "Estimated missed sales", "days": "Days", "start": "From", "end": "To", "ongoing": "Still ongoing"}))
            st.caption("The data cannot prove a stock-out: a delisting or supplier issue looks the same. Check your stock records.")
        else:
            st.caption("None found.")
    with tabs[2]:
        if not eng.has("customer_id"):
            st.caption("This dataset has no customer column.")
        else:
            _, seg = ctx.rfm()
            conc = ctx.concentration()
            m = st.columns(3)
            m[0].metric("Customers", f"{conc['customers']:,}")
            m[1].metric("Top 10% of customers", f"{conc['top_share_of_revenue']:.0f}% of revenue", help="How concentrated revenue is.")
            wb = ctx.winback()
            m[2].metric("Overdue to reorder", f"{len(wb):,}", help="3+ orders and at least twice past their own usual gap.")
            C.show_fig(viz.bar(seg, "segment", "share_of_revenue", "Share of revenue by customer segment", "pct"), key="seg_chart")
            C.show_df(C.pretty(seg, money=["revenue"], pct=["share_of_customers", "share_of_revenue"], decimals=["avg_orders", "avg_days_since_last"], integer=["customers"],
                               rename={"avg_orders": "Avg orders", "avg_days_since_last": "Avg days since last order", "share_of_customers": "% of customers", "share_of_revenue": "% of revenue"}))
            st.caption("Segments use recency, frequency and spend scored 1–5 relative to your other customers.")
            st.markdown("**Win-back list: loyal customers who are overdue** (largest lifetime revenue first)")
            C.show_df(C.pretty(wb.head(50), money=["revenue"], integer=["orders", "days_since_last"], decimals=["typical_gap_days", "overdue_x"], dates=["last_order"],
                               rename={"typical_gap_days": "Usual gap (days)", "days_since_last": "Days since last order", "overdue_x": "Times overdue", "last_order": "Last order"}))
            st.download_button("Download full win-back list (CSV)", wb.to_csv(index=False).encode(), "winback_customers.csv", "text/csv", key="dl_wb")
    with tabs[3]:
        if not (eng.has("cost") and eng.has("product")):
            st.caption("Needs a cost column and a product column.")
        else:
            dims = [d for d in ["product", "category", "region", "channel"] if eng.has(d)]
            d = st.selectbox("Group by", dims, format_func=lambda x: DIM_LABELS[x], key="pq_dim")
            q = ctx.quadrant(d, None)
            C.show_fig(viz.scatter(q["table"], "revenue", "margin_pct", d, "Sales versus margin", "flag", q["overall_margin"]), key="pq_chart")
            C.show_df(C.pretty(q["table"], money=["revenue", "profit"], pct=["margin_pct"], rename={"margin_pct": "Margin", "flag": "Flag"}))
            st.caption("High sales = top 40% by revenue. Thin margin = at least 8 points below the overall margin. Rich margin = 10+ points above.")
