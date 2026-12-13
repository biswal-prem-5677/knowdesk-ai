"""Executive overview: KPIs with definitions, trend and breakdowns."""
from __future__ import annotations

import streamlit as st

from insightflow import fmt, viz
from insightflow.metrics import DIM_LABELS, METRICS
from insightflow.periods import like_for_like

from . import common as C


def last_day_of_month(d):
    import calendar
    return d.replace(day=calendar.monthrange(d.year, d.month)[1])


def render() -> None:
    C.page_header("What happened", "Overview", "Every figure uses the metric definitions listed at the bottom of the page.")
    if not C.need_data("overview"):
        return
    S = C.state()
    ctx, eng = S.ctx, S.ctx.engine
    cur0, base0 = C.pick_period(ctx, "ov")
    cur, base = cur0, base0
    if base0 is not None and cur0.kind in ("month", "quarter", "year", "week"):
        cur, base = like_for_like(cur0, eng.as_of)
    keys = [k for k in ["revenue", "orders", "aov", "profit", "margin_pct", "customers", "discount_rate"] if k in eng.available_metrics()]
    kc = eng.kpis(cur, keys)
    kb = eng.kpis(base, keys) if base is not None else {}
    st.caption(f"{cur.label}" + (f" compared with {base.label}" if base is not None else ""))
    pf = ctx.pending_flags()
    if pf:
        C.callout("warn", f"{pf['rows']} flagged suspicious amount(s), worth {fmt.money(pf['revenue'])}, are still included in these numbers. "
                          "Review them in the Data workspace; they are excluded only if you approve it.")
    cols = st.columns(min(len(keys), 4))
    for i, k in enumerate(keys):
        m = METRICS[k]
        delta = None
        if base is not None and kc[k] is not None and kb.get(k) is not None:
            delta = f"{kc[k] - kb[k]:+.1f} pts" if m.kind == "pct" else (fmt.pct(fmt.change_pct(kc[k], kb[k]), 1, True) if fmt.change_pct(kc[k], kb[k]) is not None else None)
        with cols[i % len(cols)]:
            st.metric(m.label, fmt.fmt_value(kc[k], m.kind), delta, delta_color="normal" if m.good_when_up else "inverse", help=m.definition)
    st.markdown("&nbsp;", unsafe_allow_html=True)
    grain = st.radio("Trend", ["Daily", "Weekly", "Monthly"], index=2, horizontal=True, key="ov_grain")
    g = {"Daily": "day", "Weekly": "week", "Monthly": "month"}[grain]
    ts = eng.timeseries("revenue", g)
    if g == "month" and len(ts) > 2 and eng.as_of != last_day_of_month(eng.as_of):
        ts = ts.iloc[:-1]   # hide the incomplete last month so the trend does not show a false drop
    C.show_fig(viz.line(ts, "date", "value", f"Revenue by {g}", "money", smooth=7 if g == "day" else None), key="ov_trend")
    dims = [d for d in ["category", "product", "region", "channel"] if eng.has(d)]
    tabs = st.tabs([f"By {DIM_LABELS[d].lower()}" for d in dims] + (["Sales vs margin"] if eng.has("cost") and eng.has("product") else []))
    for t, d in zip(tabs, dims):
        with t:
            df, _ = eng.breakdown("revenue", cur, by=d, limit=10)
            df[d] = df[d].fillna("(blank)")
            C.show_fig(viz.bar(df, d, "revenue", f"Revenue by {DIM_LABELS[d].lower()}, {cur.label}"), key=f"ov_bar_{d}")
    if eng.has("cost") and eng.has("product"):
        with tabs[-1]:
            q = ctx.quadrant("product", cur)
            C.show_fig(viz.scatter(q["table"], "revenue", "margin_pct", "product", "Which products sell a lot but earn little?", "flag", q["overall_margin"]), key="ov_quad")
            st.caption("Red = high sales but thin margin; green = low sales but rich margin (a candidate to promote).")
    cov = eng.cost_coverage(cur)
    if cov is not None and cov < 95:
        C.callout("warn", f"Only {cov:.0f}% of revenue has a cost, so profit and margin cover that part only.")
    with st.expander("Metric definitions"):
        for k in keys:
            st.markdown(f"**{METRICS[k].label}**: {METRICS[k].definition}")
