"""Explore: the live chart, the advisor, and full customisation (more knobs than most BI tools expose)."""
from __future__ import annotations

import streamlit as st

from insightflow.studio import compile as cp
from insightflow.studio import palettes as P
from insightflow.studio import render as rd
from insightflow.studio.advisor import advise
from insightflow.studio.spec import AGGS, CHART_TYPES, GRAINS, NUMBER_FORMATS, OPS, ChartSpec, Filter, Measure, validate
from ui import common as C

from . import chat as chatmod
from . import core

TRI = {"auto": None, "on": True, "off": False}


def _idx(opts, v, default=0):
    return opts.index(v) if v in opts else default


def _value(t, field: str, op: str, raw: str):
    if op in ("is_null", "not_null"):
        return None
    parts = [x.strip() for x in raw.split(",")] if op in ("in", "not_in", "between") else raw.strip()
    conv = (lambda v: float(v)) if t.kind(field) == "number" else (lambda v: v)
    try:
        return [conv(x) for x in parts] if isinstance(parts, list) else conv(parts)
    except ValueError:
        return parts


def customise(t, cur: ChartSpec) -> ChartSpec | None:
    cols, none = t.names, "(none)"
    meas_opts = ["(count of rows)"] + cols
    with st.form("custom_form"):
        a, b, c = st.columns(3)
        ctype = a.selectbox("Chart type", list(CHART_TYPES), index=_idx(list(CHART_TYPES), cur.type), format_func=lambda k: f"{k.replace('_', ' ')}: {CHART_TYPES[k]}")
        x = b.selectbox("X / category", [none] + cols, index=_idx([none] + cols, cur.x))
        color = c.selectbox("Colour / split by", [none] + cols, index=_idx([none] + cols, cur.color))
        d, e, f = st.columns(3)
        m0 = cur.y[0] if cur.y else Measure(None, "count")
        y1 = d.selectbox("Measure", meas_opts, index=_idx(meas_opts, m0.field or "(count of rows)"))
        a1 = e.selectbox("Aggregation", AGGS, index=_idx(AGGS, m0.agg))
        x2 = f.selectbox("Second category (heatmap, flow, treemap)", [none] + cols, index=_idx([none] + cols, cur.x2))
        g, h, i = st.columns(3)
        m1 = cur.y[1] if len(cur.y) > 1 else Measure(None, "sum")
        y2 = g.selectbox("Second measure (optional)", [none] + cols, index=_idx([none] + cols, m1.field if len(cur.y) > 1 else None))
        grain = h.selectbox("Date grouping", ["auto"] + GRAINS, index=_idx(["auto"] + GRAINS, cur.time_grain))
        sort = i.selectbox("Sort", ["auto", "none", "y_desc", "y_asc", "x_asc", "x_desc"], index=_idx(["auto", "none", "y_desc", "y_asc", "x_asc", "x_desc"], cur.sort))
        j, k, l = st.columns(3)
        topn = j.number_input("Top N (0 = all)", 0, 500, cur.top_n or 0)
        other = k.checkbox("Group the rest as 'Other'", cur.other_bucket)
        stack = l.selectbox("Stacking", ["none", "stacked", "percent"], index=_idx(["none", "stacked", "percent"], cur.stack))
        m, n, o = st.columns(3)
        pal = m.selectbox("Palette", list(P.PALETTES), index=_idx(list(P.PALETTES), cur.palette))
        theme = n.selectbox("Theme", list(P.THEMES), index=_idx(list(P.THEMES), cur.theme))
        nf = o.selectbox("Number format", NUMBER_FORMATS, index=_idx(NUMBER_FORMATS, cur.number_format))
        q, r = st.columns(2)
        title = q.text_input("Title (blank = automatic)", cur.title or "")
        subtitle = r.text_input("Subtitle", cur.subtitle or "")
        s, u, v, w = st.columns(4)
        labels = s.selectbox("Data labels", list(TRI), index=_idx(list(TRI.values()), cur.show_labels))
        legend = u.selectbox("Legend", list(TRI), index=_idx(list(TRI.values()), cur.show_legend))
        orient = v.selectbox("Orientation", ["auto", "v", "h"], index=_idx(["auto", "v", "h"], cur.orientation))
        trend = w.checkbox("Trend line", cur.trendline)
        w2, w3, w4, w5 = st.columns(4)
        smooth = w2.checkbox("Smooth lines", cur.smooth)
        logy = w3.checkbox("Log scale", cur.log_y)
        target = w4.number_input("Target line (0 = none)", value=float(cur.target or 0.0))
        bins = w5.number_input("Histogram bins (0 = auto)", 0, 200, cur.bins or 0)
        st.markdown("**Filters** (up to three)")
        old = (cur.filters + [Filter("", "eq", "")] * 3)[:3]
        frows = []
        for n_ in range(3):
            c1, c2, c3 = st.columns([2, 1, 2])
            ff = c1.selectbox(f"Column {n_ + 1}", [none] + cols, index=_idx([none] + cols, old[n_].field), key=f"ff{n_}")
            fo = c2.selectbox("Operator", OPS, index=_idx(OPS, old[n_].op), key=f"fo{n_}")
            raw = ", ".join(map(str, old[n_].value)) if isinstance(old[n_].value, list) else ("" if old[n_].value is None else str(old[n_].value))
            fv = c3.text_input("Value (comma-separated for in / between)", raw, key=f"fv{n_}")
            frows.append((ff, fo, fv))
        ok = st.form_submit_button("Apply to chart", type="primary")
    if not ok:
        return None
    spec = ChartSpec(type=ctype, x=None if x == none else x, color=None if color == none else color, x2=None if x2 == none else x2, detail=cur.detail, x_agg=cur.x_agg, size=cur.size,
                     y=[Measure(None if y1 == "(count of rows)" else y1, a1)] + ([Measure(y2, a1)] if y2 != none else []), time_grain=None if grain == "auto" else grain,
                     filters=[Filter(ff, fo, _value(t, ff, fo, fv)) for ff, fo, fv in frows if ff != none], sort=sort, top_n=int(topn) or None, other_bucket=other, stack=stack, orientation=orient,
                     title=title or None, subtitle=subtitle or None, palette=pal, theme=theme, number_format=nf, show_labels=TRI[labels], show_legend=TRI[legend], smooth=smooth, trendline=trend,
                     log_y=logy, bins=int(bins) or None, highlight=cur.highlight, target=target or None)
    probs = validate(spec, t)
    if probs:
        st.error(" ".join(probs))
        return None
    return spec


def render_explore(p) -> None:
    t, S = st.session_state["table"], st.session_state
    C.page_header("Explore", t.name, f"{len(t.df):,} rows · {len(t.names)} columns. Ask in the chat on the right, or customise below.")
    if S.get("readonly"):
        C.callout("warn", "You are viewing an older version (read-only). Open Data & history to restore it or go back to the latest.")
    spec = S.get("spec")
    if spec is None:
        st.markdown("**Start here**")
        mes, dims, dates = t.measures, t.dimensions, t.dates
        starters = []
        if mes and dims:
            starters.append(f"{mes[0]} by {dims[0]}")
        if mes and dates:
            starters.append(f"monthly {mes[0]}")
        if len(mes) >= 2:
            starters.append(f"{mes[0]} vs {mes[1]}")
        starters.append("what stands out in my data?")
        for i, sttr in enumerate(starters[:4]):
            if st.button(sttr, key=f"start_{i}"):
                S["_ask"] = sttr
                st.rerun()
        with st.expander("Column overview"):
            C.show_df(t.describe())
        return
    try:
        res = cp.run(spec, t)
        fig = rd.render(spec, res)
    except Exception as e:  # noqa: BLE001
        st.error(f"That chart could not be drawn ({type(e).__name__}). Try changing the settings below.")
        return
    C.show_fig(fig, key="explore_chart")
    for n in res.notes:
        st.caption("ℹ " + n)
    tools = st.columns([1, 1, 1, 1, 1])
    if tools[0].button("Undo", key="undo_chart", disabled=not S.get("spec_hist")):
        S["spec"] = S["spec_hist"].pop()
        st.rerun()
    if tools[1].button("Add to dashboard", key="to_dash_btn"):
        S["to_dash"] = spec.to_dict()
        C.goto("Dashboards")
    tools[2].download_button("Chart (HTML)", fig.to_html(full_html=True, include_plotlyjs=True).encode(), "chart.html", "text/html", key="dl_chart")
    tools[3].download_button("Data (CSV)", res.data.to_csv(index=False).encode(), "chart_data.csv", "text/csv", key="dl_chartdata")
    if tools[4].button("Clear chart", key="clear_chart"):
        S["spec"] = None
        st.rerun()
    adv = advise(spec, res, t)
    if adv:
        st.markdown("**A better way, or something missing**")
        for k, a in enumerate(adv):
            with st.container(border=True):
                st.markdown(f"**{a.title}**  \n{a.why}")
                if a.patch and st.button("Apply this", key=f"adv_main_{k}"):
                    chatmod.push_spec(spec.copy(**a.patch))
                    st.rerun()
    with st.expander("Customise everything"):
        new = customise(t, spec)
        if new is not None:
            chatmod.push_spec(new)
            st.rerun()
    with st.expander("Data behind this chart, and the SQL that produced it"):
        C.show_df(res.data.head(200))
        st.code(res.sql, language="sql")
        st.caption("Values are passed as parameters, never pasted into the SQL, and the connection is read-only.")
