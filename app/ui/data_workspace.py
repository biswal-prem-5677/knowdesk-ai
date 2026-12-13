"""Upload, map columns, profile, and clean with an approval step and audit trail."""
from __future__ import annotations

from datetime import date

import pandas as pd
import streamlit as st

from insightflow import fmt
from insightflow.ingest import IngestError, load_file
from insightflow.schema import FIELDS, Mapping, detect_mapping
from insightflow.cleaning import CleaningSession

from . import common as C


def render() -> None:
    S = C.state()
    C.page_header("Step 1 of 3", "Data workspace", "Upload your sales export, confirm what each column means, and approve every fix before it is applied. Your original file is never changed.")
    if S.raw is None:
        _upload(S)
        return
    _mapping(S)
    if S.session is None:
        return
    _profile(S)
    _cleaning(S)
    _stock(S)
    _ready(S)


def _upload(S) -> None:
    c1, c2 = st.columns([3, 2], gap="large")
    with c1:
        st.subheader("Upload a file")
        f = st.file_uploader("Sales export (.csv, .tsv or .xlsx), one row per order line", type=["csv", "tsv", "txt", "xlsx"], key="uploader")
        if f is not None:
            try:
                df, notes = load_file(f, f.name)
            except IngestError as e:
                st.error(str(e))
                return
            C.reset_all()
            S = C.state()
            S.raw, S.filename, S.ingest_notes = df, f.name, notes
            S.file_sig = f"{f.name}-{f.size}"
            S.mapping = detect_mapping(df)
            S.business_name = f.name.rsplit(".", 1)[0].replace("_", " ").title()
            st.rerun()
        st.caption("You need at least a date column and either an amount, or quantity × unit price. Order IDs, customers, products, regions and costs unlock more analysis.")
    with c2:
        st.subheader("Or try the demo")
        st.caption("A synthetic online store (₹, 22 months, ~43,000 lines) with planted problems and causes, so you can see every feature work.")
        if st.button("Load demo: messy export", type="primary", key="demo_messy"):
            C.load_demo("messy")
            st.rerun()
        if st.button("Load demo: already clean", key="demo_clean"):
            C.load_demo("clean")
            st.rerun()


def _mapping(S) -> None:
    done = S.session is not None
    with st.expander(f"Step 1 · Confirm what each column means ({S.filename})", expanded=not done):
        for n in S.ingest_notes:
            st.caption(n)
        for n in S.mapping.notes:
            C.callout("warn", n)
        cols = ["(none)"] + list(S.raw.columns)
        grid = st.columns(3)
        chosen = {}
        for i, (canon, meta) in enumerate(FIELDS.items()):
            cur = S.mapping.fields.get(canon)
            with grid[i % 3]:
                sel = st.selectbox(meta["label"] + (" *" if canon in ("date", "revenue") else ""), cols,
                                   index=cols.index(cur) if cur in cols else 0, key=f"map_{canon}_{S.file_sig}")
            chosen[canon] = None if sel == "(none)" else sel
        mapping = Mapping(chosen, S.mapping.confidence, S.mapping.notes)
        problems = mapping.problems()
        for p in problems:
            st.error(p)
        st.caption("Preview of your file (first rows, exactly as uploaded)")
        C.show_df(S.raw.head(6))
        if st.button("Confirm columns and check my data", type="primary", disabled=bool(problems), key="confirm_map"):
            S.mapping = mapping
            S.session = CleaningSession(S.raw, mapping, today=date.today())
            C.rebuild_ctx(S)
            st.rerun()


def _profile(S) -> None:
    raw, now = S.ctx.profile("raw"), S.ctx.profile("current")
    st.subheader("Step 2 · What is in your file")
    s = raw.summary
    c = st.columns(5)
    c[0].metric("Rows", f"{s['rows']:,}", help="Order lines in the upload, before any cleaning.")
    c[1].metric("Dates", f"{s['date_min']:%b %Y} – {s['date_max']:%b %Y}" if s["date_min"] is not None else "–", help=f"{s['span_days']:,} days; {s['gap_days']:,} with no rows.")
    c[2].metric("Data health", f"{now.health['score']}/100", delta=f"{now.health['score'] - raw.health['score']:+d} since cleaning" if now.health["score"] != raw.health["score"] else f"as uploaded: {raw.health['score']}",
                help="100 minus penalty points across six checks. Open the breakdown below to see exactly how it is calculated.")
    c[3].metric("Duplicate rows", f"{s['duplicates']:,}")
    c[4].metric("Suspicious amounts", f"{s['suspicious_amounts']:,}", help="Unit price far from the product's normal price (likely slipped decimals).")
    with st.expander("How the health score is calculated (transparent)"):
        C.show_df(now.health["components"])
        st.caption("Each check loses up to its maximum points in proportion to how much of the data is affected. Nothing is hidden or weighted by a model.")
    if raw.issues:
        st.markdown("**Issues found in the uploaded file, and what they would do to your numbers**")
        d = pd.DataFrame(raw.issues)[["severity", "title", "rows", "impact", "fix"]]
        C.show_df(C.pretty(d, integer=["rows"], rename={"fix": "Proposed fix"}))
    with st.expander("Columns detected"):
        C.show_df(raw.columns)


def _cleaning(S) -> None:
    ses = S.session
    st.subheader("Step 3 · Approve fixes")
    st.caption("Tick what you want applied. Safe fixes are on by default; anything that removes rows is shown with examples first. Amounts are never filled in or guessed.")
    plan = ses.plan()
    chosen = []
    if not plan:
        C.callout("good", "No further fixes are proposed for this data.")
    for spec in plan:
        with st.container(border=True):
            a, b = st.columns([0.07, 0.93])
            on = a.checkbox("apply", value=bool(spec.default_on), key=f"act_{spec.id}_{len(ses.applied)}", label_visibility="collapsed")
            b.markdown(f"**{spec.title}** · {spec.affected:,} row{'s' if spec.affected != 1 else ''} · *{ {'safe': 'safe fix', 'review': 'needs your review', 'flag': 'marks only, changes nothing'}[spec.kind] }*")
            b.caption(spec.description)
            if spec.examples is not None and len(spec.examples):
                with b.expander("See examples"):
                    C.show_df(spec.examples.head(8))
        if on:
            chosen.append(spec.id)
    c1, c2, c3, _ = st.columns([1.2, 1, 1, 2])
    if plan and c1.button("Apply selected fixes", type="primary", key="apply_fixes", disabled=not chosen):
        ses.apply(chosen)
        C.rebuild_ctx(S)
        st.rerun()
    if c2.button("Undo last", key="undo_fix", disabled=not ses.applied):
        ses.undo()
        C.rebuild_ctx(S)
        st.rerun()
    if c3.button("Reset to original", key="reset_fixes", disabled=not ses.applied):
        ses.reset()
        C.rebuild_ctx(S)
        st.rerun()
    st.markdown("**Audit trail** (every change, with before/after row counts)")
    log = ses.log_df()
    C.show_df(C.pretty(log, integer=["rows_before", "rows_after", "rows_changed"], rename={"step": "Step", "title": "What was done", "rows_before": "Rows before", "rows_after": "Rows after", "rows_changed": "Rows affected", "detail": "Detail"}))
    d1, d2, _ = st.columns([1, 1, 2])
    d1.download_button("Download cleaned CSV", ses.canonical_frame().to_csv(index=False).encode("utf-8"), "cleaned_data.csv", "text/csv", key="dl_clean")
    d2.download_button("Download cleaning report", ses.report_markdown().encode("utf-8"), "cleaning_report.md", "text/markdown", key="dl_report")


def _stock(S) -> None:
    with st.expander("Optional · stock levels (for restock suggestions)"):
        st.caption("A CSV with columns: product, stock_on_hand, lead_time_days (days from ordering to arrival).")
        f = st.file_uploader("Stock sheet", type=["csv", "xlsx"], key="stock_up")
        if f is not None:
            try:
                df, _ = load_file(f, f.name)
                low = {c.lower().replace(" ", "_"): c for c in df.columns}
                need = [k for k in ("product", "stock_on_hand") if k not in low]
                if need:
                    st.error(f"Missing column(s): {', '.join(need)}.")
                else:
                    out = pd.DataFrame({"product": df[low["product"]].astype(str).str.strip(),
                                        "stock_on_hand": pd.to_numeric(df[low["stock_on_hand"]], errors="coerce").fillna(0),
                                        "lead_time_days": pd.to_numeric(df[low["lead_time_days"]], errors="coerce").fillna(7) if "lead_time_days" in low else 7})
                    S.stock = out
                    S.ctx.stock = out
                    S.ctx.cache = {k: v for k, v in S.ctx.cache.items() if not (isinstance(k, tuple) and k[0] == "restock")}
                    st.success(f"Loaded stock levels for {len(out)} products.")
            except IngestError as e:
                st.error(str(e))
        elif S.stock is not None:
            st.caption(f"Stock sheet loaded: {len(S.stock)} products.")


def _ready(S) -> None:
    e = S.ctx.engine
    C.callout("good", f"Dataset ready: {e.n_rows:,} rows from {e.min_date:%d %b %Y} to {e.as_of:%d %b %Y}. Everything else in InsightFlow now uses this cleaned data.")
    if st.button("Open the overview", type="primary", key="to_overview"):
        C.goto("Overview")
