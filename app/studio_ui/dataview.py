"""Data & history: every dataset is a repo. Steps are recorded, versions are never overwritten, and any version can be restored."""
from __future__ import annotations

import time

import pandas as pd
import streamlit as st

from insightflow.ingest import IngestError, load_file
from insightflow.platform.service import ConflictError, PlatformError
from insightflow.studio.prep import PrepError, apply_step, describe
from ui import common as C

from . import core

OPLABEL = {"rename": "Rename a column", "drop_columns": "Drop columns", "cast": "Change a column's type", "filter": "Keep only rows that match", "derive": "Create a calculated column",
           "dedupe": "Remove duplicate rows", "fill_missing": "Fill blank values", "trim_text": "Trim spaces in text", "sort": "Sort rows", "replace_values": "Replace values"}
CMPS = ["eq", "ne", "gt", "gte", "lt", "lte", "contains", "not_contains", "in", "not_in", "between", "is_null", "not_null"]


def _step_form(t) -> dict:
    cols = t.names
    op = st.selectbox("What do you want to do?", list(OPLABEL), format_func=OPLABEL.get, key="prep_op")
    k = lambda n: f"prep_{op}_{n}"  # noqa: E731
    if op == "rename":
        return {"op": op, "mapping": {st.selectbox("Column", cols, key=k("c")): st.text_input("New name", key=k("n"))}}
    if op == "drop_columns":
        return {"op": op, "columns": st.multiselect("Columns to drop", cols, key=k("c"))}
    if op == "cast":
        return {"op": op, "column": st.selectbox("Column", cols, key=k("c")), "to": st.selectbox("Convert to", ["number", "date", "text", "boolean"], key=k("t"))}
    if op == "filter":
        c = st.selectbox("Column", cols, key=k("c"))
        cmp_ = st.selectbox("Keep rows where the column…", CMPS, key=k("m"), format_func=lambda x: x.replace("_", " "))
        raw = st.text_input("Value (comma-separated for in / between)", key=k("v"))
        v = [x.strip() for x in raw.split(",")] if cmp_ in ("in", "not_in", "between") else raw.strip()
        if t.kind(c) == "number" and raw:
            try:
                v = [float(x) for x in v] if isinstance(v, list) else float(v)
            except ValueError:
                pass
        step = {"op": op, "column": c, "cmp": cmp_}
        if cmp_ not in ("is_null", "not_null"):
            step["value"] = v
        return step
    if op == "derive":
        st.caption('Use column names as they are; put names containing spaces in "double quotes". Example:  "unit price" * quantity')
        return {"op": op, "name": st.text_input("New column name", key=k("n")), "expr": st.text_input("Formula", key=k("e"))}
    if op == "dedupe":
        sub = st.multiselect("Compare only these columns (blank = whole row)", cols, key=k("s"))
        return {"op": op, **({"subset": sub} if sub else {})}
    if op == "fill_missing":
        m = st.selectbox("Fill with", ["mean", "median", "mode", "zero", "unknown", "value", "ffill", "bfill"], key=k("m"))
        return {"op": op, "column": st.selectbox("Column", cols, key=k("c")), "method": m, **({"value": st.text_input("Value", key=k("v"))} if m == "value" else {})}
    if op == "trim_text":
        sel = st.multiselect("Columns (blank = all text columns)", cols, key=k("c"))
        return {"op": op, **({"columns": sel} if sel else {})}
    if op == "sort":
        return {"op": op, "by": st.multiselect("Sort by", cols, key=k("b")), "desc": st.checkbox("Descending", key=k("d"))}
    c = st.selectbox("Column", cols, key=k("c"))
    return {"op": op, "column": c, "mapping": {st.text_input("Replace this value", key=k("f")): st.text_input("With", key=k("t"))}}


def render_data(p) -> None:
    S, pf = st.session_state, core.platform()
    t, ds = S["table"], S["ds"]
    C.page_header("Data & history", t.name, "Every change is saved as a version. Nothing is overwritten, and any earlier version can be restored.")
    if S.get("readonly"):
        C.callout("warn", "You are viewing an older version (read-only).")
        if st.button("Back to the latest version", key="to_latest"):
            core.load_dataset(p, ds)
            st.rerun()
    tabs = st.tabs(["Columns & steps", "Add a step", "Version history", "Upload new data", "Danger zone"])
    with tabs[0]:
        st.markdown(f"**{len(t.df):,} rows · {len(t.names)} columns** · source file: `{S['recipe']['source']['filename']}` · version `{S['commit'][:8]}`")
        C.show_df(t.describe())
        st.markdown("**Preparation steps applied to the original upload** (in order)")
        if S["prep_log"]:
            C.show_df(pd.DataFrame(S["prep_log"]).rename(columns={"step": "#", "what": "Step", "result": "Result", "rows_before": "Rows before", "rows_after": "Rows after"}))
        else:
            st.caption("None yet. The data is exactly as uploaded.")
        st.download_button("Download the current data (CSV)", t.df.to_csv(index=False).encode(), f"{t.name}.csv", "text/csv", key="dl_data")
    with tabs[1]:
        if not core.can_edit() or S.get("readonly"):
            st.info("You need editor access, and the latest version, to change the data.")
        else:
            step = _step_form(t)
            c1, c2 = st.columns(2)
            if c1.button("Preview the effect", key="prep_preview"):
                try:
                    df2, msg = apply_step(t.df, step)
                    st.success(f"{msg} Rows: {len(t.df):,} → {len(df2):,}.")
                    C.show_df(df2.head(8))
                except PrepError as e:
                    st.error(str(e))
            note = st.text_input("Version message", describe(step) if step.get("op") else "", key="prep_msg")
            if c2.button("Save as a new version", type="primary", key="prep_save"):
                try:
                    df2, _ = apply_step(t.df, step)
                    pf.append_steps(p, ds, [step], note or describe(step), expected_head=S["head"], rows=len(df2), cols=df2.shape[1])
                    core.load_dataset(p, ds)
                    st.rerun()
                except (PrepError, PlatformError) as e:
                    st.error(core.errmsg(e))
    with tabs[2]:
        hist = pf.history(p, ds)
        C.show_df(pd.DataFrame([{"Version": h["id"][:8], "When": time.strftime("%d %b %Y %H:%M", time.localtime(h["time"])), "By": h["author"], "What": h["message"], "Rows": h["rows"], "Columns": h["cols"]} for h in hist]))
        ids = [h["id"] for h in hist]
        lab = lambda i: next(f"{h['id'][:8]} · {h['message'][:60]}" for h in hist if h["id"] == i)  # noqa: E731
        sel = st.selectbox("Pick a version", ids, format_func=lab, key="hist_sel")
        a, b, c = st.columns(3)
        if a.button("View it (read-only)", key="hist_view"):
            core.load_dataset(p, ds, sel)
            st.rerun()
        if b.button("Restore it as the newest version", key="hist_restore", disabled=not core.can_edit() or bool(S.get("readonly"))):
            try:
                pf.revert(p, ds, sel, S["head"])
                core.load_dataset(p, ds)
                st.rerun()
            except ConflictError as e:
                st.error(str(e))
        other = c.selectbox("Compare with", ids, index=min(1, len(ids) - 1), format_func=lab, key="hist_other")
        if st.button("Show what changed", key="hist_diff") and sel != other:
            d = pf.diff(p, ds, other, sel)
            st.markdown("**Added:** " + (", ".join(describe(s) for s in d["steps_added"]) or "no new steps") + "  \n**Removed:** " + (", ".join(describe(s) for s in d["steps_removed"]) or "none")
                        + f"  \n**Source file changed:** {'yes' if d['source_changed'] else 'no'}")
    with tabs[3]:
        st.caption("Upload a newer export of the same data (for example this month's file). Your preparation steps are kept and re-applied.")
        f = st.file_uploader("New file (.csv, .tsv, .xlsx)", type=["csv", "tsv", "txt", "xlsx"], key="new_version")
        keep = st.checkbox("Keep my existing preparation steps", True, key="nv_keep")
        if f is not None and st.button("Save as a new version", key="nv_save", disabled=not core.can_edit() or bool(S.get("readonly"))):
            try:
                load_file(f.getvalue(), f.name)
                pf.add_source_version(p, ds, f.name, f.getvalue(), f"New data: {f.name}", S["head"], keep)
                core.load_dataset(p, ds)
                st.rerun()
            except (IngestError, PlatformError) as e:
                st.error(core.errmsg(e))
    with tabs[4]:
        if S.get("role") != "owner":
            st.info("Only workspace owners can delete a dataset.")
        else:
            st.warning("Deleting removes the data and its encryption key. It cannot be undone.")
            typed = st.text_input(f"Type the dataset name ({t.name}) to confirm", key="del_confirm")
            if st.button("Delete this dataset permanently", key="del_go", disabled=typed != t.name):
                pf.delete_dataset(p, ds)
                core.clear_dataset()
                S["_clear_ds"] = True
                st.rerun()
