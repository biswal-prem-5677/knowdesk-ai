"""InsightFlow Studio: secure multi-user analytics. Run with:  streamlit run app/studio.py"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "app")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import streamlit as st  # noqa: E402

from insightflow.demo_data import make_demo  # noqa: E402
from insightflow.ingest import IngestError, load_file  # noqa: E402
from insightflow.platform.service import PlatformError  # noqa: E402
from studio_ui import auth, chat, core, dashboards, dataview, explore, present, team  # noqa: E402
from ui import common as C  # noqa: E402

st.set_page_config(page_title="InsightFlow Studio", page_icon="📊", layout="wide", initial_sidebar_state="expanded")
C.inject_css()
S = st.session_state
p = core.user()
if p is None:
    auth.render_auth()
    st.stop()
pf = core.platform()
if "_goto" in S:
    S["page"] = S.pop("_goto")
if "_set_ws" in S:            # widget state may only be set BEFORE the widget is drawn, so these are applied at the top of the next run
    S["ws_pick"] = S.pop("_set_ws")
if "_set_ds" in S:
    S["ds_pick"] = S.pop("_set_ds")
if S.pop("_clear_ds", False):
    S.pop("ds_pick", None)
S.setdefault("page", "Explore")
PAGES = ["Explore", "Data & history", "Dashboards", "Present", "Team & security"]

with st.sidebar:
    st.markdown("<p class='if-brand'>InsightFlow Studio</p>", unsafe_allow_html=True)
    st.caption(f"Signed in as {p.name}")
    wss = pf.list_workspaces(p)
    if wss:
        ids = [w["id"] for w in wss]
        pick = st.selectbox("Workspace", ids, index=ids.index(S["ws"]) if S.get("ws") in ids else 0, format_func=lambda i: next(f"{w['name']} ({w['role']})" for w in wss if w["id"] == i), key="ws_pick")
        if S.get("ws") != pick:
            S["ws"] = pick
            core.clear_dataset()
        S["role"] = core.role(p, pick)
        dss = pf.list_datasets(p, pick)
        if dss:
            dids = [d["id"] for d in dss]
            dpick = st.selectbox("Dataset", dids, index=dids.index(S["ds"]) if S.get("ds") in dids else 0, format_func=lambda i: next(d["name"] for d in dss if d["id"] == i), key="ds_pick")
            if S.get("ds") != dpick or "table" not in S:
                try:
                    core.load_dataset(p, dpick)
                except Exception as e:  # noqa: BLE001
                    st.error(core.errmsg(e))
        if S["role"] != "viewer":
            with st.expander("New dataset"):
                f = st.file_uploader("CSV, TSV or Excel file", type=["csv", "tsv", "txt", "xlsx"], key="up_file")
                nm = st.text_input("Dataset name", f.name.rsplit(".", 1)[0] if f else "", key="up_name")
                if f is not None and st.button("Create dataset", key="up_go"):
                    try:
                        load_file(f.getvalue(), f.name)
                        r = pf.create_dataset(p, pick, nm or f.name, f.name, f.getvalue())
                        core.load_dataset(p, r["id"])
                        S["_set_ds"] = r["id"]
                        st.rerun()
                    except (IngestError, PlatformError) as e:
                        st.error(core.errmsg(e))
                if st.button("Load a synthetic sample store", key="load_sample"):
                    r = pf.create_dataset(p, pick, "Sample store (synthetic)", "sample_store.csv", make_demo().clean.to_csv(index=False).encode())
                    core.load_dataset(p, r["id"])
                    S["_set_ds"] = r["id"]
                    st.rerun()
        if "table" in S:
            st.radio("Go to", PAGES, key="page", label_visibility="collapsed")
    with st.expander("Join a workspace with an invite code"):
        code = st.text_input("Invite code", key="join_code")
        if st.button("Join", key="join_go") and code:
            try:
                S["_set_ws"] = S["ws"] = pf.accept_invite(p, code.strip())
                st.rerun()
            except PlatformError as e:
                st.error(str(e))
    if st.button("Sign out", key="logout"):
        pf.logout(p)
        for k in list(S.keys()):
            del S[k]
        st.rerun()

if not wss:
    C.page_header("Welcome", "Create your first workspace", "A workspace holds datasets and the people who can see them.")
    nm = st.text_input("Workspace name", key="new_ws")
    if st.button("Create workspace", type="primary", key="new_ws_go", disabled=not nm.strip()):
        S["ws"] = pf.create_workspace(p, nm.strip())
        st.rerun()
    st.stop()
if "table" not in S:
    C.page_header("Add data", "Bring in your first dataset", "Every dataset is stored encrypted, and every change becomes a version you can return to.")
    if S.get("role") == "viewer":
        st.info("This workspace has no datasets yet, and you have view-only access.")
    else:
        st.write("Use **New dataset** in the sidebar to upload a file, or load a synthetic sample to explore the product.")
        if st.button("Load a synthetic sample store", type="primary", key="load_sample_main"):
            r = pf.create_dataset(p, S["ws"], "Sample store (synthetic)", "sample_store.csv", make_demo().clean.to_csv(index=False).encode())
            core.load_dataset(p, r["id"])
            S["_set_ds"] = r["id"]
            st.rerun()
    if S.get("page") == "Team & security":
        team.render_team(p)
    st.stop()

main, side = st.columns([3.3, 1.6], gap="large")
with side:
    chat.render_chat(p)
with main:
    {"Explore": explore.render_explore, "Data & history": dataview.render_data, "Dashboards": dashboards.render_dashboards, "Present": present.render_present,
     "Team & security": team.render_team}[S["page"]](p)
