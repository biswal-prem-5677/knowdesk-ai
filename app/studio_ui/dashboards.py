"""Dashboards: saved, versioned, shareable tile grids with dashboard-wide filters. Saved inside the dataset repo (encrypted)."""
from __future__ import annotations

import uuid

import streamlit as st

from insightflow.platform.service import ConflictError
from insightflow.studio import compile as cp
from insightflow.studio import deck
from insightflow.studio import render as rd
from insightflow.studio.spec import ChartSpec, Filter
from ui import common as C

from . import core

EMPTY = {"v": 1, "tiles": [], "columns": 2, "filters": []}


def render_dashboards(p) -> None:
    S, pf = st.session_state, core.platform()
    t, ds = S["table"], S["ds"]
    C.page_header("Dashboards", "Build and share views of this dataset", "Charts you make in Explore can be pinned here. Dashboards are saved with the dataset, versioned, and encrypted like the data.")
    dl = pf.list_dashboards(p, ds)
    top1, top2 = st.columns([2, 2])
    with top2:
        nm = st.text_input("New dashboard name", key="new_dash_name")
        if st.button("Create dashboard", key="new_dash", disabled=not (core.can_edit() and nm.strip())):
            r = pf.save_dashboard(p, ds, nm.strip(), EMPTY)
            S["dash_id"], S["dash"] = r["id"], None
            st.rerun()
    if not dl:
        st.info("No dashboards yet. Create one on the right, then pin charts from Explore.")
        return
    ids = [d["id"] for d in dl]
    cur_id = S.get("dash_id") if S.get("dash_id") in ids else ids[0]
    pick = top1.selectbox("Dashboard", ids, index=ids.index(cur_id), format_func=lambda i: next(d["name"] for d in dl if d["id"] == i), key="dash_pick")
    if S.get("dash") is None or S["dash"]["id"] != pick:
        S["dash"], S["dash_id"] = pf.load_dashboard(p, ds, pick), pick
    d = S["dash"]
    spec = d["spec"]
    if S.get("to_dash"):
        with st.container(border=True):
            st.markdown("**Add the chart you just made to this dashboard**")
            title = st.text_input("Tile title", "New chart", key="tile_title")
            if st.button("Add tile", type="primary", key="tile_add", disabled=not core.can_edit()):
                spec["tiles"].append({"id": uuid.uuid4().hex[:8], "title": title, "spec": S.pop("to_dash")})
                try:
                    r = pf.save_dashboard(p, ds, d["name"], spec, d["id"], d["version"])
                    d["version"] = r["version"]
                except ConflictError as e:
                    st.error(str(e))
                st.rerun()
    c1, c2, c3 = st.columns([1, 2, 1])
    spec["columns"] = c1.selectbox("Columns", [1, 2, 3], index=spec.get("columns", 2) - 1, key="dash_cols")
    dims = t.dimensions
    gf = spec.get("filters", [])
    fcol = c2.selectbox("Dashboard filter (applies to every tile)", ["(none)"] + dims, index=(["(none)"] + dims).index(gf[0]["field"]) if gf and gf[0]["field"] in dims else 0, key="dash_fcol")
    if fcol != "(none)":
        vals = t.values(fcol, 100)
        chosen = c2.multiselect("Show only", vals, default=[v for v in (gf[0]["value"] if gf and isinstance(gf[0]["value"], list) else []) if v in vals], key="dash_fvals")
        spec["filters"] = [{"field": fcol, "op": "in", "value": chosen}] if chosen else []
    else:
        spec["filters"] = []
    if c3.button("Save dashboard", type="primary", key="dash_save", disabled=not core.can_edit()):
        try:
            r = pf.save_dashboard(p, ds, d["name"], spec, d["id"], d["version"])
            d["version"] = r["version"]
            st.success(f"Saved (version {r['version']}).")
        except ConflictError as e:
            st.error(str(e))
            if st.button("Reload latest", key="dash_reload"):
                S["dash"] = None
                st.rerun()
    tiles, glob = spec["tiles"], [Filter(**f) for f in spec.get("filters", [])]
    if not tiles:
        st.caption("This dashboard is empty. Make a chart in Explore and choose 'Add to dashboard'.")
    n = spec["columns"]
    for r0 in range(0, len(tiles), n):
        cols = st.columns(n)
        for j, tile in enumerate(tiles[r0:r0 + n]):
            i = r0 + j
            with cols[j]:
                with st.container(border=True):
                    sp = ChartSpec.from_dict(tile["spec"])
                    run_spec = sp.copy(filters=[*[f.__dict__ for f in sp.filters], *[f.__dict__ for f in glob]]) if glob else sp
                    try:
                        fig = rd.render(run_spec, cp.run(run_spec, t))
                        fig.update_layout(height=330)
                        C.show_fig(fig, key=f"tile_{tile['id']}")
                    except Exception as e:  # noqa: BLE001
                        st.error(f"Tile could not be drawn ({type(e).__name__}).")
                    tile["title"] = st.text_input("Title", tile["title"], key=f"tt_{tile['id']}", label_visibility="collapsed")
                    b = st.columns(4)
                    if b[0].button("↑", key=f"up_{tile['id']}", disabled=i == 0):
                        tiles[i - 1], tiles[i] = tiles[i], tiles[i - 1]
                        st.rerun()
                    if b[1].button("↓", key=f"dn_{tile['id']}", disabled=i == len(tiles) - 1):
                        tiles[i + 1], tiles[i] = tiles[i], tiles[i + 1]
                        st.rerun()
                    if b[2].button("Edit", key=f"ed_{tile['id']}"):
                        S["spec"] = sp
                        C.goto("Explore")
                    if b[3].button("✕", key=f"rm_{tile['id']}"):
                        tiles.pop(i)
                        st.rerun()
    if tiles:
        if st.button("Prepare interactive HTML export", key="dash_export"):
            slides = [{"kind": "title", "title": d["name"], "subtitle": t.name}] + [
                {"kind": "chart", "title": x["title"], "spec": ChartSpec.from_dict(x["spec"]).copy(filters=[*x["spec"].get("filters", []), *[f.__dict__ for f in glob]]).to_dict()} for x in tiles]
            S["html"] = deck.build_html(d["name"], slides, t).encode()
        if S.get("html"):
            st.download_button("Download dashboard (self-contained HTML)", S["html"], f"{d['name']}.html", "text/html", key="dl_dash")
