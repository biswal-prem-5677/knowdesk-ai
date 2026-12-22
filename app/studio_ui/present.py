"""Presentation builder: an editable story from insights or a dashboard, exported as native PowerPoint or an interactive HTML deck."""
from __future__ import annotations

import uuid

import streamlit as st

from insightflow.studio import deck
from insightflow.studio import palettes as P
from insightflow.studio.spec import ChartSpec
from ui import common as C

from . import core


def _outline(p, source: str, title: str) -> list[dict]:
    S, t, pf = st.session_state, st.session_state["table"], core.platform()
    if source.startswith("A saved"):
        dl = pf.list_dashboards(p, S["ds"])
        if not dl:
            slides = deck.autodeck(t, title, S["brain"].insights())
        else:
            d = pf.load_dashboard(p, S["ds"], dl[0]["id"])
            slides = [{"kind": "title", "title": title, "subtitle": t.name}] + [{"kind": "chart", "title": x["title"], "spec": x["spec"]} for x in d["spec"]["tiles"]]
    else:
        extra = [("Current chart", S["spec"])] if S.get("spec") is not None else []
        slides = deck.autodeck(t, title, S["brain"].insights(), extra)
    for s in slides:
        s["uid"] = uuid.uuid4().hex[:6]
    return slides


def render_present(p) -> None:
    S, t = st.session_state, st.session_state["table"]
    C.page_header("Present", "Turn findings into a presentation", "PowerPoint exports contain real, editable PowerPoint charts. The HTML export is one self-contained interactive file with no external requests.")
    c1, c2 = st.columns([2, 2])
    title = c1.text_input("Presentation title", f"{t.name}: what the data says", key="deck_title")
    source = c2.radio("Build it from", ["Insights and key charts", "A saved dashboard"], horizontal=True, key="deck_src")
    if st.button("Generate outline", type="primary", key="deck_gen"):
        S["deck"], S["pptx"], S["html"] = _outline(p, source, title), None, None
    slides = S.get("deck")
    if not slides:
        st.caption("Generate an outline, then edit titles and bullets, reorder or remove slides, and export.")
        return
    keep: list[dict] = []
    for i, s in enumerate(slides):
        u = s.setdefault("uid", uuid.uuid4().hex[:6])
        with st.container(border=True):
            a, b, c = st.columns([0.08, 0.72, 0.2])
            inc = a.checkbox("Include", True, key=f"inc_{u}", label_visibility="collapsed")
            s["title"] = b.text_input("Slide title", s["title"], key=f"st_{u}", label_visibility="collapsed")
            if c.button("↑", key=f"su_{u}", disabled=i == 0):
                slides[i - 1], slides[i] = slides[i], slides[i - 1]
                st.rerun()
            if c.button("↓", key=f"sd_{u}", disabled=i == len(slides) - 1):
                slides[i + 1], slides[i] = slides[i], slides[i + 1]
                st.rerun()
            if s["kind"] in ("text", "insights"):
                s["bullets"] = [x for x in st.text_area("Bullets (one per line)", "\n".join(s.get("bullets", [])), key=f"bl_{u}", height=110).split("\n") if x.strip()]
            elif s["kind"] == "chart":
                st.caption(f"Chart: {ChartSpec.from_dict(s['spec']).type.replace('_', ' ')}")
                extra = st.text_input("Your takeaway (optional, replaces the automatic one)", "", key=f"tk_{u}")
                if extra:
                    s["bullets"] = [extra]
        if inc:
            keep.append(s)
    d1, d2, d3 = st.columns(3)
    pal = d1.selectbox("Palette", list(P.PALETTES), key="deck_pal")
    th = d2.selectbox("Theme", ["cream", "light", "dark", "print"], key="deck_theme")
    if d3.button("Build files", type="primary", key="deck_build"):
        with st.spinner("Building…"):
            S["pptx"] = deck.build_pptx(title, keep, t, pal, th)
            S["html"] = deck.build_html(title, keep, t).encode()
    if S.get("pptx"):
        e1, e2 = st.columns(2)
        e1.download_button("Download PowerPoint (.pptx)", S["pptx"], f"{title[:40]}.pptx", "application/vnd.openxmlformats-officedocument.presentationml.presentation", key="dl_pptx")
        e2.download_button("Download interactive HTML deck", S["html"], f"{title[:40]}.html", "text/html", key="dl_deckhtml")
