"""InsightFlow: run with `streamlit run app/streamlit_app.py`."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "app")):
    if p not in sys.path:
        sys.path.insert(0, p)

import streamlit as st  # noqa: E402

from insightflow import fmt  # noqa: E402
from ui import ask, common as C, data_workspace, forecast, insights, overview, reports_view, whatif, why  # noqa: E402

st.set_page_config(page_title="InsightFlow", page_icon="📈", layout="wide", initial_sidebar_state="expanded")
C.inject_css()
if "_goto" in st.session_state:
    st.session_state["page"] = st.session_state.pop("_goto")
st.session_state.setdefault("page", "Data workspace")
S = C.state()

RENDER = {"Data workspace": data_workspace.render, "Overview": overview.render, "Why it changed": why.render, "Ask your data": ask.render,
          "Forecast lab": forecast.render, "Insights": insights.render, "What-if": whatif.render, "Reports": reports_view.render}

with st.sidebar:
    st.markdown("<p class='if-brand'>InsightFlow</p><p class='if-tag'>Business intelligence you can verify</p>", unsafe_allow_html=True)
    if S.ctx is not None:
        e = S.ctx.engine
        prof = S.ctx.profile("current")
        st.markdown(f"<div class='if-card'><b>{S.business_name}</b><br><span style='color:#5B6675;font-size:.82rem'>{e.n_rows:,} rows · "
                    f"{e.min_date:%d %b %Y} – {e.as_of:%d %b %Y}" + (f"<br>Data health {prof.health['score']}/100" if prof else "") + "</span></div>", unsafe_allow_html=True)
    st.radio("Go to", C.PAGES, key="page", label_visibility="collapsed")
    with st.expander("Answer engine & privacy"):
        st.session_state["_provider_cfg"] = C.provider_from_sidebar()
        st.caption("Built-in mode: nothing leaves your device. With an AI model, only aggregated results are sent (never raw rows), "
                   "customer IDs are masked, and every number in the reply is checked against the computed results.")
    if S.ctx is not None and st.button("Start over", key="reset_all"):
        C.reset_all()
        st.rerun()

RENDER[st.session_state["page"]]()
