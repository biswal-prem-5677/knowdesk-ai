"""Shared state, styling and display helpers for the Streamlit app."""
from __future__ import annotations

import html
import os
from dataclasses import dataclass, field
from datetime import date

import pandas as pd
import streamlit as st

from insightflow import fmt
from insightflow.ask.llm import AnthropicProvider, LLMError, OpenAICompatProvider
from insightflow.ask.agent import Agent
from insightflow.cleaning import CleaningSession
from insightflow.config import DEFAULT_ANTHROPIC_MODEL, DEFAULT_OPENAI_COMPAT_MODEL, DEFAULT_OPENAI_COMPAT_URL
from insightflow.context import AnalysisContext
from insightflow.demo_data import make_demo
from insightflow.engine import Engine
from insightflow.periods import Period, previous_period
from insightflow.schema import Mapping, detect_mapping

PAGES = ["Data workspace", "Overview", "Why it changed", "Ask your data", "Forecast lab", "Insights", "What-if", "Reports"]

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,500;9..144,600&family=IBM+Plex+Sans:wght@400;500;600&display=swap');
html, body, .stApp, [class*="css"] { font-family: 'IBM Plex Sans', 'Segoe UI', system-ui, sans-serif; }
h1, h2, h3 { font-family: 'Fraunces', Georgia, serif !important; font-weight: 600 !important; letter-spacing: -0.01em; color: #1B2430; }
.stApp { background: #F7F5F0; }
.block-container { padding-top: 2rem; max-width: 1280px; }
[data-testid="stSidebar"] { background: #EFEBE2; border-right: 1px solid #E1DACA; }
[data-testid="stMetric"] { background: #FFFFFF; border: 1px solid #E4DFD3; border-radius: 12px; padding: 14px 16px; }
[data-testid="stMetricValue"] { font-family: 'Fraunces', Georgia, serif; font-size: 1.65rem; }
[data-testid="stMetricLabel"] p { color: #5B6675; font-size: .82rem; }
.if-kicker { text-transform: uppercase; letter-spacing: .14em; font-size: .72rem; color: #0B6E6E; font-weight: 600; margin-bottom: -.4rem; }
.if-brand { font-family: 'Fraunces', Georgia, serif; font-size: 1.5rem; font-weight: 600; color: #1B2430; margin: 0; }
.if-tag { color: #5B6675; font-size: .8rem; margin-top: -.2rem; }
.if-callout { border-left: 4px solid #0B6E6E; background: #FFFFFF; padding: .75rem 1rem; border-radius: 0 10px 10px 0; margin: .4rem 0 .8rem 0; color: #1B2430; }
.if-callout.warn { border-color: #B7791F; } .if-callout.bad { border-color: #B42318; } .if-callout.good { border-color: #15803D; }
.if-card { background: #FFFFFF; border: 1px solid #E4DFD3; border-radius: 12px; padding: 14px 18px; margin-bottom: 10px; }
.if-pill { display: inline-block; padding: 1px 9px; border-radius: 99px; font-size: .72rem; font-weight: 600; background: #E7F1F0; color: #0B6E6E; }
.if-pill.High { background: #E3F2E8; color: #15803D; } .if-pill.Medium { background: #FBF0D9; color: #8A5A00; } .if-pill.Low { background: #FBE4E1; color: #B42318; }
"""


@dataclass
class AppState:
    raw: pd.DataFrame | None = None
    filename: str = ""
    file_sig: str = ""
    ingest_notes: list = field(default_factory=list)
    mapping: Mapping | None = None
    session: CleaningSession | None = None
    ctx: AnalysisContext | None = None
    stock: pd.DataFrame | None = None
    business_name: str = "Your business"
    chat: list = field(default_factory=list)
    agent: Agent | None = None
    provider_cfg: tuple | None = None
    outputs: dict = field(default_factory=dict)


def state() -> AppState:
    if "app" not in st.session_state:
        st.session_state["app"] = AppState()
    return st.session_state["app"]


def inject_css() -> None:
    st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)


@st.cache_data(show_spinner="Generating the synthetic demo business…")
def demo_bundle():
    return make_demo()


def reset_all() -> None:
    S = state()
    if S.ctx is not None:
        S.ctx.engine.close()
    for k in list(st.session_state.keys()):
        if k not in ("page",):
            del st.session_state[k]


def rebuild_ctx(S: AppState) -> None:
    if S.ctx is not None:
        S.ctx.engine.close()
    S.ctx = AnalysisContext(Engine(S.session.canonical_frame()), S.session, S.business_name, S.stock)
    S.agent, S.outputs = None, {}


def load_demo(kind: str) -> None:
    S = state()
    reset_all()
    S = state()
    b = demo_bundle()
    S.raw = (b.messy if kind == "messy" else b.clean).copy()
    S.filename = f"demo_orders_{kind}.csv"
    S.file_sig = f"demo-{kind}"
    S.mapping = detect_mapping(S.raw)
    S.stock = b.stock.copy()
    S.business_name = "Demo Store (synthetic data)"


def goto(page: str) -> None:
    st.session_state["_goto"] = page
    st.rerun()


# ------------------------------------------------------------------------------------------ display helpers
def page_header(kicker: str, title: str, sub: str | None = None) -> None:
    st.markdown(f"<div class='if-kicker'>{html.escape(kicker)}</div>", unsafe_allow_html=True)
    st.title(title)
    if sub:
        st.caption(sub)


def callout(kind: str, text: str) -> None:
    st.markdown(f"<div class='if-callout {kind}'>{html.escape(text)}</div>", unsafe_allow_html=True)


def show_fig(fig, key: str | None = None) -> None:
    try:
        st.plotly_chart(fig, width="stretch", key=key)
    except TypeError:  # older Streamlit
        st.plotly_chart(fig, use_container_width=True, key=key)


def show_df(df: pd.DataFrame, **kw) -> None:
    try:
        st.dataframe(df, width="stretch", hide_index=True, **kw)
    except TypeError:
        st.dataframe(df, use_container_width=True, hide_index=True, **kw)


def pretty(df: pd.DataFrame, money=(), pct=(), integer=(), pts=(), dates=(), decimals=(), rename: dict | None = None) -> pd.DataFrame:
    d = df.copy()
    for c in money:
        if c in d:
            d[c] = d[c].map(fmt.money)
    for c in pct:
        if c in d:
            d[c] = d[c].map(lambda v: fmt.pct(v, 1))
    for c in pts:
        if c in d:
            d[c] = d[c].map(lambda v: "–" if pd.isna(v) else f"{v:+.1f} pts")
    for c in integer:
        if c in d:
            d[c] = d[c].map(lambda v: fmt.number(v, 0))
    for c in decimals:
        if c in d:
            d[c] = d[c].map(lambda v: fmt.number(v, 1))
    for c in dates:
        if c in d:
            d[c] = pd.to_datetime(d[c]).dt.strftime("%d %b %Y")
    return d.rename(columns={c: (rename or {}).get(c, str(c).replace("_", " ").capitalize()) for c in d.columns})


def need_data(page: str) -> bool:
    S = state()
    if S.ctx is None:
        callout("warn", "Load your data first in the Data workspace, or try the built-in demo business.")
        if st.button("Go to Data workspace", key=f"goto_data_{page}"):
            goto("Data workspace")
        return False
    return True


def pick_period(ctx: AnalysisContext, key: str, default: str = "Latest month") -> tuple[Period, Period | None]:
    eng, lm = ctx.engine, ctx.last_month()
    opts = ["Latest month", "Last 3 months", "Year to date", "All time", "Custom"]
    choice = st.radio("Period", opts, horizontal=True, key=f"{key}_period", index=opts.index(default))
    if choice == "Latest month":
        cur = lm
    elif choice == "Last 3 months":
        y, m = lm.start.year, lm.start.month - 2
        if m < 1:
            y, m = y - 1, m + 12
        cur = Period(date(y, m, 1), lm.end, "last 3 months", "range")
    elif choice == "Year to date":
        cur = Period(date(eng.as_of.year, 1, 1), eng.as_of, f"{eng.as_of.year} year to date", "range")
    elif choice == "All time":
        cur = Period(eng.min_date, eng.as_of, "all time", "range")
    else:
        rng = st.date_input("Dates", value=(lm.start, lm.end), min_value=eng.min_date, max_value=eng.as_of, key=f"{key}_dates")
        if isinstance(rng, (tuple, list)) and len(rng) == 2:
            cur = Period(rng[0], rng[1], f"{rng[0]:%d %b} – {rng[1]:%d %b %Y}", "range")
        else:
            cur = lm
    base = None if choice == "All time" else previous_period(cur)
    if base is not None and base.start < eng.min_date:
        base = None
    return cur, base


# ------------------------------------------------------------------------------------------ sidebar / LLM
def provider_from_sidebar():
    kind = st.radio("Answer engine", ["Built-in (offline)", "Claude (Anthropic API)", "OpenAI-compatible / Ollama"], key="llm_kind",
                    help="Built-in answers every supported question locally. An AI model adds flexible wording but only ever sees aggregated results.")
    if kind.startswith("Claude"):
        key = st.text_input("Anthropic API key", type="password", key="llm_key", help="Kept only in this browser session. You can also set ANTHROPIC_API_KEY.")
        model = st.text_input("Model", value=DEFAULT_ANTHROPIC_MODEL, key="llm_model")
        if key or os.getenv("ANTHROPIC_API_KEY"):
            return ("anthropic", key, model)
        st.caption("Add a key to enable.")
    elif kind.startswith("OpenAI"):
        url = st.text_input("Base URL", value=DEFAULT_OPENAI_COMPAT_URL, key="llm_url")
        model = st.text_input("Model", value=DEFAULT_OPENAI_COMPAT_MODEL, key="llm_model2")
        key = st.text_input("API key (optional for local)", type="password", key="llm_key2")
        return ("openai", url, model, key)
    return None


def get_agent() -> Agent:
    S = state()
    cfg = st.session_state.get("_provider_cfg")
    if S.agent is None or S.provider_cfg != cfg:
        provider = None
        try:
            if cfg and cfg[0] == "anthropic":
                provider = AnthropicProvider(api_key=cfg[1] or None, model=cfg[2])
            elif cfg and cfg[0] == "openai":
                provider = OpenAICompatProvider(base_url=cfg[1], model=cfg[2], api_key=cfg[3] or None)
        except LLMError as e:
            st.sidebar.error(str(e))
        S.agent, S.provider_cfg = Agent(S.ctx, provider), cfg
    return S.agent
