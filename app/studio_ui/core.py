"""Shared plumbing for the Studio app: the platform singleton, the signed-in user, dataset loading, role checks."""
from __future__ import annotations

import os
from pathlib import Path

import streamlit as st

from insightflow.ingest import load_file
from insightflow.platform.service import AuthError, Platform, PlatformError
from insightflow.studio.brain import Brain
from insightflow.studio.prep import apply_steps
from insightflow.studio.table import DataTable

ROOT = Path(__file__).resolve().parents[2]
_PF: dict[str, Platform] = {}
DATA_KEYS = ["table", "ds", "commit", "head", "recipe", "prep_log", "spec", "spec_hist", "brain", "chat", "pending", "readonly", "dash", "deck", "pptx", "html", "to_dash", "dash_id"]


def platform() -> Platform:
    root = str(Path(os.getenv("INSIGHTFLOW_HOME") or ROOT / ".platform").resolve())
    if root not in _PF:
        _PF[root] = Platform(Path(root))
    return _PF[root]


def user():
    tok = st.session_state.get("token")
    if not tok:
        return None
    try:
        return platform().authenticate(tok)
    except AuthError:
        st.session_state.pop("token", None)
        return None


def clear_dataset() -> None:
    for k in DATA_KEYS:
        st.session_state.pop(k, None)


def role(p, ws: str) -> str:
    return next((w["role"] for w in platform().list_workspaces(p) if w["id"] == ws), "viewer")


def can_edit() -> bool:
    return st.session_state.get("role") in ("editor", "owner")


def _sales_answerer(df):
    """If the table looks like a sales export, the Studio chat can also use InsightFlow's 'why did revenue change' tools."""
    holder: dict = {}

    def answer(text: str):
        if "agent" not in holder:
            holder["agent"] = None
            try:
                from insightflow.ask.agent import Agent
                from insightflow.cleaning import CleaningSession
                from insightflow.context import AnalysisContext
                from insightflow.engine import Engine
                from insightflow.schema import detect_mapping
                m = detect_mapping(df)
                if not m.problems() and m.fields.get("date") and m.fields.get("revenue"):
                    ses = CleaningSession(df, m)
                    holder["agent"] = Agent(AnalysisContext(Engine(ses.canonical_frame()), ses, "Studio"))
            except Exception:  # noqa: BLE001 - the sales tools are a bonus, never a failure
                holder["agent"] = None
        ag = holder["agent"]
        if ag is None:
            return None
        ans = ag.ask(text)
        return ans.text if ans.results and any(r.ok for r in ans.results) else None
    return answer


def load_dataset(p, ds_id: str, commit_id: str | None = None) -> None:
    pf = platform()
    c = pf.get_commit(p, ds_id, commit_id)
    rec = c["recipe"]
    raw = pf.read_source(p, ds_id, rec["source"]["sha256"])
    df, _ = load_file(raw, rec["source"]["filename"])
    df, log = apply_steps(df, rec.get("steps", []))
    name = next((d["name"] for d in pf.list_datasets(p, st.session_state["ws"]) if d["id"] == ds_id), "dataset")
    t = DataTable(df, name)
    head = pf.head(p, ds_id)
    clear_dataset()
    st.session_state.update(table=t, ds=ds_id, commit=c["id"], head=head, recipe=rec, prep_log=log, spec=None, spec_hist=[], chat=[], pending=None,
                            readonly=bool(commit_id and commit_id != head), brain=Brain(t, _sales_answerer(df)))


def errmsg(e: Exception) -> str:
    return str(e) if isinstance(e, PlatformError) else f"Something went wrong ({type(e).__name__})."
