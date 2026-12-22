"""The right-hand assistant: one chat that creates and edits charts, suggests better ones, finds insights and proposes data fixes."""
from __future__ import annotations

import streamlit as st

from insightflow.platform.service import ConflictError, Forbidden, PlatformError
from insightflow.studio.prep import PrepError, apply_step, describe

from . import core

EXAMPLES = ["revenue by region", "monthly revenue by category", "top 5 products by profit", "what stands out in my data?", "remove duplicates"]


def push_spec(spec) -> None:
    hist = st.session_state.setdefault("spec_hist", [])
    if st.session_state.get("spec") is not None:
        hist.append(st.session_state["spec"])
    st.session_state["spec"] = spec


def apply_pending(p) -> None:
    step, t, pf = st.session_state.get("pending"), st.session_state["table"], core.platform()
    try:
        df, msg = apply_step(t.df, step)
        cid, rebased = pf.append_steps(p, st.session_state["ds"], [step], describe(step), expected_head=st.session_state["head"], rows=len(df), cols=df.shape[1])
    except PrepError as e:
        st.session_state["chat"].append({"role": "assistant", "text": f"I could not apply that: {e}"})
    except Forbidden:
        st.session_state["chat"].append({"role": "assistant", "text": "You have view-only access, so you cannot change the data. Ask an owner for editor access."})
    except (ConflictError, PlatformError) as e:
        st.session_state["chat"].append({"role": "assistant", "text": core.errmsg(e)})
    else:
        spec, chat = st.session_state.get("spec"), st.session_state["chat"]
        core.load_dataset(p, st.session_state["ds"])
        st.session_state["spec"], st.session_state["chat"] = spec, chat
        chat.append({"role": "assistant", "text": f"Done. {msg} Saved as a new version" + (" (re-applied on top of a teammate's change)" if rebased else "") + ". You can undo it from Data & history."})
    st.session_state["pending"] = None


def render_chat(p) -> None:
    S = st.session_state
    st.markdown("<div class='if-kicker'>Assistant</div>", unsafe_allow_html=True)
    st.subheader("Ask")
    msgs = S.setdefault("chat", [])
    box = st.container(height=560)
    last = len(msgs) - 1
    with box:
        if not msgs:
            st.caption("Ask in plain English. Try:")
            for i, ex in enumerate(EXAMPLES):
                if st.button(ex, key=f"ex_{i}"):
                    S["_ask"] = ex
        for i, m in enumerate(msgs):
            with st.chat_message(m["role"]):
                st.markdown(m["text"])
                if m.get("table") is not None:
                    st.dataframe(m["table"], hide_index=True)
                if i == last and m["role"] == "assistant":
                    if S.get("pending"):
                        c1, c2 = st.columns(2)
                        if c1.button("Apply and save version", type="primary", key=f"apply_{i}", disabled=not core.can_edit() or S.get("readonly")):
                            apply_pending(p)
                            st.rerun()
                        if c2.button("Cancel", key=f"cancel_{i}"):
                            S["pending"] = None
                            st.rerun()
                    for k, a in enumerate(m.get("advice") or []):
                        if a.patch and S.get("spec") is not None and st.button(f"Use: {a.title[:46]}", key=f"adv_{i}_{k}"):
                            push_spec(S["spec"].copy(**a.patch))
                            msgs.append({"role": "assistant", "text": f"Applied: {a.title}."})
                            st.rerun()
    q = st.chat_input("Ask for a chart, an insight or a data fix…", key="studio_chat") or S.pop("_ask", None)
    if q:
        reply = S["brain"].handle(q, S.get("spec"))
        msgs.append({"role": "user", "text": q})
        msgs.append({"role": "assistant", "text": reply.text, "advice": reply.advice, "table": reply.table})
        S["pending"] = reply.pending_step
        if reply.spec is not None:
            push_spec(reply.spec)
            S["_goto"] = "Explore"
        for a in reply.actions:
            if a["type"] == "undo" and S.get("spec_hist"):
                S["spec"] = S["spec_hist"].pop()
            elif a["type"] == "add_to_dashboard" and S.get("spec") is not None:
                S["to_dash"] = S["spec"].to_dict()
                S["_goto"] = "Dashboards"
            elif a["type"] == "open":
                S["_goto"] = a["page"]
        st.rerun()
