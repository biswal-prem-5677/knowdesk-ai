"""Chat with your data: every answer shows its evidence, SQL, columns used and definitions."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from insightflow import fmt, viz
from insightflow.ask import router
from insightflow.metrics import METRICS

from . import common as C

MONEY = {"revenue", "profit", "base", "current", "delta", "aov", "avg_price", "actual", "expected", "yhat", "lo80", "hi80", "lo95", "hi95", "returns", "price", "value"}
PCT = {"pct_change", "share_pct", "share_of_change", "margin_pct", "discount_rate", "deviation_pct", "share_of_revenue", "share_of_customers", "prior_sell_rate", "overdue_x"}


def auto_pretty(df: pd.DataFrame, kind: str | None = None, metric: str | None = None) -> pd.DataFrame:
    d = df.copy()
    for c in d.columns:
        if pd.api.types.is_datetime64_any_dtype(d[c]):
            d[c] = d[c].dt.strftime("%b %Y" if c == "month" else "%d %b %Y")
        elif pd.api.types.is_bool_dtype(d[c]):
            continue
        elif pd.api.types.is_numeric_dtype(d[c]):
            if c == metric and kind:
                d[c] = d[c].map(lambda v, k=kind: fmt.fmt_value(v, k))
            elif c in MONEY:
                d[c] = d[c].map(fmt.money)
            elif c in PCT:
                d[c] = d[c].map(lambda v: fmt.pct(v, 1))
            elif (d[c].dropna() % 1 == 0).all():
                d[c] = d[c].map(lambda v: fmt.number(v, 0))
            else:
                d[c] = d[c].map(lambda v: fmt.number(v, 1))
    return d.rename(columns={c: str(c).replace("_", " ").capitalize() for c in d.columns})


def _table_for(r) -> pd.DataFrame:
    if r.name == "kpi_summary":
        t = r.table
        return pd.DataFrame({"Measure": t["label"], "This period": [fmt.fmt_value(v, k) for v, k in zip(t["current"], t["kind"])],
                             "Previous": [fmt.fmt_value(v, k) for v, k in zip(t["previous"], t["kind"])],
                             "Change": [("–" if pd.isna(c) else (f"{c:+.1f} pts" if k == "pct" else fmt.pct(c, 1, True))) for c, k in zip(t["change"], t["kind"])]})
    metric = r.args.get("metric")
    return auto_pretty(r.table, METRICS[metric].kind if metric in METRICS else None, metric)


def _ask(S, agent, q: str) -> None:
    with st.spinner("Working it out…"):
        S.chat.append(agent.ask(q))


def _render(ans, ctx, i: int, last: bool, agent, S) -> None:
    with st.chat_message("user"):
        st.write(ans.question)
    with st.chat_message("assistant"):
        st.markdown(ans.text)
        for n in ans.notes:
            st.caption("ℹ " + n)
        ok = [r for r in ans.results if r.ok]
        for j, r in enumerate(ok[:2]):
            fig = viz.from_result(r, ctx)
            if fig is not None:
                C.show_fig(fig, key=f"ans_{i}_{j}")
        if ok:
            with st.expander("Evidence and how this was calculated"):
                for r in ok[:2]:
                    if r.table is not None and len(r.table):
                        C.show_df(_table_for(r))
                    for name, t in r.extra_tables.items():
                        st.markdown(f"**{name}**")
                        C.show_df(auto_pretty(t))
                    if r.sql:
                        st.code("\n".join(r.sql), language="sql")
                    if r.columns:
                        st.caption("Columns used: " + ", ".join(r.columns))
                    for d in r.definitions:
                        st.caption("Definition: " + d)
                    for c in r.caveats:
                        st.caption("Note: " + c)
        if ans.mode == "llm":
            if ans.grounded:
                st.caption("✓ Every number in this reply was checked against the computed results.")
            if ans.payloads:
                with st.expander("What was sent to the AI model"):
                    st.caption("Aggregated results only. No raw rows; customer IDs are masked.")
                    st.code("\n\n".join(ans.payloads[:4])[:4000], language="json")
        for r in ans.results:
            if not r.ok:
                st.caption("⚠ " + (r.error or ""))
        if last and ans.followups:
            st.markdown("**Follow-ups**")
            cols = st.columns(min(len(ans.followups), 3))
            for k, f in enumerate(ans.followups[:3]):
                if cols[k].button(f, key=f"fu_{i}_{k}"):
                    _ask(S, agent, f)
                    st.rerun()


def render() -> None:
    C.page_header("Ask in plain English", "Ask your data", "Answers are computed from your data by vetted analyses, then explained in words. Open the evidence under any answer to see the SQL and definitions.")
    if not C.need_data("ask"):
        return
    S = C.state()
    ctx = S.ctx
    agent = C.get_agent()
    st.caption("Answer engine: " + ("built-in analysis · nothing leaves your device" if agent.provider is None else f"{agent.provider.name} · only aggregated results are sent; numbers are verified"))
    if not S.chat:
        st.markdown("**Try one of these**")
        cols = st.columns(2)
        for i, q in enumerate(router.examples(ctx)):
            if cols[i % 2].button(q, key=f"ex_{i}"):
                _ask(S, agent, q)
                st.rerun()
    for i, ans in enumerate(S.chat):
        _render(ans, ctx, i, i == len(S.chat) - 1, agent, S)
    q = st.chat_input("Ask about your sales, e.g. “Why did revenue fall last month?”")
    if q:
        _ask(S, agent, q)
        st.rerun()
    with st.expander("Advanced · run a read-only SQL query"):
        st.caption("One SELECT on the table `orders` (date, order_id, customer_id, product, category, region, channel, quantity, unit_price, revenue, cost, discount). Results are capped and time-limited.")
        sql = st.text_area("SQL", "SELECT product, SUM(revenue) AS revenue\nFROM orders\nGROUP BY 1\nORDER BY 2 DESC\nLIMIT 5", key="sql_text", height=120)
        if st.button("Run query", key="run_sql"):
            res = agent.tools.call("run_sql", {"query": sql})
            if res.ok:
                C.show_df(auto_pretty(res.table))
                st.code(res.sql[0], language="sql")
            else:
                st.error(res.error)
