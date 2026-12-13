"""Shareable deliverables: monthly PDF brief, Excel workbook, cleaned data and quality report."""
from __future__ import annotations

import streamlit as st

from insightflow import reports
from insightflow.periods import month_period

from . import common as C


def render() -> None:
    C.page_header("Share it", "Reports", "Send a one-page-per-topic brief to a manager or client without explaining the app.")
    if not C.need_data("reports"):
        return
    S = C.state()
    ctx = S.ctx
    name = st.text_input("Business name on the report", S.business_name, key="rep_name")
    S.business_name = ctx.business_name = name
    months = list(ctx.series("revenue", "M")[0].index)[::-1]
    labels = [m.strftime("%B %Y") for m in months]
    sel = st.selectbox("Month", labels, index=0, key="rep_month")
    m = months[labels.index(sel)]
    period = month_period(m.year, m.month)
    c1, c2 = st.columns(2)
    with c1, st.container(border=True):
        st.markdown("**Monthly business brief (PDF)**")
        st.caption("KPIs, what happened, why, a backtested outlook, recommended actions with confidence, data quality and definitions.")
        if st.button("Generate PDF", type="primary", key="gen_pdf"):
            with st.spinner("Building the brief…"):
                S.outputs["pdf"] = reports.build_pdf(ctx, period, name)
                S.outputs["pdf_name"] = f"{name.replace(' ', '_')}_{sel.replace(' ', '_')}_brief.pdf"
        if "pdf" in S.outputs:
            st.download_button("Download PDF", S.outputs["pdf"], S.outputs["pdf_name"], "application/pdf", key="dl_pdf")
    with c2, st.container(border=True):
        st.markdown("**Excel workbook**")
        st.caption("Summary, monthly trend, drivers, forecast, anomalies, customers, cleaning log. A static snapshot of computed values.")
        if st.button("Generate Excel", key="gen_xlsx"):
            with st.spinner("Building the workbook…"):
                S.outputs["xlsx"] = reports.build_excel(ctx, period, name)
                S.outputs["xlsx_name"] = f"{name.replace(' ', '_')}_{sel.replace(' ', '_')}.xlsx"
        if "xlsx" in S.outputs:
            st.download_button("Download Excel", S.outputs["xlsx"], S.outputs["xlsx_name"], "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", key="dl_xlsx")
    d1, d2 = st.columns(2)
    d1.download_button("Cleaned data (CSV)", ctx.session.canonical_frame().to_csv(index=False).encode("utf-8"), "cleaned_data.csv", "text/csv", key="rep_dl_clean")
    d2.download_button("Data-quality report (Markdown)", reports.data_quality_markdown(ctx).encode("utf-8"), "data_quality_report.md", "text/markdown", key="rep_dl_dq")
