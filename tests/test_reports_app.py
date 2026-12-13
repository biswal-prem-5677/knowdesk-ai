import io
import re

import openpyxl
import pytest

from insightflow import reports


def test_pdf_brief_is_a_real_multi_page_document(ctx):
    pdf = reports.build_pdf(ctx, business_name="Test Store")
    assert pdf[:5] == b"%PDF-" and len(re.findall(rb"/Type\s*/Page[^s]", pdf)) >= 3 and len(pdf) > 100_000


def test_excel_workbook_has_values_formats_and_a_chart(ctx):
    wb = openpyxl.load_workbook(io.BytesIO(reports.build_excel(ctx, business_name="Test Store")))
    assert {"Summary", "Monthly", "Drivers", "Forecast", "Anomalies & gaps", "Customers", "Cleaning log"} <= set(wb.sheetnames)
    s = wb["Summary"]
    assert s["A5"].value == "Revenue" and isinstance(s["B5"].value, float) and "₹" in s["B5"].number_format
    assert len(wb["Monthly"]._charts) == 1 and wb["Cleaning log"].max_row > 3


def test_data_quality_report_mentions_score(ctx):
    assert "Health score as uploaded" in reports.data_quality_markdown(ctx)


@pytest.mark.slow
def test_streamlit_app_runs_end_to_end():
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    from pathlib import Path
    at = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"), default_timeout=240)
    at.run()
    at.button(key="demo_messy").click().run()
    at.button(key="confirm_map").click().run()
    at.button(key="apply_fixes").click().run()
    for page in ["Overview", "Why it changed", "Ask your data", "Forecast lab", "Insights", "What-if", "Reports"]:
        at.session_state["page"] = page
        at.run()
        assert not at.exception, (page, [e.value for e in at.exception])
    at.session_state["page"] = "Ask your data"
    at.run()
    at.chat_input[0].set_value("Why did revenue decrease in October 2026?").run()
    assert not at.exception and "Wireless Earbuds Pro" in at.chat_message[-1].markdown[0].value
