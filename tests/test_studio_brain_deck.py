import io
import re

import pandas as pd
import pytest

from insightflow.studio import deck, prep
from insightflow.studio.brain import Brain
from insightflow.studio.spec import ChartSpec, Measure as M
from insightflow.studio.table import DataTable


@pytest.fixture(scope="module")
def table(bundle):
    df = bundle.clean.copy()
    df["profit"] = df["revenue"] - df["cost"]
    return DataTable(df)


@pytest.fixture
def brain(table):
    return Brain(table)


def test_chart_conversation_flow(brain, table):
    r1 = brain.handle("show revenue by region", None)
    assert r1.spec is not None and r1.spec.type == "bar" and "region" in r1.text.lower()
    r2 = brain.handle("make it a donut and only 2026", r1.spec)
    assert r2.spec.type == "donut" and any(f.field == "date" for f in r2.spec.filters)
    r3 = brain.handle("is there a better way to show this?", r2.spec)
    assert r3.advice or "suits" in r3.text
    pie = brain.handle("show revenue by product as a pie", None)
    assert "better way" in pie.text.lower() and pie.advice[0].patch["type"] == "bar"
    applied = brain.handle("apply suggestion", pie.spec)
    assert applied.spec.type == "bar" and applied.spec.top_n == 8


def test_data_fixes_are_proposed_never_applied(brain, table):
    n = len(table.df)
    cases = {"remove duplicates": "dedupe", "rename region to Area": "rename", "create column margin = revenue - cost": "derive", "fill missing discount with the median": "fill_missing",
             "remove rows where revenue is empty": "filter", "keep only rows where region = East": "filter", "convert quantity to text": "cast", "drop column channel": "drop_columns"}
    for text, op in cases.items():
        r = brain.handle(text, None)
        assert r.pending_step and r.pending_step["op"] == op, (text, r.text)
    assert len(table.df) == n                                                    # nothing was changed by merely asking
    d = brain.handle("create column margin = revenue - cost", None).pending_step
    assert d["expr"] == '"revenue" - "cost"'
    inv = brain.handle("remove rows where revenue is empty", None).pending_step
    assert inv["cmp"] == "not_null"                                              # 'remove empty' = keep the non-empty ones
    bad = brain.handle("create column x = revenue; DROP TABLE data", None)
    assert bad.pending_step is None and "could not build" in bad.text
    out, _ = prep.apply_steps(table.df.head(50), [brain.handle("create column margin = revenue - cost", None).pending_step])
    assert (out["margin"] == out["revenue"] - out["cost"]).all()


def test_insights_actions_and_help(brain):
    r = brain.handle("what stands out in my data?", None)
    assert r.insights and "next step" in r.text.lower()
    assert brain.handle("chart insight 1", None).spec is not None
    assert brain.handle("add this to a dashboard", ChartSpec(type="bar", x="region", y=[M("revenue", "sum")])).actions == [{"type": "add_to_dashboard"}]
    assert brain.handle("make a presentation", None).actions[0]["page"] == "Present"
    assert "chart" in brain.handle("help", None).text.lower()
    assert brain.handle("what columns do I have?", None).table is not None
    assert brain.handle("show gibberish about nothing", None).spec is None


def test_unknown_columns_get_a_helpful_answer(brain):
    assert "Your columns are" in brain.handle("plot zorblax by flarp", None).text


def test_html_deck_is_self_contained(table):
    insights = Brain(table).insights()
    slides = deck.autodeck(table, "Demo review", insights)
    out = deck.build_html("Demo review", slides, table)
    assert out.count("<section") == len(slides) and "plotly" in out.lower()
    markup = re.sub(r"<(script|style)\b[^>]*>.*?</\1>", "", out, flags=re.S)        # ignore the library source itself, inspect the document
    assert not re.search(r'(?:src|href|action)=["\']?(?:https?:)?//', markup)            # no external resources or form posts in the page
    assert not re.search(r"<script[^>]+\bsrc=", out) and not re.search(r"<link\b", out)  # no script or stylesheet is fetched from anywhere
    assert "ArrowRight" in out


def test_pptx_has_native_editable_charts_and_valid_structure(table):
    from pptx import Presentation
    insights = Brain(table).insights()
    slides = deck.autodeck(table, "Demo review", insights, [("Revenue by category", ChartSpec(type="bar", x="category", y=[M("revenue", "sum")])),
                                                              ("Share by channel", ChartSpec(type="donut", x="channel", y=[M("revenue", "sum")])),
                                                              ("Monthly trend", ChartSpec(type="line", x="date", time_grain="month", y=[M("revenue", "sum")])),
                                                              ("Heatmap (table fallback)", ChartSpec(type="heatmap", x="category", x2="region", y=[M("revenue", "sum")]))])
    blob = deck.build_pptx("Demo review", slides, table)
    prs = Presentation(io.BytesIO(blob))
    assert len(prs.slides) == len(slides) and blob[:2] == b"PK"
    charts = [sh.chart for sl in prs.slides for sh in sl.shapes if getattr(sh, "has_chart", False) and sh.has_chart]
    assert len(charts) >= 3                                                       # bar, donut, line are real PowerPoint charts, editable in PowerPoint
    bar = next(c for c in charts if "BAR" in str(c.chart_type) or "COLUMN" in str(c.chart_type))      # long labels -> horizontal bars, like the web chart
    assert [round(v) for v in bar.plots[0].series[0].values][:1] == [round(float(table.df.groupby("category")["revenue"].sum().sort_values(ascending=False).iloc[0]))]
    assert any(sh.has_table for sl in prs.slides for sh in sl.shapes if hasattr(sh, "has_table"))        # unsupported types degrade to a table, not an error
    assert all(sl.has_notes_slide for sl in list(prs.slides)[2:5])


def test_takeaways_are_computed_not_invented(table):
    from insightflow.studio import compile as cp
    sp = ChartSpec(type="bar", x="region", y=[M("revenue", "sum")])
    t = deck.takeaway(sp, cp.run(sp, table))
    g = table.df.groupby("region")["revenue"].sum().sort_values(ascending=False)
    assert t[0].startswith(g.index[0]) and f"{g.iloc[0] / g.sum():.0%}" in t[0]
