import pandas as pd
import pytest

from insightflow.studio import compile as cp
from insightflow.studio import prep
from insightflow.studio.advisor import advise
from insightflow.studio.nlchart import ChartParser
from insightflow.studio.spec import ChartSpec, Measure as M, validate
from insightflow.studio.table import DataTable


@pytest.fixture(scope="module")
def table(bundle):
    df = bundle.clean.copy()
    df["profit"] = df["revenue"] - df["cost"]
    return DataTable(df)


@pytest.fixture(scope="module")
def P(table):
    return ChartParser(table)


CREATE = [
    ("show revenue by region", dict(type="bar", x="region", y=("revenue", "sum"))),
    ("plot total profit by category as a donut", dict(type="donut", x="category", y=("profit", "sum"))),
    ("revenue over time", dict(type="line", x="date", y=("revenue", "sum"))),
    ("monthly revenue by category", dict(type="line", x="date", time_grain="month", color="category")),
    ("revenue vs profit by product", dict(type="scatter", x="revenue", detail="product")),
    ("distribution of unit_price", dict(type="histogram", x="unit_price")),
    ("top 5 products by revenue", dict(type="bar", x="product", top_n=5)),
    ("share of revenue by channel", dict(type="donut", x="channel")),
    ("average discount by region", dict(type="bar", x="region", y=("discount", "avg"))),
    ("heatmap of revenue by category and region", dict(type="heatmap", x="category", x2="region")),
    ("sales by channel for East in 2026", dict(type="bar", x="channel", y=("revenue", "sum"))),
    ("number of customers by region", dict(type="bar", x="region", y=("customer_id", "distinct"))),
]


@pytest.mark.parametrize("text,want", CREATE)
def test_creates_the_right_chart(table, P, text, want):
    r = P.parse(text, None)
    assert r.spec is not None, (text, r.error)
    assert validate(r.spec, table) == [], (text, validate(r.spec, table))
    for k, v in want.items():
        got = getattr(r.spec, k)
        if k == "y":
            assert (r.spec.y[0].field, r.spec.y[0].agg) == v, text
        else:
            assert got == v, (text, k, got)
    cp.run(r.spec, table)                                                      # and it actually runs


def test_filters_from_words(table, P, bundle):
    r = P.parse("revenue by channel for East in 2026", None)
    fs = {(f.field, f.op): f.value for f in r.spec.filters}
    assert fs[("region", "eq")] == "East" and fs[("date", "between")] == ["2026-01-01", "2026-12-31"]
    got = cp.run(r.spec, table).data["y0"].sum()
    c = bundle.clean
    assert got == pytest.approx(c[(c.region == "East") & (c.date.dt.year == 2026)]["revenue"].sum(), rel=1e-9)


MODIFY = [
    ("make it a pie", dict(type="pie")), ("change it to a horizontal bar chart", dict(type="bar", orientation="h")), ("top 3", dict(top_n=3, sort="y_desc")),
    ("bottom 5", dict(top_n=5, sort="y_asc")), ("sort ascending", dict(sort="y_asc")), ("only East", None), ("add a trend line", dict(trendline=True)),
    ("use blue colours", dict(palette="ocean")), ("make it colour blind friendly", dict(palette="colorblind_safe")), ("dark theme", dict(theme="dark")),
    ("title it Revenue by region", dict(title="revenue by region")), ("show data labels", dict(show_labels=True)), ("hide the legend", dict(show_legend=False)),
    ("show in rupees", dict(number_format="currency_inr")), ("log scale", dict(log_y=True)), ("add a target line at 5000000", dict(target=5000000.0)),
    ("show the average instead", None), ("colour by channel", dict(color="channel")), ("stack it", dict(stack="stacked")), ("100% stacked", dict(stack="percent")),
]


@pytest.mark.parametrize("text,want", MODIFY)
def test_edits_apply_to_the_current_chart(table, P, text, want):
    cur = ChartSpec(type="bar", x="region", y=[M("revenue", "sum")])
    r = P.parse(text, cur)
    assert r.spec is not None and r.kind == "modify", (text, r.error)
    if want:
        for k, v in want.items():
            got = getattr(r.spec, k)
            assert (got.lower() if isinstance(got, str) and k == "title" else got) == v, (text, k, got)
    assert r.spec.x == "region" or "x" in text


def test_modify_filters_and_measures(table, P):
    cur = ChartSpec(type="bar", x="region", y=[M("revenue", "sum")])
    r = P.parse("only East and West", cur)
    assert [(f.field, f.op, f.value) for f in r.spec.filters] == [("region", "in", ["East", "West"])]
    r2 = P.parse("exclude Offline", ChartSpec(type="bar", x="channel", y=[M("revenue", "sum")]))
    assert r2.spec.filters[0].op == "ne" and r2.spec.filters[0].value == "Offline"
    assert P.parse("show the average instead", cur).spec.y[0].agg == "avg"
    r3 = P.parse("also show profit", cur)
    assert [m.field for m in r3.spec.y] == ["revenue", "profit"]
    assert P.parse("by month", ChartSpec(type="line", x="date", y=[M("revenue", "sum")])).spec.time_grain == "month"
    assert P.parse("clear filters", r.spec).spec.filters == []
    assert P.parse("flibbertigibbet the widget", cur).spec is None and "did not understand" in P.parse("flibbertigibbet the widget", cur).error


def test_advisor_recommends_better_charts(table):
    many = ChartSpec(type="pie", x="product", y=[M("revenue", "sum")])
    a = advise(many, cp.run(many, table), table)
    assert a[0].kind == "better_chart" and a[0].patch["type"] == "bar" and "slices" in a[0].title
    assert validate(many.copy(**a[0].patch), table) == []                         # the suggested patch is itself valid
    line_cat = ChartSpec(type="line", x="region", y=[M("revenue", "sum")])
    assert advise(line_cat, cp.run(line_cat, table), table)[0].patch == {"type": "bar"}
    snap = ChartSpec(type="bar", x="category", y=[M("revenue", "sum")])
    kinds = {x.kind for x in advise(snap, cp.run(snap, table), table)}
    assert "missing" in kinds                                                     # snapshot with no time view / second measure
    daily = ChartSpec(type="line", x="date", time_grain="day", y=[M("revenue", "sum")])
    titles = " ".join(x.title for x in advise(daily, cp.run(daily, table), table))
    assert "week" in titles.lower() or "trend" in titles.lower()


# ------------------------------------------------------------------ data prep
def df0():
    return pd.DataFrame({"Name": [" a ", "b", "b", None], "Amount": ["₹1,200", "900", "900", "x"], "When": ["2026-01-05", "05/02/2026", "05/02/2026", None], "Qty": [1, 2, 2, 3]})


def test_prep_steps_are_replayable_and_logged():
    steps = [{"op": "trim_text", "columns": ["Name"]}, {"op": "cast", "column": "Amount", "to": "number"}, {"op": "cast", "column": "When", "to": "date"},
             {"op": "dedupe"}, {"op": "fill_missing", "column": "Amount", "method": "zero"}, {"op": "derive", "name": "Total", "expr": 'Amount * "Qty"'},
             {"op": "filter", "column": "Qty", "cmp": "gte", "value": 1}, {"op": "rename", "mapping": {"Name": "Customer"}}, {"op": "sort", "by": ["Total"], "desc": True}]
    out, log = prep.apply_steps(df0(), steps)
    again, _ = prep.apply_steps(df0(), steps)
    assert out.equals(again) and len(out) == 3 and out["Total"].tolist() == [1800.0, 1200.0, 0.0] and "Customer" in out.columns
    assert [l["rows_after"] for l in log][3] == 3 and "duplicate" in log[3]["result"]


def test_prep_refuses_unsafe_or_wrong_steps():
    for expr in ("(SELECT 1)", "SUM(Qty)", "read_csv('/etc/passwd')", "Qty; DROP TABLE t", "nope + 1", "pg_sleep(5)"):
        with pytest.raises(prep.PrepError):
            prep.apply_step(df0(), {"op": "derive", "name": "x", "expr": expr})
    with pytest.raises(prep.PrepError):
        prep.apply_step(df0(), {"op": "rename", "mapping": {"Name": "Qty"}})                 # duplicate column name
    with pytest.raises(prep.PrepError):
        prep.apply_step(df0(), {"op": "fill_missing", "column": "Name", "method": "mean"})   # mean of text
    with pytest.raises(prep.PrepError, match="Step 1"):
        prep.apply_steps(df0(), [{"op": "drop_columns", "columns": ["ghost"]}])
    with pytest.raises(prep.PrepError):
        prep.apply_step(df0(), {"op": "explode"})
