import pandas as pd
import pytest

from insightflow.studio import compile as cp
from insightflow.studio import render as rd
from insightflow.studio.spec import CHART_TYPES, ChartSpec, Filter as F, Measure as M, validate
from insightflow.studio.table import DataTable


@pytest.fixture(scope="module")
def table(bundle):
    df = bundle.clean.copy()
    df["profit"] = df["revenue"] - df["cost"]
    return DataTable(df)


S = ChartSpec
SPECS = {
    "bar": S(type="bar", x="category", y=[M("revenue", "sum")]), "line": S(type="line", x="date", time_grain="month", y=[M("revenue", "sum")], trendline=True),
    "area": S(type="area", x="date", time_grain="month", color="category", y=[M("revenue", "sum")], stack="stacked"),
    "scatter": S(type="scatter", x="quantity", detail="product", x_agg="sum", y=[M("revenue", "sum")], trendline=True),
    "bubble": S(type="bubble", x="unit_price", detail="product", y=[M("quantity", "sum")], size=M("revenue", "sum")),
    "pie": S(type="pie", x="category", y=[M("revenue", "sum")]), "donut": S(type="donut", x="channel", y=[M("revenue", "sum")]),
    "treemap": S(type="treemap", x="category", x2="product", y=[M("revenue", "sum")]), "sunburst": S(type="sunburst", x="region", x2="channel", y=[M("revenue", "sum")]),
    "heatmap": S(type="heatmap", x="category", x2="region", y=[M("revenue", "sum")]), "histogram": S(type="histogram", x="revenue", bins=40),
    "box": S(type="box", x="category", y=[M("unit_price", "none")]), "violin": S(type="violin", x="channel", y=[M("revenue", "none")], filters=[F("revenue", "between", [0, 12000])]),
    "waterfall": S(type="waterfall", x="category", y=[M("profit", "sum")], sort="none"), "funnel": S(type="funnel", x="channel", y=[M("revenue", "sum")]),
    "radar": S(type="radar", x="region", y=[M("revenue", "sum"), M("profit", "sum"), M("quantity", "sum")]), "gauge": S(type="gauge", y=[M("revenue", "sum")], target=6e7),
    "pareto": S(type="pareto", x="product", y=[M("revenue", "sum")]), "kpi": S(type="kpi", x="date", time_grain="month", y=[M("revenue", "sum")]),
    "table": S(type="table", x="category", color="region", y=[M("revenue", "sum"), M("profit", "sum")]),
    "calendar_heatmap": S(type="calendar_heatmap", x="date", y=[M("revenue", "sum")], filters=[F("date", "between", ["2026-01-01", "2026-10-31"])]),
    "sankey": S(type="sankey", x="channel", x2="region", y=[M("revenue", "sum")]), "density2d": S(type="density2d", x="unit_price", y=[M("revenue", "none")]),
    "lollipop": S(type="lollipop", x="product", y=[M("profit", "sum")], top_n=10), "slope": S(type="slope", x="region", color="category", y=[M("revenue", "sum")], filters=[F("region", "in", ["East", "North"])]),
}


def test_all_25_chart_types_validate_and_render(table):
    assert set(SPECS) == set(CHART_TYPES)
    for name, sp in SPECS.items():
        assert validate(sp, table) == [], name
        fig = rd.render(sp, cp.run(sp, table))
        assert len(fig.data) or len(fig.layout.annotations), name
        fig.to_json()                                                    # figures must be serialisable (dashboards, exports)


def test_column_types_are_inferred(table):
    k = {n: c.kind for n, c in table.columns.items()}
    assert k["date"] == "datetime" and k["revenue"] == "number" and k["region"] == "category" and k["product"] == "category"
    t2 = DataTable(pd.DataFrame({"when": ["2026-01-05", "05/02/2026", "7-Mar-26"] * 40, "amt": ["₹1,200", "Rs. 900", "1,500.50"] * 40, "uid": [str(i) for i in range(120)], "grp": ["a", "b", "c"] * 40}))
    assert {n: c.kind for n, c in t2.columns.items()} == {"when": "datetime", "amt": "number", "uid": "id", "grp": "category"}      # text dates and ₹ amounts are understood


def test_aggregation_matches_pandas(table, bundle):
    r = cp.run(SPECS["bar"], table).data.set_index("x")["y0"]
    want = bundle.clean.groupby("category")["revenue"].sum()
    assert r.round(2).to_dict() == want.round(2).to_dict()
    avg = cp.run(S(type="bar", x="region", y=[M("revenue", "avg"), M("revenue", "median")]), table).data.set_index("x")
    assert avg["y0"].round(4).to_dict() == bundle.clean.groupby("region")["revenue"].mean().round(4).to_dict()


def test_date_parts_are_ordered_naturally(table):
    wd = cp.run(S(type="bar", x="date", time_grain="weekday", y=[M("revenue", "avg")]), table).data["x"].tolist()
    assert wd == ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    assert cp.run(S(type="line", x="date", time_grain="month", y=[M("revenue", "sum")]), table).data["x"].is_monotonic_increasing


def test_top_n_with_other_bucket_conserves_the_total(table, bundle):
    r = cp.run(S(type="bar", x="product", y=[M("revenue", "sum")], top_n=5, other_bucket=True), table)
    assert len(r.data) == 6 and r.data["x"].iloc[-1] == "Other" and r.data["y0"].sum() == pytest.approx(bundle.clean["revenue"].sum(), rel=1e-9)


def test_filters_match_pandas(table, bundle):
    c = bundle.clean
    cases = [(F("region", "eq", "East"), c[c.region == "East"]), (F("region", "in", ["East", "West"]), c[c.region.isin(["East", "West"])]),
             (F("revenue", "gte", 5000), c[c.revenue >= 5000]), (F("product", "contains", "earbuds"), c[c["product"].str.contains("earbuds", case=False)]),
             (F("date", "between", ["2026-10-01", "2026-10-31"]), c[(c.date >= "2026-10-01") & (c.date <= "2026-10-31")]), (F("channel", "not_in", ["Offline"]), c[c.channel != "Offline"])]
    for f, want in cases:
        got = cp.run(S(type="kpi", y=[M("revenue", "sum")], filters=[f]), table).data["y0"].iloc[0]
        assert got == pytest.approx(want["revenue"].sum(), rel=1e-9), f.op


def test_hostile_input_cannot_reach_sql(table):
    r = cp.run(S(type="bar", x="region", y=[M("revenue", "sum")], filters=[F("region", "eq", "x'; DROP TABLE data;--")]), table)
    assert r.data.empty and len(table.df) > 0 and table.q("SELECT COUNT(*) n FROM data")["n"].iloc[0] == len(table.df)
    for bad in (S(type="bar", x='region"; DROP TABLE data;--', y=[M("revenue", "sum")]), S(type="bar", x="region", y=[M("revenue; DROP", "sum")]),
                S(type="bar", x="region", y=[M("revenue", "sum")], filters=[F("revenue; --", "eq", 1)])):
        assert validate(bad, table)                                                   # rejected before any SQL is built
    with pytest.raises(Exception):
        table.q("DROP TABLE data")                                                    # and the connection is read-only anyway


def test_friendly_validation(table):
    msg = " ".join(validate(S(type="bar", x="region", y=[M("region", "sum")]), table))
    assert "not numeric" in msg and "count" in msg
    assert validate(S(type="pie", x="region"), table) and validate(S(type="nope"), table) and validate(S(type="line", x="region", time_grain="month", y=[M("revenue", "sum")]), table)


def test_spec_is_json_round_trippable(table):
    for sp in SPECS.values():
        assert ChartSpec.from_dict(sp.to_dict()).to_dict() == sp.to_dict()
    assert ChartSpec.from_dict({"type": "bar", "x": "region", "unknown_field": 1, "y": [{"field": "revenue", "agg": "sum", "evil": 2}]}).y[0].field == "revenue"


def test_charts_are_honest(table):
    pareto = rd.render(SPECS["pareto"], cp.run(SPECS["pareto"], table))
    assert tuple(pareto.layout.yaxis2.range) == (0, 105) and not pareto.layout.yaxis2.ticktext           # cumulative % keeps its own axis
    pct = S(type="bar", x="region", color="channel", y=[M("revenue", "sum")], stack="percent")
    fig = rd.render(pct, cp.run(pct, table))
    totals = pd.DataFrame({t.name: list(t.y) for t in fig.data}).sum(axis=1)
    assert (totals.round(6) == 100).all()                                                                  # 100% stacked really sums to 100
    empty = S(type="bar", x="region", y=[M("revenue", "sum")], filters=[F("region", "eq", "Atlantis")])
    assert "No data" in rd.render(empty, cp.run(empty, table)).layout.annotations[0].text
    bar = rd.render(S(type="bar", x="region", y=[M("revenue", "sum")]), cp.run(S(type="bar", x="region", y=[M("revenue", "sum")]), table))
    assert bar.layout.yaxis.range[0] == 0 or bar.layout.xaxis.range[0] == 0                                # bars always start at zero
