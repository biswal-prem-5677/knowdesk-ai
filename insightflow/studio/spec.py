"""A chart is data, not code: a validated, JSON-serialisable ChartSpec that is compiled to parameterised SQL and rendered."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from typing import Any

AGGS = ["sum", "avg", "median", "min", "max", "count", "distinct", "none"]
GRAINS = ["day", "week", "month", "quarter", "year", "weekday", "month_of_year", "hour"]
OPS = ["eq", "ne", "in", "not_in", "gt", "gte", "lt", "lte", "between", "contains", "not_contains", "is_null", "not_null"]
NUMBER_FORMATS = ["auto", "integer", "decimal", "percent", "currency_inr", "currency_usd", "compact"]

CHART_TYPES: dict[str, str] = {
    "bar": "Compare categories", "line": "Trend over time", "area": "Trend with volume", "scatter": "Relationship between two measures",
    "bubble": "Relationship with a third measure as size", "pie": "Share of a whole (few slices)", "donut": "Share of a whole with a total in the centre",
    "treemap": "Share of a whole across many categories", "sunburst": "Two-level share of a whole", "heatmap": "Two categories against one measure",
    "histogram": "Distribution of one measure", "box": "Distribution and outliers by group", "violin": "Distribution shape by group",
    "waterfall": "How parts add up to a change", "funnel": "Stages and drop-off", "radar": "Profile across several measures",
    "gauge": "One number against a target", "pareto": "Few causes, most of the effect (with cumulative %)", "kpi": "A single headline number",
    "table": "Exact values", "calendar_heatmap": "Daily pattern across weeks", "sankey": "Flow between two categories",
    "density2d": "Where many points cluster", "lollipop": "Ranked values, lighter than bars", "slope": "Change between two points per item",
}
TIME_TYPES = {"line", "area", "calendar_heatmap", "kpi"}


@dataclass
class Measure:
    field: str | None = None
    agg: str = "sum"
    label: str | None = None


@dataclass
class Filter:
    field: str = ""
    op: str = "eq"
    value: Any = None


@dataclass
class ChartSpec:
    type: str = "bar"
    x: str | None = None
    y: list[Measure] = field(default_factory=list)
    color: str | None = None
    x2: str | None = None
    size: Measure | None = None
    detail: str | None = None
    x_agg: str = "avg"
    time_grain: str | None = None
    filters: list[Filter] = field(default_factory=list)
    sort: str = "auto"
    top_n: int | None = None
    other_bucket: bool = False
    stack: str = "none"
    orientation: str = "auto"
    title: str | None = None
    subtitle: str | None = None
    x_title: str | None = None
    y_title: str | None = None
    palette: str = "insightflow"
    theme: str = "cream"
    number_format: str = "auto"
    show_labels: bool | None = None
    show_legend: bool | None = None
    smooth: bool = False
    trendline: bool = False
    log_y: bool = False
    bins: int | None = None
    highlight: str | None = None
    target: float | None = None

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "ChartSpec":
        d = dict(d or {})
        known = {f.name for f in fields(cls)}
        kw = {k: v for k, v in d.items() if k in known}
        kw["y"] = [Measure(**{k: v for k, v in m.items() if k in ("field", "agg", "label")}) if isinstance(m, dict) else m for m in kw.get("y") or []]
        if isinstance(kw.get("size"), dict):
            kw["size"] = Measure(**{k: v for k, v in kw["size"].items() if k in ("field", "agg", "label")})
        kw["filters"] = [Filter(**{k: v for k, v in f.items() if k in ("field", "op", "value")}) if isinstance(f, dict) else f for f in kw.get("filters") or []]
        return cls(**kw)

    def copy(self, **changes) -> "ChartSpec":
        d = self.to_dict()
        d.update(changes)
        return ChartSpec.from_dict(d)


def validate(spec: ChartSpec, table) -> list[str]:
    """Human-readable problems (empty list = valid). Field names are checked against the real columns, so nothing can be injected."""
    p: list[str] = []
    names = set(table.names)
    if spec.type not in CHART_TYPES:
        p.append(f"Unknown chart type '{spec.type}'.")
        return p
    for label, f in (("x", spec.x), ("color", spec.color), ("x2", spec.x2), ("detail", spec.detail)):
        if f and f not in names:
            p.append(f"Column '{f}' ({label}) is not in this dataset.")
    for m in spec.y + ([spec.size] if spec.size else []):
        if m.agg not in AGGS:
            p.append(f"Unknown aggregation '{m.agg}'.")
        if m.field and m.field not in names:
            p.append(f"Column '{m.field}' is not in this dataset.")
        elif m.field and m.agg in ("sum", "avg", "median") and table.kind(m.field) != "number":
            p.append(f"'{m.field}' is not numeric, so it cannot be summed or averaged. Use count or distinct.")
    for f in spec.filters:
        if f.field not in names:
            p.append(f"Filter column '{f.field}' is not in this dataset.")
        if f.op not in OPS:
            p.append(f"Unknown filter operator '{f.op}'.")
    if spec.time_grain and spec.time_grain not in GRAINS:
        p.append(f"Unknown time grain '{spec.time_grain}'.")
    if spec.time_grain and spec.x and spec.x in names and table.kind(spec.x) != "datetime":
        p.append(f"'{spec.x}' is not a date column, so it cannot be grouped by {spec.time_grain}.")
    if spec.number_format not in NUMBER_FORMATS:
        p.append("Unknown number format.")
    t = spec.type
    if t in ("histogram", "density2d") and not spec.x:
        p.append(f"A {t} needs a numeric column on x.")
    elif t not in ("histogram", "density2d", "kpi", "gauge", "table") and not spec.x:
        p.append(f"A {t} chart needs a column on x.")
    if t not in ("histogram", "table") and not spec.y:
        p.append(f"A {t} chart needs a measure on y (e.g. sum of a numeric column, or a count).")
    if t in ("scatter", "bubble", "density2d") and spec.x in names and table.kind(spec.x) != "number":
        p.append("Scatter-type charts need a numeric x column.")
    if t in ("heatmap", "sankey") and not (spec.x2 or spec.color):
        p.append(f"A {t} needs a second category (x2 or color).")
    if t in ("scatter", "bubble") and spec.detail and not spec.y:
        p.append("Add a y measure.")
    if t == "bubble" and not spec.size:
        p.append("A bubble chart needs a size measure.")
    return p
