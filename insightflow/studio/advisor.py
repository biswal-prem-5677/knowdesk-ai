"""Chart advisor: says when another chart would communicate the insight better, and what the chart is missing.

Every suggestion carries a one-click `patch` (ChartSpec fields to change) so the chat can apply it on request.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .compile import Result
from .spec import ChartSpec, Measure
from .table import DataTable

BUSINESS = ("profit", "margin", "quantity", "units", "cost", "discount", "orders", "price", "revenue", "sales", "amount")


@dataclass
class Advice:
    kind: str                 # better_chart | missing | enhance | warning
    title: str
    why: str
    patch: dict | None = None
    priority: int = 3         # 1 = most important


def advise(spec: ChartSpec, res: Result, table: DataTable, max_items: int = 4) -> list[Advice]:
    out: list[Advice] = []
    d, t = res.data, spec.type
    n_x = int(d["x"].nunique()) if "x" in d.columns else 0
    ycols = [c for c in d.columns if c.startswith("y")]
    y0 = d["y0"] if "y0" in d.columns else pd.Series(dtype=float)
    additive = bool(spec.y) and spec.y[0].agg in ("sum", "count")
    x_is_time = res.x_kind == "datetime"

    if t in ("pie", "donut") and n_x > 6:
        out.append(Advice("better_chart", f"A bar chart would read better than {n_x} slices",
                          "People compare lengths on a shared baseline much more accurately than angles, and slices beyond about six become hard to tell apart.",
                          {"type": "bar", "top_n": 8, "other_bucket": additive, "sort": "y_desc"}, 1))
    if t in ("pie", "donut") and len(y0) and (y0 < 0).any():
        out.append(Advice("better_chart", "Pie charts cannot show negative values", "Some values are negative, so slices would mislead. A bar chart shows them honestly.", {"type": "bar"}, 1))
    if t in ("line", "area") and not x_is_time and res.grain not in ("weekday", "month_of_year", "hour"):
        out.append(Advice("better_chart", "These categories have no natural order, so a line implies a trend that is not there",
                          "Lines connect points in sequence. For unordered categories bars are the honest choice.", {"type": "bar"}, 1))
    if t == "bar" and x_is_time and n_x > 24:
        out.append(Advice("better_chart", "A line shows this many time points more clearly", f"{n_x} bars become a dense wall. A line shows direction and turning points.", {"type": "line"}, 2))
    if t in ("bar", "lollipop") and n_x > 15 and not spec.top_n:
        out.append(Advice("enhance", f"Focus on the top 10 of {n_x}", "Long tails bury the message. Show the leaders and group the rest as 'Other' so the total still adds up.",
                          {"top_n": 10, "other_bucket": additive}, 2))
    if t in ("line", "area") and len(spec.y) == 1 and not spec.trendline and n_x >= 8 and not spec.color:
        out.append(Advice("enhance", "Add a trend line", "A fitted line separates the direction from week-to-week noise, so the headline is visible at a glance.", {"trendline": True}, 3))
    if t in ("line", "area", "bar") and spec.time_grain == "day" and n_x > 200:
        out.append(Advice("enhance", "Group by week for a calmer picture", f"{n_x} daily points are noisy. Weekly totals keep the pattern and drop the jitter.", {"time_grain": "week"}, 2))
    if t in ("scatter", "bubble") and "x" in d.columns and "y0" in d.columns and len(d) >= 8:
        r = float(np.corrcoef(d["x"].astype(float), d["y0"].astype(float))[0, 1]) if d["x"].nunique() > 2 else 0.0
        if abs(r) >= 0.5 and not spec.trendline:
            out.append(Advice("enhance", f"Add a trend line: the relationship is {'strong' if abs(r) >= 0.7 else 'moderate'} (r = {r:.2f})",
                              "The fitted line makes the direction and strength obvious. Remember it shows association, not cause.", {"trendline": True}, 2))
        if len(d) > 3000 and not spec.detail:
            out.append(Advice("better_chart", "Thousands of overlapping points hide the pattern", "A density chart shows where the points cluster instead of drawing a solid blob.", {"type": "density2d"}, 1))
    if t in ("bar", "area") and spec.color and spec.stack != "none" and int(d["color"].nunique()) > 6:
        out.append(Advice("warning", f"{int(d['color'].nunique())} stacked series is too many to read", "Only the bottom series has a common baseline. Show the top few and group the rest.", {"top_n": 8}, 2))
    if len(spec.y) > 1 and len(ycols) > 1:
        mx = [float(d[c].abs().max()) for c in ycols if d[c].notna().any()]
        if mx and min(mx) > 0 and max(mx) / min(mx) > 20 and t in ("bar", "line", "area"):
            out.append(Advice("warning", "The measures are on very different scales", "The small one is flattened next to the big one. Use separate charts, or compare them as an index.", None, 2))
    if t in ("bar", "lollipop", "pie", "donut") and table.dates and not x_is_time and res.grain is None:
        dc = table.dates[0]
        out.append(Advice("missing", f"Add the time view: is this rising or falling?", f"This chart is a snapshot. The same measure by month of '{dc}' shows the direction.",
                          {"type": "line", "x": dc, "time_grain": "month", "color": None, "top_n": None}, 3))
    if spec.y and spec.y[0].field:
        cands = [m for m in table.measures if m != spec.y[0].field and not any(mm.field == m for mm in spec.y)]
        pick = next((m for w in BUSINESS for m in cands if w in m.lower()), cands[0] if cands else None)
        if pick and t in ("bar", "line", "lollipop") and len(spec.y) == 1 and not spec.color:
            out.append(Advice("missing", f"Add '{pick}' alongside", f"One measure rarely tells the whole story. '{pick}' for the same groups shows whether {spec.y[0].field} is also converting into results.",
                              {"y": [m for m in [spec.y[0].to_dict() if hasattr(spec.y[0], 'to_dict') else spec.y[0].__dict__, {"field": pick, "agg": spec.y[0].agg}]]}, 3))
    if spec.x and spec.x in table.columns and table.columns[spec.x].missing_pct > 10:
        out.append(Advice("warning", f"{table.columns[spec.x].missing_pct:.0f}% of '{spec.x}' is blank", "Those rows are left out of this chart, so totals may look smaller than they are. Consider cleaning or labelling them.", None, 2))
    if t == "histogram" and "x" in d.columns and len(d) > 30:
        sk = float(pd.Series(d["x"]).astype(float).skew())
        if abs(sk) > 2:
            out.append(Advice("better_chart", "The distribution is heavily skewed", f"A few extreme values (skew {sk:.1f}) stretch the axis. A box plot shows the typical range and flags the outliers separately.", {"type": "box"}, 2))
    if t == "pareto" and len(y0) >= 5:
        share = float(y0.head(max(1, int(len(y0) * 0.2))).sum() / y0.sum())
        if share < 0.5:
            out.append(Advice("warning", "This is not a Pareto-style pattern", f"The top 20% contribute only {share:.0%} of the total, so there is no 'vital few' to focus on.", None, 3))
    if t == "sankey" and len(d) > 40:
        out.append(Advice("enhance", "Too many flows to follow", "Show the largest flows and group the rest.", {"top_n": 15, "other_bucket": additive}, 2))
    if t in ("bar", "lollipop") and spec.sort == "none" and not x_is_time:
        out.append(Advice("enhance", "Sort the bars", "Sorted bars make the ranking visible instantly.", {"sort": "y_desc"}, 3))
    out.sort(key=lambda a: a.priority)
    return out[:max_items]
