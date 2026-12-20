"""Plain-English chart commands -> ChartSpec (create) or ChartSpec edits (modify). Offline, deterministic, inspectable.

An optional LLM can use the same ChartSpec schema, but this layer already handles the common requests without any AI.
"""
from __future__ import annotations

import difflib
import re
from dataclasses import dataclass, field

from . import palettes as P
from .spec import CHART_TYPES, GRAINS, ChartSpec, Filter, Measure
from .table import DataTable

TYPE_WORDS = sorted([
    ("100% stacked", ("bar", {"stack": "percent"})), ("stacked bar", ("bar", {"stack": "stacked"})), ("stacked area", ("area", {"stack": "stacked"})),
    ("horizontal bar", ("bar", {"orientation": "h"})), ("column", ("bar", {"orientation": "v"})), ("bar", ("bar", {})), ("line", ("line", {})), ("area", ("area", {})),
    ("scatter", ("scatter", {})), ("bubble", ("bubble", {})), ("donut", ("donut", {})), ("doughnut", ("donut", {})), ("pie", ("pie", {})), ("treemap", ("treemap", {})),
    ("tree map", ("treemap", {})), ("sunburst", ("sunburst", {})), ("heatmap", ("heatmap", {})), ("heat map", ("heatmap", {})), ("histogram", ("histogram", {})),
    ("box plot", ("box", {})), ("boxplot", ("box", {})), ("box", ("box", {})), ("violin", ("violin", {})), ("waterfall", ("waterfall", {})), ("funnel", ("funnel", {})),
    ("radar", ("radar", {})), ("spider", ("radar", {})), ("gauge", ("gauge", {})), ("pareto", ("pareto", {})), ("kpi", ("kpi", {})), ("big number", ("kpi", {})),
    ("table", ("table", {})), ("calendar", ("calendar_heatmap", {})), ("sankey", ("sankey", {})), ("flow", ("sankey", {})), ("density", ("density2d", {})),
    ("contour", ("density2d", {})), ("lollipop", ("lollipop", {})), ("slope", ("slope", {}))], key=lambda x: -len(x[0]))
AMBIGUOUS = {"area", "table", "flow", "box", "density", "calendar", "line", "bar", "column", "slope"}
AGG_WORDS = [("number of", "count"), ("how many", "count"), ("count", "count"), ("unique", "distinct"), ("distinct", "distinct"), ("average", "avg"), ("avg", "avg"), ("mean", "avg"),
             ("median", "median"), ("maximum", "max"), ("highest", "max"), ("max", "max"), ("minimum", "min"), ("lowest", "min"), ("min", "min"), ("total", "sum"), ("sum", "sum")]
GRAIN_WORDS = {"daily": "day", "by day": "day", "per day": "day", "weekly": "week", "by week": "week", "per week": "week", "monthly": "month", "by month": "month", "per month": "month",
               "each month": "month", "quarterly": "quarter", "by quarter": "quarter", "yearly": "year", "annual": "year", "annually": "year", "by year": "year", "per year": "year",
               "each year": "year", "day of the week": "weekday", "day of week": "weekday", "weekday": "weekday", "month of year": "month_of_year", "seasonal": "month_of_year", "hourly": "hour", "by hour": "hour"}
CONCEPTS = {"sales": ["revenue", "sales", "amount", "turnover", "total"], "revenue": ["revenue", "sales", "amount", "turnover"], "income": ["revenue", "income", "amount"],
            "profit": ["profit", "margin"], "quantity": ["quantity", "qty", "units"], "units": ["units", "quantity", "qty"], "price": ["price", "rate"], "cost": ["cost", "expense"],
            "spend": ["spend", "cost", "amount"]}
SUFFIXES = {"id", "name", "code", "number", "no", "key", "ref", "uid"}
STOP = {"chart", "graph", "show", "revenue", "please", "which", "should", "would", "number", "between", "against", "distribution", "relationship"}
RATE_WORDS = ("price", "rate", "ratio", "pct", "percent", "margin", "score", "age", "temp", "avg", "average", "discount_rate", "rating")
MONTHS = {m: i + 1 for i, m in enumerate(["january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december"])}


@dataclass
class Parsed:
    spec: ChartSpec | None = None
    kind: str = "none"                # create | modify | none
    changes: list[str] = field(default_factory=list)
    error: str | None = None


def default_agg(col: str) -> str:
    return "avg" if any(w in col.lower() for w in RATE_WORDS) else "sum"


class ChartParser:
    def __init__(self, table: DataTable):
        self.t = table
        self._pats = {c: self._pat(c) for c in table.names}
        self._vals: dict[str, tuple[str, str]] | None = None

    @staticmethod
    def _pat(name: str) -> str | None:
        words = [w.lower() for w in re.findall(r"[A-Za-z0-9]+", re.sub(r"([a-z])([A-Z])", r"\1 \2", name))]
        if not words or len("".join(words)) < 3:
            return None
        join = lambda ws: r"[\s_\-]*".join(re.escape(w) for w in ws)  # noqa: E731
        alts = [join(words)]
        if len(words) > 1 and words[-1] in SUFFIXES and len("".join(words[:-1])) >= 4:
            alts.append(join(words[:-1]))                                      # customer_id also answers to "customer(s)"
        return r"(?<![a-z0-9])(?:" + "|".join(alts) + r")(?:s|es)?(?![a-z0-9])"

    # ------------------------------------------------------------------ mentions
    def find_cols(self, text: str) -> list[tuple[str, int, int]]:
        hits = []
        for c, p in self._pats.items():
            if p:
                for m in re.finditer(p, text):
                    hits.append((c, m.start(), m.end()))
        hits.sort(key=lambda h: (-(h[2] - h[1]), h[1]))
        chosen: list[tuple[str, int, int]] = []
        for h in hits:
            if all(h[2] <= c[1] or h[1] >= c[2] for c in chosen):
                chosen.append(h)
        for w, syn in CONCEPTS.items():                                   # "sales" -> the revenue-like column
            for m in re.finditer(rf"(?<![a-z0-9]){w}(?![a-z0-9])", text):
                if all(m.end() <= c[1] or m.start() >= c[2] for c in chosen):
                    col = next((x for s in syn for x in self.t.measures if s in x.lower()), None)
                    if col:
                        chosen.append((col, m.start(), m.end()))
        norm = {re.sub(r"[^a-z0-9]", "", c.lower()): c for c in self.t.names}
        for m in re.finditer(r"[a-z]{5,}", text):
            if m.group() in STOP or any(m.start() >= c[1] and m.end() <= c[2] for c in chosen) or m.group() in {t[0] for t in TYPE_WORDS}:
                continue
            close = difflib.get_close_matches(m.group(), list(norm), n=1, cutoff=0.86)
            if close:
                chosen.append((norm[close[0]], m.start(), m.end()))
        return sorted(chosen, key=lambda h: h[1])

    def values_index(self) -> dict[str, tuple[str, str]]:
        if self._vals is None:
            idx: dict[str, tuple[str, str]] = {}
            for c in self.t.dimensions:
                for v in self.t.values(c, 200):
                    if len(v) >= 3 and v.lower() not in idx:
                        idx[v.lower()] = (c, v)
            self._vals = dict(sorted(idx.items(), key=lambda kv: -len(kv[0])))
        return self._vals

    def find_values(self, text: str, exclude_spans: list[tuple[int, int]] = ()) -> list[tuple[str, str, int]]:
        out, used = [], list(exclude_spans)
        for low, (c, v) in self.values_index().items():
            for m in re.finditer(rf"(?<![a-z0-9]){re.escape(low)}(?![a-z0-9])", text):
                if all(m.end() <= u[0] or m.start() >= u[1] for u in used):
                    out.append((c, v, m.start()))
                    used.append((m.start(), m.end()))
        return sorted(out, key=lambda o: o[2])

    # ------------------------------------------------------------------ small detectors
    @staticmethod
    def detect_type(t: str):
        for word, res in TYPE_WORDS:
            if word in AMBIGUOUS:
                ok = re.search(rf"\b{re.escape(word)}\s+(?:chart|graph|plot|diagram|view)\b", t) or re.search(rf"\b(?:as|into|to|use|make|draw|show|plot|create|build|give me)\s+(?:me\s+)?(?:an?\s+|the\s+)?(?:\w+\s+){{0,2}}?{re.escape(word)}\b", t)
            else:
                ok = re.search(rf"(?<![a-z]){re.escape(word)}(?![a-z])", t)
            if ok:
                return res
        return None

    @staticmethod
    def detect_agg(t: str):
        for w, a in AGG_WORDS:
            if re.search(rf"\b{re.escape(w)}\b", t):
                return a
        return None

    @staticmethod
    def detect_grain(t: str):
        for w, g in sorted(GRAIN_WORDS.items(), key=lambda kv: -len(kv[0])):
            if re.search(rf"\b{re.escape(w)}\b", t):
                return g
        return None

    @staticmethod
    def detect_topn(t: str):
        m = re.search(r"\b(top|best|biggest|largest|highest|bottom|worst|lowest|smallest|first)\s+(\d+)\b", t) or re.search(r"\b(\d+)\s+(best|top|biggest|largest|worst|lowest|smallest)\b", t)
        if not m:
            return None, False
        g = m.groups()
        word, n = (g[0], g[1]) if g[0].isalpha() else (g[1], g[0])
        return int(n), word in ("bottom", "worst", "lowest", "smallest")

    def _date_filters(self, t: str) -> list[Filter]:
        if not self.t.dates:
            return []
        dc = self.t.dates[0]
        m = re.search(r"\b(" + "|".join(MONTHS) + r")\s+((?:19|20)\d{2})\b", t)
        if m:
            import calendar
            mo, y = MONTHS[m.group(1)], int(m.group(2))
            return [Filter(dc, "between", [f"{y}-{mo:02d}-01", f"{y}-{mo:02d}-{calendar.monthrange(y, mo)[1]}"])]
        m = re.search(r"\b(since|from|after|before|until|through|in|during|for|of|only|just)\s+((?:19|20)\d{2})\b", t)
        if not m:
            return []
        w, y = m.group(1), m.group(2)
        if w in ("since", "from", "after"):
            return [Filter(dc, "gte", f"{y}-01-01")]
        if w in ("before", "until", "through"):
            return [Filter(dc, "lte", f"{y}-12-31")]
        return [Filter(dc, "between", [f"{y}-01-01", f"{y}-12-31"])]

    def _numeric_filters(self, t: str, cols) -> list[Filter]:
        out = []
        for c, s, e in cols:
            if self.t.kind(c) != "number":
                continue
            tail = t[e:e + 40]
            m = re.match(r"\s*between\s+([\d,\.]+)\s+and\s+([\d,\.]+)", tail)
            if m:
                out.append(Filter(c, "between", [float(m.group(1).replace(",", "")), float(m.group(2).replace(",", ""))]))
                continue
            m = re.match(r"\s*(?:is\s+)?(>=|<=|>|<|=|over|under|above|below|more than|less than|greater than|at least|at most|equals?)\s*(-?[\d,]*\.?\d+)", tail)
            if m:
                op = {">=": "gte", "<=": "lte", ">": "gt", "<": "lt", "=": "eq", "over": "gt", "above": "gt", "more than": "gt", "greater than": "gt", "under": "lt", "below": "lt", "less than": "lt",
                      "at least": "gte", "at most": "lte", "equal": "eq", "equals": "eq"}[m.group(1)]
                out.append(Filter(c, op, float(m.group(2).replace(",", ""))))
        return out

    def _filters(self, t: str, cols) -> list[Filter]:
        spans = [(s, e) for _, s, e in cols]
        fl: dict[str, list[str]] = {}
        for c, v, _ in self.find_values(t, spans):
            fl.setdefault(c, []).append(v)
        out = [Filter(c, "in" if len(v) > 1 else "eq", v if len(v) > 1 else v[0]) for c, v in fl.items()]
        return out + self._date_filters(t) + self._numeric_filters(t, cols)

    # ------------------------------------------------------------------ create
    def parse_create(self, text: str) -> Parsed:
        t = text.lower().strip().rstrip("?.!")
        cols = self.find_cols(t)
        if not cols:
            return Parsed(error="I could not find any of your columns in that. Your columns are: " + ", ".join(self.t.names[:14]) + ("…" if len(self.t.names) > 14 else "") + ".")
        kinds = {c: self.t.kind(c) for c, _, _ in cols}
        ctype, extras = self.detect_type(t) or (None, {})
        agg, grain = self.detect_agg(t), self.detect_grain(t)
        top_n, bottom = self.detect_topn(t)
        by = re.search(r"\b(by|per|across|for each|grouped by|broken down by|split by|segmented by|over)\b", t)
        pos = by.start() if by else None
        nums = [c for c, s, _ in cols if kinds[c] == "number"]
        before = [c for c, s, _ in cols if kinds[c] == "number" and (pos is None or s < pos)] or nums
        dims = [c for c, _, _ in cols if kinds[c] in ("category", "boolean", "id", "text")]
        dates = [c for c, _, _ in cols if kinds[c] == "datetime"]
        measures = list(dict.fromkeys(before))
        rel = re.search(r"\b(vs\.?|versus|against|relationship between|correlat\w*|related to|relate)\b", t)
        dist = re.search(r"\b(distribution|histogram|spread|distributed|range of)\b", t)
        share = re.search(r"\b(share|proportion|composition|makes? up|percentage of|% of|breakdown)\b", t)
        trend = re.search(r"\b(trend|over time|timeline|growth|time series)\b", t) or grain
        spec = ChartSpec()
        notes = []
        if dist and (measures or dims) and not rel:
            if measures:
                spec = ChartSpec(type="histogram", x=measures[0])
            else:
                spec = ChartSpec(type="bar", x=dims[0], y=[Measure(None, "count")])
        elif (rel or ctype in ("scatter", "bubble", "density2d")) and len(nums) >= 2:
            x, y = nums[0], nums[1]
            if dims and ctype != "density2d":
                a = agg or default_agg(y)
                spec = ChartSpec(type=ctype or "scatter", x=x, detail=dims[0], x_agg=agg or default_agg(x), y=[Measure(y, a)])
                if (ctype or "scatter") == "bubble" and len(nums) >= 3:
                    spec.size = Measure(nums[2], default_agg(nums[2]))
            else:
                spec = ChartSpec(type=ctype or "scatter", x=x, y=[Measure(y, "none")])
                if dims:
                    spec.color = dims[0]
        elif dates or (trend and self.t.dates):
            x = dates[0] if dates else self.t.dates[0]
            ms = [Measure(m, agg or default_agg(m)) for m in measures] or [Measure(None, "count")]
            spec = ChartSpec(type=ctype or "line", x=x, time_grain=grain if grain in GRAINS else None, y=ms, color=dims[0] if dims else None)
            if grain in ("weekday", "month_of_year", "hour") and not ctype:
                spec.type = "bar"
        elif ctype in ("kpi", "gauge") and measures:
            spec = ChartSpec(type=ctype, y=[Measure(measures[0], agg or default_agg(measures[0]))])
        elif dims:
            x, rest = dims[0], dims[1:]
            if agg == "count" and kinds[x] in ("category", "id", "text") and re.search(r"\b(number of|how many|unique|distinct)\b", t) and not measures:
                ms = [Measure(x, "distinct")]
                x = rest[0] if rest else x
                rest = rest[1:]
            else:
                ms = [Measure(m, agg or default_agg(m)) for m in measures] or [Measure(None, "count")]
            default = ctype or ("donut" if share and self.t.columns[x].n_unique <= 6 else "treemap" if share else "bar")
            spec = ChartSpec(type=default, x=x, y=ms)
            if default in ("heatmap", "sankey", "sunburst", "treemap") and rest:
                spec.x2 = rest[0]
            elif rest:
                spec.color = rest[0]
        elif measures:
            spec = ChartSpec(type="histogram", x=measures[0])
            notes.append("Only one numeric column was mentioned, so this shows how its values are distributed.")
        if spec.type == "histogram" and not spec.x:
            return Parsed(error="Which numeric column should I show the distribution of?")
        for k, v in extras.items():
            setattr(spec, k, v)
        if top_n:
            spec.top_n, spec.sort = top_n, "y_asc" if bottom else "y_desc"
            spec.other_bucket = False
        spec.filters = self._filters(t, cols)
        changes = notes + [f"Filter: {f.field} {f.op} {f.value}" for f in spec.filters]
        return Parsed(spec, "create", changes)

    # ------------------------------------------------------------------ modify
    def parse_modify(self, text: str, cur: ChartSpec) -> Parsed:
        t = text.lower().strip().rstrip("?.!").replace("colour", "color")
        s = cur.copy()
        ch: list[str] = []
        cols = self.find_cols(t)
        spans = [(a, b) for _, a, b in cols]

        if re.search(r"\b(clear|remove|reset|drop)\s+(all\s+|the\s+)?filters?\b", t):
            s.filters = []
            ch.append("Removed all filters")
        ty = self.detect_type(t)
        if ty and (re.search(r"\b(make|change|turn|convert|switch|show|display|plot|draw|use|try|instead|into|as)\b", t)) and not re.search(rf"\b(add|remove|hide|show)\s+(?:a\s+)?(?:data\s+)?(labels?|legend|trend)", t):
            s.type = ty[0]
            for k, v in ty[1].items():
                setattr(s, k, v)
            ch.append(f"Chart type → {ty[0]}")
        m = re.search(r"\b(?:sort|order|rank)\b.*?\b(desc\w*|high(?:est)? to low(?:est)?|largest first|biggest first|highest first|asc\w*|low(?:est)? to high(?:est)?|smallest first|lowest first|alphabetical\w*)\b", t) or \
            re.search(r"\b(descending|ascending|alphabetically)\b", t)
        if m:
            w = m.group(1)
            s.sort = "x_asc" if w.startswith("alpha") else ("y_asc" if w.startswith(("asc", "low", "small")) else "y_desc")
            ch.append(f"Sorted {'ascending' if s.sort == 'y_asc' else 'alphabetically' if s.sort == 'x_asc' else 'descending'}")
        n, bottom = self.detect_topn(t)
        m2 = re.search(r"\b(?:only|just|limit(?: to)?|show)\s+(?:the\s+)?(\d+)\b(?!\s*(?:%|percent|days|months|years))", t) if not n else None
        if n or m2:
            s.top_n = n or int(m2.group(1))
            s.sort = "y_asc" if bottom else "y_desc"
            ch.append(f"{'Bottom' if bottom else 'Top'} {s.top_n}")
        if re.search(r"\b(group|combine|bucket)\b.*\b(rest|others?|remaining)\b|\bother bucket\b|\bshow (the )?rest as other\b", t):
            s.other_bucket = True
            ch.append("Grouped the rest as 'Other'")
        elif re.search(r"\b(hide|remove|no)\b.*\bother\b", t):
            s.other_bucket = False
        g = self.detect_grain(t)
        if g and self.t.dates:
            s.time_grain = g
            if not s.x or self.t.kind(s.x) != "datetime":
                s.x = self.t.dates[0]
                if s.type in ("pie", "donut", "treemap"):
                    s.type = "line"
            ch.append(f"Grouped by {g.replace('_', ' ')}")
        if re.search(r"\b(100\s?%|percent(age)?)\s*stack|\bstack\w*\s+(to\s+)?100", t):
            s.stack = "percent"; ch.append("100% stacked")
        elif re.search(r"\bunstack|side by side|grouped bars?|\bgroup(ed)? (the )?bars\b", t):
            s.stack = "none"; ch.append("Unstacked")
        elif re.search(r"\bstack(ed)?\b", t):
            s.stack = "stacked"; ch.append("Stacked")
        if re.search(r"\bhorizontal\b", t):
            s.orientation = "h"; ch.append("Horizontal")
        elif re.search(r"\bvertical\b", t):
            s.orientation = "v"; ch.append("Vertical")
        if re.search(r"\b(add|show|include|with)\s+(a\s+)?(trend\s?line|regression|line of best fit)\b|\btrend\s?line\b(?!.*\b(remove|hide|without)\b)", t) and not re.search(r"\b(remove|hide|without|no)\s+(the\s+)?trend", t):
            s.trendline = True; ch.append("Added a trend line")
        elif re.search(r"\b(remove|hide|without|no)\s+(the\s+)?trend", t):
            s.trendline = False; ch.append("Removed the trend line")
        if re.search(r"\b(show|add|display|turn on)\b.*\b(data\s+)?labels?\b|\bvalues on\b", t):
            s.show_labels = True; ch.append("Data labels on")
        elif re.search(r"\b(hide|remove|no|turn off)\b.*\b(data\s+)?labels?\b", t):
            s.show_labels = False; ch.append("Data labels off")
        if re.search(r"\b(hide|remove|no|turn off)\b.*\blegend\b", t):
            s.show_legend = False; ch.append("Legend hidden")
        elif re.search(r"\b(show|add|turn on)\b.*\blegend\b", t):
            s.show_legend = True; ch.append("Legend shown")
        if re.search(r"\blog(arithmic)?\s+(scale|axis)\b|\buse log\b", t):
            s.log_y = True; ch.append("Log scale")
        elif re.search(r"\blinear\s+(scale|axis)\b", t):
            s.log_y = False; ch.append("Linear scale")
        if re.search(r"\bsmooth\w*\b", t):
            s.smooth = True; ch.append("Smoothed lines")
        elif re.search(r"\bstraight lines?\b", t):
            s.smooth = False
        m = re.search(r"\bsubtitle\s+(?:to\s+|as\s+)?[\"“']?(.+?)[\"”']?\s*$", t)
        if m:
            s.subtitle = text[t.index(m.group(1)):t.index(m.group(1)) + len(m.group(1))]; ch.append("Subtitle updated")
        else:
            m = re.search(r"\b(?:set\s+)?title\s+(?:it\s+|to\s+|as\s+)?[\"“']?(.+?)[\"”']?\s*$", t) or re.search(r"\bcall (?:it|this chart|the chart)\s+[\"“']?(.+?)[\"”']?\s*$", t)
            if m and len(m.group(1)) > 1:
                i = t.index(m.group(1))
                s.title = text.strip().rstrip("?.!")[i:i + len(m.group(1))]; ch.append(f"Title → {s.title}")
        th = next((n_ for w, n_ in (("dark", "dark"), ("night", "dark"), ("print", "print"), ("black and white", "print"), ("grayscale", "print"), ("white background", "light"), ("light theme", "light"), ("cream", "cream")) if re.search(rf"\b{w}\b", t)), None)
        if th:
            s.theme = th; ch.append(f"Theme → {th}")
        if re.search(r"\b(colou?r|palette|scheme|theme|use|make|switch|change|paint)\b", t):
            for w, name in P.WORDS.items():
                if re.search(rf"\b{re.escape(w)}\b", t) and not any(w in v.lower() for _, v, _ in self.find_values(t, spans)):
                    s.palette = name; ch.append(f"Palette → {name.replace('_', ' ')}"); break
            else:
                for name in P.PALETTES:
                    if name.replace("_", " ") in t:
                        s.palette = name; ch.append(f"Palette → {name.replace('_', ' ')}"); break
        fmt_ = next((f for pat, f in ((r"\b(rupees?|inr|₹)\b", "currency_inr"), (r"\b(dollars?|usd|\$)", "currency_usd"), (r"\bpercent(age)?s?\b|%(?!\s*stack)", "percent"), (r"\b(compact|short numbers|thousands|millions)\b", "compact"),
                                        (r"\b(whole numbers|integers?)\b", "integer"), (r"\bdecimals?\b", "decimal")) if re.search(pat, t) and re.search(r"\b(show|format|display|in|as|use)\b", t) and not re.search(r"\bstack", t)), None)
        if fmt_ and not n:
            s.number_format = fmt_; ch.append(f"Numbers → {fmt_.replace('_', ' ')}")
        m = re.search(r"\b(?:add|set|draw|show)\s+(?:a\s+)?target(?:\s+line)?\s+(?:at|of|to|=)?\s*(-?[\d,]*\.?\d+)", t)
        if m:
            s.target = float(m.group(1).replace(",", "")); ch.append(f"Target line at {s.target:,.0f}")
        elif re.search(r"\b(remove|hide)\s+(the\s+)?target\b", t):
            s.target = None
        m = re.search(r"\b(\d+)\s+bins\b", t)
        if m:
            s.bins = int(m.group(1)); ch.append(f"{s.bins} bins")
        m = re.search(r"\bhighlight\s+(.+)$", t)
        if m:
            vals = self.find_values(m.group(1))
            s.highlight = vals[0][1] if vals else m.group(1).strip().title(); ch.append(f"Highlighted {s.highlight}")
        elif re.search(r"\b(remove|clear)\s+(the\s+)?highlight", t):
            s.highlight = None
        # measures and dimensions
        m = re.search(r"\b(?:use|show|switch to|change to|make it|calculate)\s+(?:the\s+)?(average|mean|total|sum|median|count|maximum|max|minimum|min)\b", t)
        if m and s.y:
            a = {"average": "avg", "mean": "avg", "total": "sum", "sum": "sum", "median": "median", "count": "count", "maximum": "max", "max": "max", "minimum": "min", "min": "min"}[m.group(1)]
            for me in s.y:
                me.agg = a if me.field or a == "count" else "count"
            ch.append(f"Measure → {m.group(1)}")
        for c, a, b in cols:
            pre = t[max(0, a - 38):a]
            k = self.t.kind(c)
            if k == "number" and re.search(r"\b(add|include|also show|plus|and also|along with)\s+(?:the\s+)?$", pre) and not any(me.field == c for me in s.y):
                s.y = s.y + [Measure(c, s.y[0].agg if s.y and s.y[0].field else default_agg(c))]
                ch.append(f"Added measure {c}")
            elif k == "number" and re.search(r"\b(?:change|switch|replace)\s+(?:the\s+)?(?:measure|metric|value|y(?:\s+axis)?)\s+(?:to\s+)?$|\bshow\s+$", pre) and re.search(r"instead|(?:measure|metric|value|y)", pre + t[b:b + 20]):
                s.y = [Measure(c, s.y[0].agg if s.y and s.y[0].field else default_agg(c))]
                ch.append(f"Measure → {c}")
            elif re.search(r"\b(colou?r|split|break\s?down|group|segment|stack)\w*\s+(?:it\s+|this\s+|the\s+chart\s+)?by\s+$", pre) and k in ("category", "boolean", "id"):
                s.color = c; ch.append(f"Colour by {c}")
            elif re.search(r"\b(?:change|set|use|switch)\s+(?:the\s+)?(?:x|axis|category|dimension|grouping)(?:\s+axis)?\s+(?:to\s+)?$|\bby\s+$", pre) and re.search(r"instead|change|switch|set|use", t) and k in ("category", "boolean", "datetime", "id"):
                s.x = c
                if k != "datetime":
                    s.time_grain = None
                ch.append(f"X axis → {c}")
        if re.search(r"\b(remove|clear|no)\s+(the\s+)?(colou?r|split|grouping|series)\b", t):
            s.color = None; ch.append("Removed the colour split")
        # filters
        neg = re.search(r"\b(exclude|remove|without|except|hide|drop|not)\b", t)
        vals = [v for v in self.find_values(t, spans)]
        if vals and not (neg and re.search(r"\b(labels?|legend|trend|filters?|colou?r|highlight|target|other)\b", t) and not re.search(r"\b(exclude|without|except)\b", t)):
            groups: dict[str, list[str]] = {}
            for c, v, _ in vals:
                groups.setdefault(c, []).append(v)
            for c, v in groups.items():
                op = ("not_in" if len(v) > 1 else "ne") if neg else ("in" if len(v) > 1 else "eq")
                s.filters = [f for f in s.filters if f.field != c] + [Filter(c, op, v if len(v) > 1 else v[0])]
                ch.append(f"Filter: {c} {'excluding' if neg else 'only'} {', '.join(v)}")
        for f in self._date_filters(t) + self._numeric_filters(t, cols):
            s.filters = [x for x in s.filters if x.field != f.field] + [f]
            ch.append(f"Filter: {f.field} {f.op} {f.value}")
        if not ch:
            return Parsed(error="I did not understand what to change. Try things like: 'make it a donut', 'top 5', 'only East', 'sort descending', 'by month', 'add a trend line', 'use blue colours', 'title it Revenue by region'.")
        return Parsed(s, "modify", ch)

    # ------------------------------------------------------------------ entry
    def parse(self, text: str, current: ChartSpec | None) -> Parsed:
        t = text.lower()
        creating = bool(re.search(r"\b(show|plot|chart|graph|visuali[sz]e|draw|create|build|make me|give me|display|compare|break\s?down|distribution of|trend of)\b", t)) and bool(self.find_cols(t))
        if current is not None:
            mod = self.parse_modify(text, current)
            wants_new = creating and re.search(r"\b(new|another|different|fresh|instead of that)\b|\b(show|plot|chart|graph|visuali[sz]e|draw|compare)\s+(?:me\s+)?(?:the\s+)?(?:average |total |median |number of |count of )?[a-z]", t) and \
                re.search(r"\b(by|per|vs\.?|versus|over time|across|distribution|trend)\b", t) and not re.search(r"\b(it|this|that)\b", t.split("by")[0] if "by" in t else t)
            if wants_new:
                created = self.parse_create(text)
                if created.spec is not None:
                    return created
            if mod.spec is not None:
                return mod
            if creating:
                return self.parse_create(text)
            return mod
        has_verb = bool(re.search(r"\b(show|plot|chart|graph|visuali[sz]e|draw|display|compare|distribution of|trend of|break\s?down)\b", t))
        return self.parse_create(text) if self.find_cols(t) or creating or has_verb else Parsed(error="Tell me what to chart, for example: 'revenue by month' or 'top 10 products by profit'.")
