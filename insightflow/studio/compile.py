"""ChartSpec -> parameterised, read-only SQL -> tidy DataFrame with standard column names (x, color, x2, y0.., size)."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .spec import TIME_TYPES, ChartSpec, Filter, Measure
from .table import DataTable

RAW_TYPES = {"histogram", "box", "violin", "density2d"}
PART_SQL = {"day": "CAST(date_trunc('day', {c}) AS DATE)", "week": "CAST(date_trunc('week', {c}) AS DATE)", "month": "CAST(date_trunc('month', {c}) AS DATE)",
            "quarter": "CAST(date_trunc('quarter', {c}) AS DATE)", "year": "CAST(date_trunc('year', {c}) AS DATE)",
            "weekday": "dayname({c})", "month_of_year": "monthname({c})", "hour": "hour({c})"}
PART_ORDER = {"weekday": "isodow({c})", "month_of_year": "month({c})"}
MAX_POINTS = 50_000


@dataclass
class Result:
    data: pd.DataFrame
    sql: str
    notes: list[str] = field(default_factory=list)
    x_label: str = ""
    y_labels: list[str] = field(default_factory=list)
    color_label: str = ""
    grain: str | None = None
    x_kind: str = "category"
    raw: bool = False


def qid(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def agg_sql(m: Measure) -> str:
    f = qid(m.field) if m.field else "*"
    return {"sum": f"SUM({f})", "avg": f"AVG({f})", "median": f"MEDIAN({f})", "min": f"MIN({f})", "max": f"MAX({f})", "count": f"COUNT({f})",
            "distinct": f"COUNT(DISTINCT {f})", "none": f}[m.agg]


def label_for(m: Measure) -> str:
    if m.label:
        return m.label
    if not m.field:
        return "Count of rows"
    if m.agg == "none":
        return m.field
    return {"sum": "Total", "avg": "Average", "median": "Median", "min": "Minimum", "max": "Maximum", "count": "Count of", "distinct": "Unique"}[m.agg] + f" {m.field}"


def where_clause(filters: list[Filter], table: DataTable) -> tuple[str, list]:
    parts, params = [], []
    for f in filters:
        col, kind = qid(f.field), table.kind(f.field)
        cast = "CAST(? AS TIMESTAMP)" if kind == "datetime" else ("CAST(? AS DOUBLE)" if kind == "number" else "?")
        v = f.value
        if f.op in ("is_null", "not_null"):
            parts.append(f"{col} IS {'NOT ' if f.op == 'not_null' else ''}NULL")
        elif f.op in ("in", "not_in"):
            vals = list(v if isinstance(v, (list, tuple)) else [v])[:200]
            if not vals:
                continue
            parts.append(f"{col}{' NOT' if f.op == 'not_in' else ''} IN ({', '.join(['?'] * len(vals))})")
            params += [str(x) for x in vals] if kind in ("category", "text", "id", "boolean") else vals
        elif f.op == "between":
            lo, hi = (v + [None, None])[:2] if isinstance(v, (list, tuple)) else (v, v)
            parts.append(f"{col} BETWEEN {cast} AND {cast}")
            params += [lo, hi]
        elif f.op in ("contains", "not_contains"):
            parts.append(f"CAST({col} AS VARCHAR) {'NOT ' if f.op == 'not_contains' else ''}ILIKE ? ESCAPE '\\'")
            params.append("%" + str(v).replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%")
        else:
            op = {"eq": "=", "ne": "<>", "gt": ">", "gte": ">=", "lt": "<", "lte": "<="}[f.op]
            if kind in ("category", "text", "id", "boolean"):
                v = str(v)
            parts.append(f"{col} {op} {cast}")
            params.append(v)
    return ("WHERE " + " AND ".join(parts)) if parts else "", params


def auto_grain(table: DataTable, col: str, where: str, params: list) -> str:
    r = table.q(f"SELECT MIN({qid(col)}) lo, MAX({qid(col)}) hi FROM data {where}", params)
    lo, hi = pd.to_datetime(r["lo"].iloc[0]), pd.to_datetime(r["hi"].iloc[0])
    if pd.isna(lo) or pd.isna(hi):
        return "day"
    days = (hi - lo).days + 1
    return "day" if days <= 75 else "week" if days <= 400 else "month" if days <= 365 * 6 else "quarter"


def run(spec: ChartSpec, table: DataTable) -> Result:
    where, params = where_clause(spec.filters, table)
    notes: list[str] = []
    xm = spec.y[0] if spec.y else Measure(None, "count")
    if spec.type in RAW_TYPES or (spec.type in ("scatter", "bubble") and not spec.detail and (spec.y[0].agg if spec.y else "none") == "none"):
        cols = [(spec.x, "x"), (xm.field, "y0"), (spec.color, "color"), (spec.size.field if spec.size else None, "size")]
        sel = [f"{qid(c)} AS {a}" for c, a in cols if c]
        cond = " AND ".join(f"{qid(c)} IS NOT NULL" for c, a in cols if c and a in ("x", "y0") and not (spec.type in ("histogram", "box", "violin") and a == "x" and spec.type != "histogram"))
        w = (where + (" AND " if where else "WHERE ") + cond) if cond else where
        n = int(table.q(f"SELECT COUNT(*) n FROM data {w}", params)["n"].iloc[0])
        sample = f" USING SAMPLE reservoir({MAX_POINTS} ROWS) REPEATABLE (42)" if n > MAX_POINTS else ""
        sql = f"SELECT {', '.join(sel)} FROM data {w}{sample}"
        if n > MAX_POINTS:
            notes.append(f"Showing a random sample of {MAX_POINTS:,} of {n:,} rows.")
        df = table.q(sql, params)
        return Result(df, sql, notes, spec.x or "", [label_for(xm)] if spec.y else [], spec.color or "", None, table.kind(spec.x) if spec.x else "category", raw=True)

    sel, grp, order, grain = [], [], [], None
    x_kind = table.kind(spec.x) if spec.x else "category"
    if spec.type == "scatter" or spec.type == "bubble":      # aggregated points per `detail`
        sel += [f"{qid(spec.detail)} AS color", f"{agg_sql(Measure(spec.x, spec.x_agg))} AS x"]
        grp = ["1"]
        sel.append(f"{agg_sql(xm)} AS y0")
        if spec.size:
            sel.append(f"{agg_sql(spec.size)} AS size")
        sql = f"SELECT {', '.join(sel)} FROM data {where} GROUP BY 1 LIMIT 5000"
        return Result(table.q(sql, params), sql, notes, f"{spec.x_agg} {spec.x}", [label_for(xm)], spec.detail or "", None, "number")
    if spec.x:
        c = qid(spec.x)
        if x_kind == "datetime" and (spec.time_grain or spec.type in TIME_TYPES):
            grain = spec.time_grain or ("day" if spec.type == "calendar_heatmap" else auto_grain(table, spec.x, where, params))
            e = PART_SQL[grain].format(c=c)
            sel.append(f"{e} AS x")
            if grain in PART_ORDER:
                sel.append(f"MIN({PART_ORDER[grain].format(c=c)}) AS xo")
                order = ["xo"]
            else:
                order = ["x"]
            if not spec.time_grain:
                notes.append(f"Dates were grouped by {grain}.")
        else:
            sel.append(f"{c} AS x")
            x_kind = "datetime" if x_kind == "datetime" else x_kind
        grp.append("x_expr")
    for col, alias in ((spec.color, "color"), (spec.x2, "x2")):
        if col:
            sel.append(f"{qid(col)} AS {alias}")
    n_dims = len(sel) - (1 if "xo" in " ".join(sel) and grain in PART_ORDER else 0)
    for i, m in enumerate(spec.y):
        sel.append(f"{agg_sql(m)} AS y{i}")
    if spec.size:
        sel.append(f"{agg_sql(spec.size)} AS size")
    dim_idx = [str(i + 1) for i, s in enumerate(sel) if " AS x" in s or " AS color" in s or " AS x2" in s]
    dim_idx = [str(i + 1) for i, s in enumerate(sel) if s.endswith(" AS x") or s.endswith(" AS color") or s.endswith(" AS x2")]
    gb = f"GROUP BY {', '.join(dim_idx)}" if dim_idx else ""
    ob = ""
    if order:
        ob = "ORDER BY " + ", ".join(order)
    elif spec.y and dim_idx:
        ob = "ORDER BY y0 DESC NULLS LAST"
    sql = f"SELECT {', '.join(sel)} FROM data {where} {gb} {ob} LIMIT 20000".replace("  ", " ")
    df = table.q(sql, params)
    for c in ("x",):
        if c in df.columns and x_kind == "datetime" and grain not in ("weekday", "month_of_year", "hour"):
            df[c] = pd.to_datetime(df[c])
    res = Result(df, sql, notes, spec.x or "", [label_for(m) for m in spec.y], spec.color or "", grain, "datetime" if (x_kind == "datetime" and grain not in ("weekday", "month_of_year", "hour")) else ("category" if x_kind == "datetime" else x_kind))
    return finalize(spec, res)


def finalize(spec: ChartSpec, res: Result) -> Result:
    d = res.data
    if d.empty or "x" not in d.columns:
        return res
    if res.x_kind not in ("datetime",) and "xo" not in d.columns and spec.type not in ("waterfall", "funnel", "calendar_heatmap"):
        sort = spec.sort
        if sort == "auto":
            sort = "y_desc" if spec.y and spec.type not in ("slope", "histogram") else "none"
        key = "y0" if "y0" in d.columns else None
        if sort in ("y_desc", "y_asc") and key:
            if spec.color:
                tot = d.groupby("x")[key].sum().sort_values(ascending=(sort == "y_asc")).index
                d = d.set_index("x").loc[tot].reset_index()
            else:
                d = d.sort_values(key, ascending=(sort == "y_asc"), kind="stable")
        elif sort in ("x_asc", "x_desc"):
            d = d.sort_values("x", ascending=(sort == "x_asc"), kind="stable")
        if spec.top_n and "y0" in d.columns and spec.type not in ("scatter", "bubble"):
            keep = d.groupby("x")["y0"].sum().sort_values(ascending=(sort == "y_asc")).head(spec.top_n).index
            rest = d[~d["x"].isin(keep)]
            d = d[d["x"].isin(keep)]
            if spec.other_bucket and len(rest) and spec.y[0].agg in ("sum", "count"):
                agg_cols = {c: "sum" for c in d.columns if c.startswith("y") or c == "size"}
                other = rest.groupby([c for c in ("color", "x2") if c in d.columns], dropna=False).agg(agg_cols).reset_index() if any(c in d.columns for c in ("color", "x2")) else pd.DataFrame([rest[list(agg_cols)].sum()])
                other["x"] = "Other"
                d = pd.concat([d, other], ignore_index=True)
                res.notes.append(f"{rest['x'].nunique()} smaller categories were grouped into 'Other'.")
            elif len(rest):
                res.notes.append(f"Showing the top {spec.top_n}; {rest['x'].nunique()} more are hidden.")
    res.data = d.reset_index(drop=True)
    return res
