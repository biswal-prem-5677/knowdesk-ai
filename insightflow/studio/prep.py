"""Data preparation as recorded, replayable steps (the 'recipe' stored in every dataset commit).

Steps are plain JSON, applied deterministically to the original upload, so every version of a dataset can be rebuilt
and diffed. Expressions are parsed and allow-listed before they ever reach the database.
"""
from __future__ import annotations

import re

import duckdb
import numpy as np
import pandas as pd
import sqlglot
from sqlglot import exp

from ..parsing import as_text, parse_dates, parse_number

OPS = ["rename", "drop_columns", "keep_columns", "cast", "filter", "derive", "dedupe", "fill_missing", "trim_text", "sort", "replace_values"]
FUNCS = {"round", "abs", "upper", "lower", "coalesce", "nullif", "length", "substr", "substring", "concat", "year", "month", "day", "quarter", "dayname", "monthname",
         "greatest", "least", "floor", "ceil", "ceiling", "sqrt", "ln", "log", "pow", "power", "trim", "ltrim", "rtrim", "replace", "left", "right", "strftime", "date_trunc",
         "hour", "isodow", "datediff", "date_diff", "if", "ifnull", "regexp_replace"}
_OK_NODES = (exp.Column, exp.Literal, exp.Null, exp.Boolean, exp.Add, exp.Sub, exp.Mul, exp.Div, exp.Mod, exp.Neg, exp.Paren, exp.EQ, exp.NEQ, exp.GT, exp.GTE, exp.LT, exp.LTE,
             exp.And, exp.Or, exp.Not, exp.Case, exp.If, exp.In, exp.Is, exp.Between, exp.Like, exp.ILike, exp.Cast, exp.Anonymous, exp.DPipe, exp.Identifier, exp.DataType,
             exp.Tuple, exp.Alias, exp.Func, exp.Interval, exp.Var, exp.Table, exp.Distinct) if True else ()
_BAD_NODES = tuple(getattr(exp, n) for n in ("Select", "Subquery", "Window", "AggFunc", "Star", "Command", "Insert", "Update", "Delete", "Drop", "Create", "Union", "With") if hasattr(exp, n))


class PrepError(ValueError):
    pass


def _check_expr(expr: str, columns: list[str]) -> str:
    if not expr or len(expr) > 500:
        raise PrepError("The formula is empty or longer than 500 characters.")
    try:
        ast = sqlglot.parse_one(expr, read="duckdb")
    except Exception as e:  # noqa: BLE001
        raise PrepError(f"Could not read the formula: {str(e)[:100]}") from e
    if ast is None or ast.find(*_BAD_NODES):
        raise PrepError("Only row-by-row formulas are allowed (no subqueries or aggregates).")
    cols = set(columns)
    for node in ast.walk():
        if isinstance(node, exp.Column):
            if node.name not in cols:
                raise PrepError(f"Unknown column '{node.name}'. Put column names with spaces in double quotes.")
            if node.args.get("table"):
                raise PrepError("Do not qualify column names with a table.")
        elif isinstance(node, exp.Func):
            name = (node.name if isinstance(node, exp.Anonymous) else type(node).sql_name()).lower()
            if name not in FUNCS and not isinstance(node, (exp.Case, exp.If, exp.Cast, exp.Coalesce, exp.Nullif, exp.Round, exp.Abs, exp.Upper, exp.Lower, exp.Length, exp.Greatest, exp.Least,
                                                             exp.Floor, exp.Ceil, exp.Sqrt, exp.Ln, exp.Year, exp.Month, exp.Day, exp.Concat, exp.Substring, exp.Trim)):
                raise PrepError(f"Function '{name}' is not allowed in formulas.")
    return ast.sql(dialect="duckdb")


def _eval(df: pd.DataFrame, sql_expr: str) -> pd.Series:
    con = duckdb.connect(":memory:")
    try:
        con.register("_t", df)
        con.execute("CREATE TABLE t AS SELECT * FROM _t")
        con.execute("SET enable_external_access=false")
        con.execute("SET lock_configuration=true")
        return con.execute(f"SELECT ({sql_expr}) AS v FROM t").df()["v"]
    except duckdb.Error as e:
        raise PrepError(f"The formula could not be evaluated: {str(e).splitlines()[0][:120]}") from e
    finally:
        con.close()


def describe(step: dict) -> str:
    op = step.get("op")
    return {"rename": lambda: "Rename " + ", ".join(f"{a} → {b}" for a, b in step.get("mapping", {}).items()),
            "drop_columns": lambda: "Drop columns: " + ", ".join(step.get("columns", [])), "keep_columns": lambda: "Keep only: " + ", ".join(step.get("columns", [])),
            "cast": lambda: f"Convert {step.get('column')} to {step.get('to')}", "filter": lambda: f"Keep rows where {step.get('column')} {step.get('cmp')} {step.get('value', '')}".strip(),
            "derive": lambda: f"New column {step.get('name')} = {step.get('expr')}", "dedupe": lambda: "Remove duplicate rows" + (f" (by {', '.join(step['subset'])})" if step.get("subset") else ""),
            "fill_missing": lambda: f"Fill blanks in {step.get('column')} with {step.get('method')}", "trim_text": lambda: "Trim spaces in " + (", ".join(step.get("columns", [])) or "all text columns"),
            "sort": lambda: "Sort by " + ", ".join(step.get("by", [])), "replace_values": lambda: f"Replace values in {step.get('column')}"}.get(op, lambda: str(op))()


def _need(df: pd.DataFrame, *cols: str) -> None:
    miss = [c for c in cols if c not in df.columns]
    if miss:
        raise PrepError(f"Column(s) not found: {', '.join(miss)}.")


def apply_step(df: pd.DataFrame, step: dict) -> tuple[pd.DataFrame, str]:
    op, n0 = step.get("op"), len(df)
    if op not in OPS:
        raise PrepError(f"Unknown step '{op}'.")
    df = df.copy()
    if op == "rename":
        m = step.get("mapping") or {}
        _need(df, *m)
        if len(set(m.values()) | (set(df.columns) - set(m))) < len(df.columns):
            raise PrepError("That would create two columns with the same name.")
        return df.rename(columns=m), f"Renamed {len(m)} column(s)."
    if op in ("drop_columns", "keep_columns"):
        cols = step.get("columns") or []
        _need(df, *cols)
        if op == "drop_columns":
            return df.drop(columns=cols), f"Dropped {len(cols)} column(s)."
        return df[cols], f"Kept {len(cols)} column(s)."
    if op == "cast":
        c, to = step.get("column"), step.get("to")
        _need(df, c)
        before = int(df[c].notna().sum())
        if to == "number":
            df[c] = parse_number(df[c], strip_units=True)
        elif to == "date":
            df[c] = parse_dates(df[c])[0]
        elif to == "text":
            df[c] = as_text(df[c])
        elif to == "boolean":
            df[c] = df[c].map(lambda v: True if str(v).strip().lower() in ("1", "true", "yes", "y", "t") else False if str(v).strip().lower() in ("0", "false", "no", "n", "f") else None)
        else:
            raise PrepError("Convert to number, date, text or boolean.")
        lost = before - int(df[c].notna().sum())
        return df, f"Converted '{c}' to {to}." + (f" {lost:,} value(s) could not be read and became blank." if lost else "")
    if op == "filter":
        c, cmp_, v = step.get("column"), step.get("cmp"), step.get("value")
        _need(df, c)
        s = df[c]
        num = pd.api.types.is_numeric_dtype(s)
        dt = pd.api.types.is_datetime64_any_dtype(s)
        cv = (lambda x: pd.to_numeric(x)) if num else ((lambda x: pd.Timestamp(x)) if dt else (lambda x: str(x)))
        try:
            mask = {"eq": lambda: s == cv(v), "ne": lambda: s != cv(v), "gt": lambda: s > cv(v), "gte": lambda: s >= cv(v), "lt": lambda: s < cv(v), "lte": lambda: s <= cv(v),
                    "in": lambda: s.isin([cv(x) for x in v]), "not_in": lambda: ~s.isin([cv(x) for x in v]), "between": lambda: s.between(cv(v[0]), cv(v[1])),
                    "contains": lambda: s.astype(str).str.contains(str(v), case=False, regex=False, na=False), "not_contains": lambda: ~s.astype(str).str.contains(str(v), case=False, regex=False, na=False),
                    "is_null": lambda: s.isna(), "not_null": lambda: s.notna()}[cmp_]()
        except KeyError:
            raise PrepError(f"Unknown comparison '{cmp_}'.") from None
        except (ValueError, TypeError) as e:
            raise PrepError(f"The value does not fit the column type: {e}") from e
        df = df[mask.fillna(False)].reset_index(drop=True)
        return df, f"Kept {len(df):,} of {n0:,} rows."
    if op == "derive":
        name = (step.get("name") or "").strip()
        if not name or len(name) > 60 or name in df.columns:
            raise PrepError("Choose a new, unused column name (up to 60 characters).")
        df[name] = _eval(df, _check_expr(step.get("expr", ""), list(df.columns))).to_numpy()
        return df, f"Added column '{name}'."
    if op == "dedupe":
        sub = step.get("subset") or None
        if sub:
            _need(df, *sub)
        df = df.drop_duplicates(subset=sub).reset_index(drop=True)
        return df, f"Removed {n0 - len(df):,} duplicate row(s)."
    if op == "fill_missing":
        c, m = step.get("column"), step.get("method")
        _need(df, c)
        k = int(df[c].isna().sum())
        if m in ("mean", "median") and not pd.api.types.is_numeric_dtype(df[c]):
            raise PrepError(f"'{c}' is not numeric, so mean/median do not apply.")
        fill = {"mean": lambda: df[c].mean(), "median": lambda: df[c].median(), "mode": lambda: df[c].mode().iloc[0] if df[c].notna().any() else None,
                "zero": lambda: 0, "unknown": lambda: "Unknown", "value": lambda: step.get("value")}.get(m)
        if m in ("ffill", "bfill"):
            df[c] = df[c].ffill() if m == "ffill" else df[c].bfill()
        elif fill:
            df[c] = df[c].fillna(fill())
        else:
            raise PrepError("Fill with mean, median, mode, zero, unknown, a value, ffill or bfill.")
        return df, f"Filled {k:,} blank value(s) in '{c}'. (Filling changes your data: check it suits this column.)"
    if op == "trim_text":
        cols = step.get("columns") or [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_datetime64_any_dtype(df[c])]
        _need(df, *cols)
        for c in cols:
            df[c] = as_text(df[c])
        return df, f"Trimmed spaces in {len(cols)} column(s)."
    if op == "sort":
        by = step.get("by") or []
        _need(df, *by)
        return df.sort_values(by, ascending=not step.get("desc", False), kind="stable").reset_index(drop=True), "Sorted."
    if op == "replace_values":
        c, m = step.get("column"), step.get("mapping") or {}
        _need(df, c)
        k = int(df[c].astype(str).isin(list(m)).sum())
        df[c] = df[c].map(lambda v: m.get(str(v), v))
        return df, f"Replaced {k:,} value(s) in '{c}'."
    raise PrepError("Unsupported step.")


def apply_steps(df: pd.DataFrame, steps: list[dict]) -> tuple[pd.DataFrame, list[dict]]:
    log = []
    for i, st in enumerate(steps):
        before = len(df)
        try:
            df, msg = apply_step(df, st)
        except PrepError as e:
            raise PrepError(f"Step {i + 1} ({describe(st)}): {e}") from e
        log.append({"step": i + 1, "what": describe(st), "result": msg, "rows_before": before, "rows_after": len(df)})
    return df, log
