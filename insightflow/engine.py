"""DuckDB-backed analytics engine over one cleaned dataset.

All tools, charts and reports query through here, so the SQL shown to the user is the SQL that actually ran.
"""
from __future__ import annotations

import os
import shutil
import tempfile
import threading
import weakref
from datetime import date

import duckdb
import pandas as pd

from .config import LIMITS
from .metrics import DIMENSIONS, METRICS, TIME_GRAINS, MetricUnavailable
from .periods import Period
from .sql_guard import validate_sql

_STR = ["order_id", "customer_id", "product", "category", "region", "channel"]
_NUM = ["quantity", "unit_price", "revenue", "cost", "discount"]


def _cleanup(con, directory: str) -> None:
    try:
        con.close()
    except Exception:  # noqa: BLE001
        pass
    shutil.rmtree(directory, ignore_errors=True)


def lit(v) -> str:
    return "'" + str(v).replace("'", "''") + "'"


class Engine:
    def __init__(self, df: pd.DataFrame):
        cols = [c for c in ["date", *_STR, *_NUM] if c in df.columns]
        d = df[cols].copy()
        d["date"] = pd.to_datetime(d["date"]).dt.normalize().astype("datetime64[ns]")
        for c in _NUM:
            if c in d.columns:
                d[c] = pd.to_numeric(d[c], errors="coerce").astype(float)
        for c in _STR:
            if c in d.columns:
                d[c] = d[c].astype(object).where(d[c].notna(), None)
        self.df = d
        self.columns = set(d.columns)
        # Build the table in a temp file, then reopen it READ-ONLY with external access disabled and the
        # configuration locked, so even a validator bypass could not modify data or read other files.
        self._dir = tempfile.mkdtemp(prefix="insightflow_")
        path = os.path.join(self._dir, "data.duckdb")
        w = duckdb.connect(path)
        w.register("_src", d)
        w.execute("CREATE TABLE orders AS SELECT * REPLACE (CAST(date AS DATE) AS date) FROM _src")
        w.unregister("_src")
        w.close()
        self._con = duckdb.connect(path, read_only=True)
        self._con.execute("SET memory_limit='1500MB'")
        self._con.execute("SET threads=2")
        self._con.execute("SET enable_external_access=false")
        self._con.execute("SET lock_configuration=true")
        self._finalizer = weakref.finalize(self, _cleanup, self._con, self._dir)
        lo, hi = d["date"].min(), d["date"].max()
        self.min_date: date = lo.date()
        self.as_of: date = hi.date()
        self.n_rows = len(d)

    # ------------------------------------------------------------------ plumbing
    def close(self) -> None:
        self._finalizer()

    def has(self, col: str) -> bool:
        return col in self.columns

    def q(self, sql: str, timeout: float | None = None) -> pd.DataFrame:
        cur = self._con.cursor()
        timer = None
        if timeout:
            timer = threading.Timer(timeout, cur.interrupt)
            timer.start()
        try:
            return cur.execute(sql).df()
        finally:
            if timer:
                timer.cancel()
            cur.close()

    def run_user_sql(self, sql: str) -> tuple[pd.DataFrame, str]:
        safe = validate_sql(sql, ("orders",), LIMITS.sql_max_rows, LIMITS.sql_max_chars)
        return self.q(safe, timeout=LIMITS.sql_timeout_s), safe

    # ------------------------------------------------------------------ metrics
    def available_metrics(self) -> list[str]:
        return [k for k, m in METRICS.items() if m.build(self.columns)]

    def available_dimensions(self) -> list[str]:
        return [d for d in DIMENSIONS if self.has(d)]

    def metric_expr(self, key: str) -> str:
        if key not in METRICS:
            raise MetricUnavailable(f"Unknown metric '{key}'.")
        expr = METRICS[key].build(self.columns)
        if not expr:
            need = {"units": "a quantity", "profit": "a cost", "margin_pct": "a cost", "customers": "a customer",
                    "discount_rate": "a discount", "avg_price": "a quantity"}.get(key, "more")
            raise MetricUnavailable(f"'{METRICS[key].label}' needs {need} column, which is not in this dataset.")
        return expr

    def where(self, period: Period | None = None, filters: dict | None = None) -> str:
        parts = []
        if period is not None:
            parts.append(period.sql("date"))
        for dim, vals in (filters or {}).items():
            if dim not in DIMENSIONS or not self.has(dim):
                raise ValueError(f"Cannot filter by '{dim}'.")
            vals = vals if isinstance(vals, (list, tuple, set)) else [vals]
            parts.append(f"{dim} IN ({', '.join(lit(v) for v in vals)})")
        return ("WHERE " + " AND ".join(parts)) if parts else ""

    def _by(self, by) -> list[tuple[str, str]]:
        out = []
        for b in ([] if by is None else ([by] if isinstance(by, str) else list(by))):
            if b in TIME_GRAINS:
                out.append((f"CAST(date_trunc('{b}', date) AS DATE)", b))
            elif b in DIMENSIONS and self.has(b):
                out.append((b, b))
            else:
                raise ValueError(f"Cannot break down by '{b}' with this dataset.")
        return out

    def kpis(self, period: Period | None = None, keys: list[str] | None = None, filters: dict | None = None) -> dict:
        keys = [k for k in (keys or self.available_metrics()) if METRICS[k].build(self.columns)]
        sel = ",\n  ".join(f"{self.metric_expr(k)} AS {k}" for k in keys)
        df = self.q(f"SELECT\n  {sel}\nFROM orders {self.where(period, filters)}")
        row = df.iloc[0].to_dict() if len(df) else {}
        return {k: (None if pd.isna(row.get(k)) else float(row[k])) for k in keys}

    def breakdown(self, metric: str, period: Period | None = None, by=None, filters: dict | None = None,
                  order: str = "desc", limit: int | None = None, by_value: bool | None = None) -> tuple[pd.DataFrame, str]:
        expr = self.metric_expr(metric)
        groups = self._by(by)
        sel = ", ".join(a if e == a else f"{e} AS {a}" for e, a in groups)
        gb = f"GROUP BY {', '.join(str(i + 1) for i in range(len(groups)))}" if groups else ""
        time_cols = [a for _, a in groups if a in TIME_GRAINS]
        if by_value is None:
            by_value = not time_cols
        if groups:
            direction = "DESC" if order == "desc" else "ASC"
            order_sql = (f"ORDER BY {metric} {direction} NULLS LAST" if by_value
                         else f"ORDER BY {', '.join(time_cols)}")
        else:
            order_sql = ""
        lim = f"LIMIT {int(limit)}" if limit else ""
        sql = "\n".join(x for x in [f"SELECT {sel + ', ' if sel else ''}{expr} AS {metric}", "FROM orders",
                                    self.where(period, filters), gb, order_sql, lim] if x)
        df = self.q(sql)
        for c in time_cols:
            df[c] = pd.to_datetime(df[c])
        return df, sql

    def timeseries(self, metric: str, grain: str = "day", period: Period | None = None,
                   filters: dict | None = None) -> pd.DataFrame:
        df, _ = self.breakdown(metric, period, by=grain, filters=filters)
        return df.rename(columns={grain: "date", metric: "value"})[["date", "value"]]

    def new_customers(self, period: Period) -> int | None:
        if not self.has("customer_id"):
            return None
        sql = ("SELECT COUNT(*) AS n FROM (SELECT customer_id, MIN(date) AS first_date FROM orders "
               "WHERE revenue > 0 AND customer_id IS NOT NULL GROUP BY 1) "
               f"WHERE {period.sql('first_date')}")
        return int(self.q(sql)["n"].iloc[0])

    def distinct(self, dim: str, limit: int = 200) -> list[str]:
        if not self.has(dim):
            return []
        df = self.q(f"SELECT {dim}, SUM(revenue) r FROM orders WHERE {dim} IS NOT NULL GROUP BY 1 ORDER BY 2 DESC LIMIT {int(limit)}")
        return df[dim].tolist()

    def cost_coverage(self, period: Period | None = None) -> float | None:
        if not self.has("cost"):
            return None
        df = self.q(f"SELECT 100.0 * SUM(CASE WHEN cost IS NOT NULL THEN ABS(revenue) END) / NULLIF(SUM(ABS(revenue)), 0) AS c "
                    f"FROM orders {self.where(period)}")
        v = df["c"].iloc[0]
        return None if pd.isna(v) else float(v)
