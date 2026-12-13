"""DataTable: any tabular dataset, typed automatically, queried through a read-only DuckDB connection."""
from __future__ import annotations

import os
import shutil
import tempfile
import threading
import weakref
from dataclasses import dataclass, field

import duckdb
import numpy as np
import pandas as pd

from ..parsing import as_text, parse_dates, parse_number

MONTHS = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)"


@dataclass
class Column:
    name: str
    kind: str                # number | category | datetime | text | boolean | id
    n_unique: int
    missing_pct: float
    sample: list = field(default_factory=list)


def infer_kind(s: pd.Series) -> str:
    nn = s.dropna()
    if len(nn) == 0:
        return "text"
    if pd.api.types.is_bool_dtype(s):
        return "boolean"
    if pd.api.types.is_datetime64_any_dtype(s):
        return "datetime"
    uniq = int(nn.nunique())
    if pd.api.types.is_numeric_dtype(s):
        if len(nn) > 50 and bool((nn % 1 == 0).all()) and uniq / len(nn) > 0.95:
            return "id"
        return "number"
    txt = as_text(nn.head(1000)).dropna()
    if len(txt) == 0:
        return "text"
    if txt.str.contains(rf"\d[-/.]\d|{MONTHS}", case=False, regex=True).mean() > 0.8 and parse_dates(txt)[0].notna().mean() >= 0.9:
        return "datetime"
    num = parse_number(txt)
    if num.notna().mean() >= 0.97:
        if len(nn) > 50 and bool((num.dropna() % 1 == 0).all()) and uniq / len(nn) > 0.95:
            return "id"            # e.g. order numbers stored as text: never a measure
        return "number"
    if uniq <= max(50, 0.05 * len(nn)):
        return "category"
    return "id" if uniq / len(nn) > 0.9 else "text"


def _readonly_duckdb(df: pd.DataFrame):
    d = tempfile.mkdtemp(prefix="insightflow_t_")
    path = os.path.join(d, "t.duckdb")
    w = duckdb.connect(path)
    w.register("_src", df)
    w.execute("CREATE TABLE data AS SELECT * FROM _src")
    w.unregister("_src")
    w.close()
    con = duckdb.connect(path, read_only=True)
    for s in ("SET memory_limit='1500MB'", "SET threads=2", "SET enable_external_access=false", "SET lock_configuration=true"):
        con.execute(s)
    return con, d


def _cleanup(con, d):
    try:
        con.close()
    except Exception:  # noqa: BLE001
        pass
    shutil.rmtree(d, ignore_errors=True)


class DataTable:
    def __init__(self, df: pd.DataFrame, name: str = "data"):
        self.name = name
        df = df.copy()
        df.columns = _unique([str(c).strip() or "column" for c in df.columns])
        self.columns: dict[str, Column] = {}
        for c in df.columns:
            k = infer_kind(df[c])
            if k == "datetime" and not pd.api.types.is_datetime64_any_dtype(df[c]):
                df[c] = parse_dates(df[c])[0]
            elif k == "number" and not pd.api.types.is_numeric_dtype(df[c]):
                df[c] = parse_number(df[c])
            elif k in ("category", "text", "id") and not pd.api.types.is_bool_dtype(df[c]):
                df[c] = as_text(df[c]) if not pd.api.types.is_numeric_dtype(df[c]) else df[c].map(lambda v: None if pd.isna(v) else str(int(v)) if float(v).is_integer() else str(v)).astype(object)
            nn = df[c].dropna()
            self.columns[c] = Column(c, k, int(nn.nunique()), round(float(df[c].isna().mean() * 100), 1), nn.head(3).astype(str).tolist())
        self.df = df.reset_index(drop=True)
        self._con, self._dir = _readonly_duckdb(self.df)
        self._fin = weakref.finalize(self, _cleanup, self._con, self._dir)

    # ---------------------------------------------------------------- schema
    @property
    def names(self) -> list[str]:
        return list(self.columns)

    def of_kind(self, *kinds: str) -> list[str]:
        return [n for n, c in self.columns.items() if c.kind in kinds]

    @property
    def measures(self) -> list[str]:
        return self.of_kind("number")

    @property
    def dimensions(self) -> list[str]:
        return self.of_kind("category", "boolean")

    @property
    def dates(self) -> list[str]:
        return self.of_kind("datetime")

    def kind(self, name: str) -> str:
        return self.columns[name].kind

    def close(self) -> None:
        self._fin()

    # ---------------------------------------------------------------- queries
    def q(self, sql: str, params: list | None = None, timeout: float = 20.0) -> pd.DataFrame:
        cur = self._con.cursor()
        timer = threading.Timer(timeout, cur.interrupt)
        timer.start()
        try:
            return cur.execute(sql, params or []).df()
        finally:
            timer.cancel()
            cur.close()

    def values(self, col: str, limit: int = 300) -> list[str]:
        if col not in self.columns or self.columns[col].kind not in ("category", "boolean", "text", "id"):
            return []
        s = self.df[col].dropna().astype(str).value_counts().head(limit)
        return s.index.tolist()

    def describe(self) -> pd.DataFrame:
        return pd.DataFrame([{"column": c.name, "type": c.kind, "unique": c.n_unique, "missing %": c.missing_pct, "examples": ", ".join(c.sample)} for c in self.columns.values()])


def _unique(cols: list[str]) -> list[str]:
    seen: dict[str, int] = {}
    out = []
    for c in cols:
        seen[c] = seen.get(c, 0) + 1
        out.append(c if seen[c] == 1 else f"{c}_{seen[c]}")
    return out
