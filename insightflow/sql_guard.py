"""Read-only SQL validation for LLM- or user-written queries.

Defence in depth: (1) this validator allows exactly one SELECT over the `orders` table, (2) the DuckDB
connection has external file access disabled and its configuration locked, (3) a row cap and a timeout.
"""
from __future__ import annotations

import sqlglot
from sqlglot import exp

from .config import LIMITS


class SQLGuardError(ValueError):
    pass


def _types(*names):
    return tuple(getattr(exp, n) for n in names if hasattr(exp, n))


_ROOTS = _types("Select", "Union", "Intersect", "Except")
_FORBIDDEN = _types("Insert", "Update", "Delete", "Drop", "Create", "Alter", "Command", "Copy", "Pragma", "Set", "Attach",
                    "Detach", "Use", "Merge", "Transaction", "Commit", "Rollback", "TruncateTable", "Into", "LoadData")
_DENY_PREFIX = ("read_", "glob", "duckdb_", "pragma_", "sniff_", "parquet_", "query", "iceberg_", "delta_", "sqlite_",
                "postgres_", "mysql_", "st_read", "write_", "getenv", "current_setting", "which_secret", "list_secrets",
                "load_", "install_", "export_", "import_", "copy_")


def validate_sql(sql: str, allowed_tables=("orders",), max_rows: int | None = None, max_chars: int | None = None) -> str:
    max_rows = max_rows or LIMITS.sql_max_rows
    max_chars = max_chars or LIMITS.sql_max_chars
    if not sql or not sql.strip():
        raise SQLGuardError("The query is empty.")
    if len(sql) > max_chars:
        raise SQLGuardError(f"The query is longer than {max_chars} characters.")
    try:
        stmts = [s for s in sqlglot.parse(sql, read="duckdb") if s is not None]
    except Exception as e:  # noqa: BLE001
        raise SQLGuardError(f"Could not parse the SQL: {str(e)[:120]}") from e
    if len(stmts) != 1:
        raise SQLGuardError("Only a single SELECT statement is allowed.")
    root = stmts[0]
    if not isinstance(root, _ROOTS):
        raise SQLGuardError("Only SELECT queries are allowed.")
    if root.find(*_FORBIDDEN):
        raise SQLGuardError("That statement type is not allowed. Only read-only SELECT queries can be run.")
    allowed = {t.lower() for t in allowed_tables}
    ctes = {c.alias.lower() for c in root.find_all(exp.CTE)}
    for t in root.find_all(exp.Table):
        if not isinstance(t.this, exp.Identifier):
            raise SQLGuardError("Table functions are not allowed.")
        db, cat = t.args.get("db"), t.args.get("catalog")
        if cat or (db and db.name.lower() != "main"):
            raise SQLGuardError("Only the 'orders' table can be queried.")
        if t.name.lower() not in allowed and t.name.lower() not in ctes:
            raise SQLGuardError(f"Table '{t.name}' is not available. Query the 'orders' table.")
    for f in root.find_all(exp.Func):
        name = (f.name if isinstance(f, exp.Anonymous) else type(f).sql_name()).lower()
        if name.startswith(_DENY_PREFIX):
            raise SQLGuardError(f"Function '{name}' is not allowed.")
    if isinstance(root, exp.Select):
        lim = root.args.get("limit")
        n = None
        if lim is not None:
            try:
                n = int(lim.expression.name)
            except (TypeError, ValueError, AttributeError):
                n = None
        if n is None or n > max_rows:
            root = root.limit(max_rows)
        return root.sql(dialect="duckdb")
    return f"SELECT * FROM ({root.sql(dialect='duckdb')}) AS _q LIMIT {max_rows}"
