"""Number formatting helpers (Indian lakh/crore style money, percentages)."""
from __future__ import annotations

import math
import os

CURRENCY = os.getenv("INSIGHTFLOW_CURRENCY", "₹")


def _isnull(x) -> bool:
    if x is None:
        return True
    try:
        return math.isnan(float(x))
    except (TypeError, ValueError):
        return True


def money(x, cur: str | None = None) -> str:
    cur = CURRENCY if cur is None else cur
    if _isnull(x):
        return "–"
    x = float(x)
    sign = "−" if x < 0 else ""
    a = abs(x)
    if a >= 1e7:
        return f"{sign}{cur}{a / 1e7:.2f} Cr"
    if a >= 1e5:
        return f"{sign}{cur}{a / 1e5:.2f} L"
    if a >= 100:
        return f"{sign}{cur}{a:,.0f}"
    return f"{sign}{cur}{a:,.2f}"


def signed_money(x, cur: str | None = None) -> str:
    if _isnull(x):
        return "–"
    return ("+" if float(x) > 0 else "") + money(x, cur)


def number(x, decimals: int = 0) -> str:
    return "–" if _isnull(x) else f"{float(x):,.{decimals}f}"


def pct(x, decimals: int = 1, signed: bool = False) -> str:
    if _isnull(x):
        return "–"
    x = float(x)
    return f"{'+' if signed and x > 0 else ('−' if x < 0 else '')}{abs(x):.{decimals}f}%"


def change_pct(cur, base):
    """Percentage change from base to cur; None when undefined."""
    if _isnull(cur) or _isnull(base) or float(base) == 0:
        return None
    return (float(cur) - float(base)) / abs(float(base)) * 100.0


def fmt_value(x, kind: str) -> str:
    if kind == "money":
        return money(x)
    if kind == "int":
        return number(x, 0)
    if kind == "pct":
        return pct(x, 1)
    return number(x, 2)


def plural(n: int, word: str) -> str:
    return f"{n:,} {word}" + ("" if n == 1 else "s")
