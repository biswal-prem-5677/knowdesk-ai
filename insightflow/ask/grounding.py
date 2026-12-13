"""Numeric grounding check: every number in an LLM-written answer must appear in the computed tool results."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

_UNITS = {"cr": 1e7, "crore": 1e7, "l": 1e5, "lakh": 1e5, "lakhs": 1e5, "k": 1e3, "m": 1e6, "million": 1e6}
_RX = re.compile(r"(?P<cur>₹|\$|€|£|rs\.?\s?)?(?P<num>\d{1,3}(?:,\d{2,3})+(?:\.\d+)?|\d+(?:\.\d+)?)\s?(?P<unit>%|cr\b|crore\b|lakhs?\b|l\b|k\b|m\b|million\b)?", re.I)
ALWAYS = {80.0, 90.0, 95.0, 100.0}


def extract_numbers(text: str) -> list[tuple[str, float]]:
    out = []
    for m in _RX.finditer(text or ""):
        s = m.start()
        if s > 0 and text[s - 1].isalpha():
            continue
        if s > 1 and text[s - 2].isalpha() and text[s - 1] in "-_":
            continue
        raw = m.group("num")
        val = float(raw.replace(",", ""))
        unit = (m.group("unit") or "").lower()
        marked = bool(unit) or "." in raw or "," in raw or bool(m.group("cur"))
        if unit in _UNITS:
            val *= _UNITS[unit]
        if not marked and val == int(val) and (val <= 31 or 1900 <= val <= 2100):
            continue
        out.append((m.group(0).strip(), val))
    return out


def _walk(x, acc: set):
    if isinstance(x, (bool, np.bool_)):
        return
    if isinstance(x, (int, float, np.integer, np.floating)):
        if np.isfinite(x):
            acc.add(abs(float(x)))
    elif isinstance(x, dict):
        for v in x.values():
            _walk(v, acc)
    elif isinstance(x, (list, tuple, set)):
        for v in x:
            _walk(v, acc)
    elif isinstance(x, pd.DataFrame):
        for c in x.columns:
            if pd.api.types.is_numeric_dtype(x[c]) and not pd.api.types.is_bool_dtype(x[c]):
                _walk(x[c].dropna().tolist(), acc)
    elif isinstance(x, str):
        for _, v in extract_numbers(x):
            acc.add(abs(v))


def allowed_numbers(results) -> set:
    acc: set = set(ALWAYS)
    for r in results:
        for part in (r.facts, r.table, r.summary, r.notes, r.caveats, r.extra_tables and list(r.extra_tables.values()), r.args):
            if part is not None:
                _walk(part, acc)
    return acc


def _close(val: float, ref: float) -> bool:
    if abs(val - ref) <= 0.011 * max(abs(ref), 1e-9):
        return True
    if abs(ref) < 1000:
        return any(abs(round(ref, d) - val) < 1e-9 for d in (0, 1, 2))
    return False


def ungrounded(text: str, allowed: set) -> list[str]:
    arr = np.array(sorted(allowed)) if allowed else np.array([])
    bad = []
    for token, val in extract_numbers(text):
        v = abs(val)
        if not any(_close(v, a) for a in arr[(arr >= v * 0.5 - 1) & (arr <= v * 2 + 1)]):
            bad.append(token)
    return bad
