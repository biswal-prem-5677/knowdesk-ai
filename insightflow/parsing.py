"""Robust parsers for messy business exports: numbers, dates and text labels.

Written to behave identically on pandas 2.2+ and 3.x (no reliance on string-dtype quirks).
"""
from __future__ import annotations

import difflib
import re
import warnings

import numpy as np
import pandas as pd

_NA = {"", "nan", "none", "null", "n/a", "na", "#n/a", "-", "--", "nat", "<na>"}
_CUR_RE = re.compile(r"(₹|\$|€|£|\brs\b\.?|\binr\b|\busd\b|/-)", re.I)


def is_missing(v) -> bool:
    if v is None or v is pd.NA or v is pd.NaT:
        return True
    if isinstance(v, (float, np.floating)):
        return bool(np.isnan(v))
    if isinstance(v, str):
        return v.strip().lower() in _NA
    return False


def as_text(s: pd.Series) -> pd.Series:
    """Object series of whitespace-normalised strings; missing values become None."""
    vals = [None if is_missing(v) else re.sub(r"\s+", " ", str(v)).strip() for v in s.tolist()]
    return pd.Series(vals, index=s.index, dtype=object)


def as_id(s: pd.Series) -> pd.Series:
    """Like as_text but turns float-looking ids (1001.0) back into '1001'."""
    def f(v):
        if is_missing(v):
            return None
        if isinstance(v, (float, np.floating)) and float(v).is_integer():
            return str(int(v))
        t = re.sub(r"\s+", " ", str(v)).strip()
        return t.split(".")[0] if re.fullmatch(r"\d+\.0+", t) else t
    return pd.Series([f(v) for v in s.tolist()], index=s.index, dtype=object)


def _conv_number(t: str, strip_units: bool = False) -> float:
    t, neg = t.strip(), False
    if t.startswith("(") and t.endswith(")"):
        neg, t = True, t[1:-1]
    t = _CUR_RE.sub("", t).replace(",", "").replace("\u00a0", "").replace(" ", "")
    if strip_units:
        t = re.sub(r"[A-Za-z]+\.?$", "", t)
    if t.endswith("-") and len(t) > 1:
        neg, t = (not neg), t[:-1]
    if t.endswith("%"):
        t = t[:-1]
    try:
        x = float(t)
    except ValueError:
        return np.nan
    return -x if neg else x


def parse_number(s: pd.Series, strip_units: bool = False) -> pd.Series:
    """Parse numbers stored as text: '₹1,299.00', 'Rs. 1,299', '1,23,456', '(250)', '1299/-'."""
    if pd.api.types.is_bool_dtype(s):
        return s.astype(float)
    if pd.api.types.is_numeric_dtype(s):
        return s.astype(float)
    txt = as_text(s)
    out = pd.to_numeric(txt, errors="coerce").astype(float)
    bad = out.isna() & txt.notna()
    if bad.any():
        out.loc[bad] = [_conv_number(v, strip_units) for v in txt[bad].tolist()]
    return out


def parse_dates(s: pd.Series) -> tuple[pd.Series, dict]:
    """Parse mixed date formats. Returns (datetime64[ns] series, info)."""
    info = {"counts": {}, "ambiguous": False, "dayfirst": None, "unparsed": 0}
    idx = s.index
    s = s.reset_index(drop=True)
    if pd.api.types.is_datetime64_any_dtype(s):
        x = s.dt.tz_localize(None) if getattr(s.dt, "tz", None) is not None else s
        out = x.dt.normalize().astype("datetime64[ns]")
        out.index = idx
        info["counts"] = {"native datetime": int(out.notna().sum())}
        return out, info
    txt = as_text(s)
    present = txt.notna()
    if not present.any():
        return pd.Series(pd.NaT, index=idx, dtype="datetime64[ns]"), info
    parts: list[pd.Series] = []
    remaining = present.copy()

    num = pd.to_numeric(txt, errors="coerce")
    ser = present & num.notna() & (num > 20000) & (num < 80000)
    if ser.sum() and ser.sum() >= 0.5 * present.sum():
        parts.append(pd.to_datetime(num[ser], unit="D", origin="1899-12-30", errors="coerce"))
        remaining &= ~ser
        info["counts"]["excel serial"] = int(ser.sum())

    iso_m = txt.str.extract(r"^(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})(?!\d)")
    iso = remaining & iso_m[0].notna()
    if iso.any():
        dd = pd.DataFrame({"year": iso_m.loc[iso, 0].astype(int), "month": iso_m.loc[iso, 1].astype(int),
                           "day": iso_m.loc[iso, 2].astype(int)})
        parts.append(pd.to_datetime(dd, errors="coerce"))
        remaining &= ~iso
        info["counts"]["yyyy-mm-dd"] = int(iso.sum())

    nm = txt.str.extract(r"^(\d{1,2})[-/.](\d{1,2})[-/.](\d{2,4})(?!\d)")
    nmask = remaining & nm[0].notna()
    if nmask.any():
        a, b = nm.loc[nmask, 0].astype(int), nm.loc[nmask, 1].astype(int)
        yv = nm.loc[nmask, 2]
        y = yv.astype(int)
        y = y.where(yv.str.len() > 2, pd.Series(np.where(y < 70, 2000 + y, 1900 + y), index=y.index))
        a_big, b_big = a > 12, b > 12
        dayfirst = bool(a_big.any()) or not bool(b_big.any())
        info["ambiguous"] = not (a_big.any() or b_big.any())
        info["dayfirst"] = dayfirst
        default_day, default_mon = (a, b) if dayfirst else (b, a)
        day = a.where(a_big, b.where(b_big, default_day))
        mon = b.where(a_big, a.where(b_big, default_mon))
        parts.append(pd.to_datetime(pd.DataFrame({"year": y, "month": mon, "day": day}), errors="coerce"))
        remaining &= ~nmask
        info["counts"]["dd/mm/yyyy" if dayfirst else "mm/dd/yyyy"] = int(nmask.sum())

    if remaining.any():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            d = pd.to_datetime(txt[remaining], errors="coerce", format="mixed", dayfirst=True)
        parts.append(d)
        info["counts"]["text dates"] = int(d.notna().sum())

    out = pd.concat(parts).reindex(s.index) if parts else pd.Series(pd.NaT, index=s.index)
    out = pd.to_datetime(out).astype("datetime64[ns]").dt.normalize()
    out.index = idx
    info["unparsed"] = int((present.values & out.isna().values).sum())
    return out, info


def norm_key(v) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(v).lower())


def standardise_text(s: pd.Series) -> tuple[pd.Series, dict]:
    """Merge variants that differ only by case, spacing or punctuation.

    The canonical spelling is the most frequent one. Returns (series, {variant: canonical}).
    """
    t = as_text(s)
    keys = pd.Series([None if v is None else (norm_key(v) or None) for v in t.tolist()], index=t.index, dtype=object)
    frame = pd.DataFrame({"t": t, "k": keys}).dropna()
    if frame.empty:
        return t, {}
    counts = frame.groupby(["k", "t"]).size().reset_index(name="n").sort_values(["k", "n", "t"], ascending=[True, False, True])
    canon = counts.drop_duplicates("k").set_index("k")["t"].to_dict()
    out = pd.Series([canon.get(k, v) if k is not None else v for k, v in zip(keys.tolist(), t.tolist())],
                    index=t.index, dtype=object)
    mapping = {a: b for a, b in zip(t.tolist(), out.tolist()) if a is not None and a != b}
    return out, mapping


def fuzzy_merge_candidates(s: pd.Series, min_ratio: float = 0.9, min_len: int = 6,
                           rare_ratio: float = 0.1, max_unique: int = 3000) -> dict:
    """Propose merging rare near-duplicate labels (typos) into a much more frequent label.

    Conservative on purpose: first character must match, lengths must be close, and the rare spelling
    must be at least 10x less frequent than the label it merges into.
    """
    t = as_text(s).dropna()
    vc = t.value_counts()
    if len(vc) > max_unique or len(vc) < 2:
        return {}
    items = [(v, int(n), norm_key(v)) for v, n in vc.items()]
    frequent = [(v, n, k) for v, n, k in items if len(k) >= min_len]
    out: dict[str, str] = {}
    for v, n, k in items:
        if len(k) < min_len:
            continue
        best, best_r = None, 0.0
        for v2, n2, k2 in frequent:
            if v2 == v or k2 == k or n2 < n / rare_ratio or abs(len(k2) - len(k)) > 2 or k2[0] != k[0]:
                continue
            r = difflib.SequenceMatcher(None, k, k2).ratio()
            if r > best_r:
                best, best_r = v2, r
        if best is not None and best_r >= min_ratio:
            out[v] = best
    return out
