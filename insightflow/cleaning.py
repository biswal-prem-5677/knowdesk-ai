"""Cleaning with a full audit trail.

Principles (the reason a business owner can trust the numbers):
  * The original upload is never modified.
  * Nothing changes silently: every transformation is a named action the user approves.
  * Actions are deterministic, so the working data can always be rebuilt (undo / reset are exact).
  * Suspicious values (outliers, odd signs) are flagged. They are only excluded if the user says so.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import date
from typing import Callable

import numpy as np
import pandas as pd

from .parsing import as_id, as_text, fuzzy_merge_candidates, parse_dates, parse_number, standardise_text
from .schema import CANONICAL_ORDER, Mapping, apply_mapping

TEXT_COLS = ["product", "category", "region", "channel"]
ID_COLS = ["order_id", "customer_id"]
NUM_COLS = ["revenue", "quantity", "unit_price", "cost", "unit_cost", "discount"]
ENGINE_COLS = ["date", "order_id", "customer_id", "product", "category", "region", "channel",
               "quantity", "unit_price", "revenue", "cost", "discount"]


@dataclass
class ActionSpec:
    id: str
    kind: str          # safe | review | flag
    title: str
    description: str
    affected: int
    default_on: bool
    params: dict = field(default_factory=dict)
    examples: pd.DataFrame | None = None


@dataclass(frozen=True)
class Action:
    id: str
    propose: Callable
    apply: Callable


# ----------------------------------------------------------------------------- detectors

def outlier_mask(df: pd.DataFrame) -> np.ndarray:
    """Likely decimal slips: unit price far from the product's usual price, or absurd line revenue."""
    flag = np.zeros(len(df), dtype=bool)
    up = None
    if "unit_price" in df.columns:
        up = df["unit_price"]
    elif "revenue" in df.columns and "quantity" in df.columns:
        up = df["revenue"] / df["quantity"].where(df["quantity"] > 0)
    if up is not None and "product" in df.columns:
        pos = up.where(up > 0)
        med = pos.groupby(df["product"]).transform("median")
        cnt = pos.groupby(df["product"]).transform("count")
        ratio = pos / med
        flag |= ((cnt >= 8) & ((ratio > 8) | (ratio < 1 / 8))).fillna(False).to_numpy(dtype=bool)
    if "revenue" in df.columns:
        lr = np.log(df["revenue"].where(df["revenue"] > 0))
        med = lr.median()
        mad = (lr - med).abs().median() * 1.4826
        if pd.notna(mad) and mad > 0:
            flag |= (((lr - med) / mad) > 8).fillna(False).to_numpy(dtype=bool)
    return flag


def _negative_mask(df: pd.DataFrame) -> np.ndarray:
    m = np.zeros(len(df), dtype=bool)
    for c in ("revenue", "quantity"):
        if c in df.columns:
            m |= (df[c] < 0).fillna(False).to_numpy(dtype=bool)
    return m


def _invalid_date_mask(df: pd.DataFrame, today: date) -> pd.Series:
    d = df["date"]
    return d.notna() & ((d > pd.Timestamp(today) + pd.Timedelta(days=1)) | (d < pd.Timestamp("2000-01-01")))


def _critical_mask(df: pd.DataFrame) -> pd.Series:
    bad = df["date"].isna()
    if "revenue" in df.columns:
        bad = bad | df["revenue"].isna()
    return bad


def _dup_mask(df: pd.DataFrame) -> pd.Series:
    cols = [c for c in df.columns if not c.startswith("_flag")]
    return df.duplicated(subset=cols, keep="first")


# ----------------------------------------------------------------------------- automatic typing

def _typing(base: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    """Required type conversion (text -> numbers/dates). Always applied, always logged."""
    df, log = base.copy(), []

    def note(title: str, changed: int, detail: str = ""):
        log.append({"action": "auto", "title": title, "rows_before": len(df), "rows_after": len(df),
                    "rows_changed": int(changed), "detail": detail})

    for c in ID_COLS:
        if c in df.columns:
            df[c] = as_id(df[c])
    for c in TEXT_COLS:
        if c in df.columns:
            df[c] = as_text(df[c])
    for c in NUM_COLS:
        if c not in df.columns:
            continue
        orig = df[c]
        txt = as_text(orig)
        needs = (int((txt.notna() & pd.to_numeric(txt, errors="coerce").isna()).sum())
                 if not pd.api.types.is_numeric_dtype(orig) else 0)
        parsed = parse_number(orig, strip_units=(c == "quantity"))
        n_bad = int((txt.notna() & parsed.isna()).sum())
        df[c] = parsed
        if needs:
            note(f"Cleaned text-formatted numbers in '{c}' (currency symbols, commas)", needs,
                 f"{n_bad:,} value(s) could not be read as numbers and were left blank." if n_bad else "All values read cleanly.")
    d, info = parse_dates(df["date"])
    df["date"] = d
    fmts = ", ".join(f"{k}: {v:,}" for k, v in info["counts"].items())
    detail = f"Formats found: {fmts}." if fmts else ""
    if info["ambiguous"]:
        detail += " All day/month pairs were ambiguous; read as day-first (DD/MM). Check the preview if your file is month-first."
    if info["unparsed"]:
        detail += f" {info['unparsed']:,} date(s) could not be read."
    note("Converted dates to a single format", int((d.notna()).sum()), detail.strip())
    if "revenue" not in df.columns and "quantity" in df.columns and "unit_price" in df.columns:
        disc = df["discount"].fillna(0) if "discount" in df.columns else 0
        df["revenue"] = (df["quantity"] * df["unit_price"] - disc).round(2)
        note("Calculated revenue = quantity × unit price − discount", int(df["revenue"].notna().sum()))
    if "cost" not in df.columns and "unit_cost" in df.columns:
        q = df["quantity"].fillna(1) if "quantity" in df.columns else 1
        df["cost"] = (df["unit_cost"] * q).round(2)
        note("Calculated cost = unit cost × quantity", int(df["cost"].notna().sum()))
    return df, log


# ----------------------------------------------------------------------------- actions

def _ex(rows: list[dict]) -> pd.DataFrame | None:
    return pd.DataFrame(rows) if rows else None


def _p_standardise(df, ses):
    cols, rows, ex = [], 0, []
    for c in TEXT_COLS:
        if c in df.columns:
            _, mp = standardise_text(df[c])
            if mp:
                cols.append(c)
                rows += int(df[c].isin(list(mp)).sum())
                ex += [{"column": c, "found": k, "becomes": v, "rows": int((df[c] == k).sum())} for k, v in list(mp.items())[:5]]
    if not cols:
        return None
    return ActionSpec("standardise_text", "safe", "Merge names that differ only by case, spacing or punctuation",
                      "'wireless earbuds pro' and 'Wireless Earbuds Pro' are the same product. They are merged into the "
                      "most common spelling so rankings and trends are not split.", rows, True, {"columns": cols}, _ex(ex))


def _a_standardise(df, params, ses):
    changed = 0
    for c in params["columns"]:
        out, mp = standardise_text(df[c])
        changed += int(df[c].isin(list(mp)).sum())
        df[c] = out
    return df, {"rows_changed": changed}


def _p_merge(df, ses):
    maps, rows, ex = {}, 0, []
    for c in TEXT_COLS:
        if c in df.columns:
            mp = fuzzy_merge_candidates(df[c])
            if mp:
                maps[c] = mp
                rows += int(df[c].isin(list(mp)).sum())
                ex += [{"column": c, "found": k, "becomes": v, "rows": int((df[c] == k).sum())} for k, v in list(mp.items())[:6]]
    if not maps:
        return None
    return ActionSpec("merge_similar_names", "review", "Merge likely typos into the spelling they most resemble",
                      "Only rare spellings that are almost identical to a far more common one are proposed. Check the list: "
                      "two genuinely different products with near-identical names should not be merged.",
                      rows, False, {"maps": maps}, _ex(ex))


def _a_merge(df, params, ses):
    changed = 0
    for c, mp in params["maps"].items():
        changed += int(df[c].isin(list(mp)).sum())
        df[c] = df[c].map(lambda v, mp=mp: mp.get(v, v)).astype(object)
    return df, {"rows_changed": changed}


def _p_fill(df, ses):
    cols = {c: int(df[c].isna().sum()) for c in TEXT_COLS if c in df.columns and df[c].isna().any()}
    if not cols:
        return None
    return ActionSpec("fill_unknown", "safe", "Label blank names as 'Unknown'",
                      "Blank product/category/region/channel cells are labelled 'Unknown' so the revenue stays in the totals "
                      "and is visible as its own line instead of silently disappearing. Amounts are never filled in.",
                      sum(cols.values()), True, {"columns": list(cols)},
                      _ex([{"column": c, "blank cells": n} for c, n in cols.items()]))


def _a_fill(df, params, ses):
    changed = 0
    for c in params["columns"]:
        changed += int(df[c].isna().sum())
        df[c] = df[c].astype(object).where(df[c].notna(), "Unknown")
    return df, {"rows_changed": changed}


def _p_missing(df, ses):
    bad = _critical_mask(df)
    if not bad.any():
        return None
    return ActionSpec("drop_missing_critical", "review", "Exclude rows with no date or no amount",
                      "These rows cannot be placed in time or valued, so they cannot be analysed. They are removed from the "
                      "working data only; your original file is untouched. Amounts are never replaced with zero.",
                      int(bad.sum()), True, {}, df[bad].head(8).drop(columns=[c for c in df.columns if c.startswith("x_")], errors="ignore"))


def _a_missing(df, params, ses):
    bad = _critical_mask(df)
    return df[~bad].reset_index(drop=True), {"rows_changed": int(bad.sum())}


def _p_dates(df, ses):
    bad = _invalid_date_mask(df, ses.today)
    if not bad.any():
        return None
    return ActionSpec("drop_invalid_dates", "review", "Exclude rows dated in the future or before 2000",
                      "Dates this far out are almost always typing or format errors.", int(bad.sum()), True, {},
                      df[bad].head(8))


def _a_dates(df, params, ses):
    bad = _invalid_date_mask(df, ses.today)
    return df[~bad].reset_index(drop=True), {"rows_changed": int(bad.sum())}


def _p_dupes(df, ses):
    dup = _dup_mask(df)
    if not dup.any():
        return None
    has_id = bool("order_id" in df.columns and df["order_id"].notna().mean() > 0.9)
    desc = ("Rows identical in every column, including the order/invoice number, were exported twice. The first copy is kept."
            if has_id else
            "Rows identical in every column. Without an order number these could be real repeat sales (two identical "
            "items sold the same day), so this is OFF by default. Tick it only if you know they are export duplicates.")
    return ActionSpec("drop_duplicates", "safe" if has_id else "review", "Remove exact duplicate rows", desc,
                      int(dup.sum()), has_id, {}, df[dup].head(8))


def _a_dupes(df, params, ses):
    dup = _dup_mask(df)
    return df[~dup].reset_index(drop=True), {"rows_changed": int(dup.sum())}


def _p_flag_out(df, ses):
    if "_flag_outlier" in df.columns:
        return None
    m = outlier_mask(df)
    if not m.any():
        return None
    return ActionSpec("flag_outliers", "flag", "Flag suspicious amounts (likely decimal slips)",
                      "Unit prices many times above or below the product's normal price are marked, not changed. "
                      "A single slipped decimal can distort a month's revenue.", int(m.sum()), True, {}, df[m].head(8))


def _a_flag_out(df, params, ses):
    m = outlier_mask(df)
    df["_flag_outlier"] = m
    return df, {"rows_changed": int(m.sum())}


def _p_drop_out(df, ses):
    if "_flag_outlier" not in df.columns or not df["_flag_outlier"].any():
        return None
    return ActionSpec("drop_outliers", "review", "Exclude the flagged suspicious rows from analysis",
                      "Removes only the rows flagged above from the working data. Do this if you have confirmed they are errors; "
                      "leave it off if they are genuine. Your original file is untouched.", int(df["_flag_outlier"].sum()), False,
                      {}, df[df["_flag_outlier"]].head(8))


def _a_drop_out(df, params, ses):
    bad = df["_flag_outlier"].fillna(False).astype(bool)
    return df[~bad].reset_index(drop=True), {"rows_changed": int(bad.sum())}


def _p_flag_neg(df, ses):
    if "_flag_negative" in df.columns:
        return None
    m = _negative_mask(df)
    if not m.any():
        return None
    return ActionSpec("flag_negative", "flag", "Mark negative lines as returns/refunds",
                      "Lines with negative quantity or amount are kept and netted off revenue (they are refunds). "
                      "Check they really are returns, not entry errors.", int(m.sum()), True, {}, df[m].head(8))


def _a_flag_neg(df, params, ses):
    m = _negative_mask(df)
    df["_flag_negative"] = m
    return df, {"rows_changed": int(m.sum())}


ACTIONS: dict[str, Action] = {a.id: a for a in [
    Action("standardise_text", _p_standardise, _a_standardise),
    Action("merge_similar_names", _p_merge, _a_merge),
    Action("fill_unknown", _p_fill, _a_fill),
    Action("drop_missing_critical", _p_missing, _a_missing),
    Action("drop_invalid_dates", _p_dates, _a_dates),
    Action("drop_duplicates", _p_dupes, _a_dupes),
    Action("flag_outliers", _p_flag_out, _a_flag_out),
    Action("drop_outliers", _p_drop_out, _a_drop_out),
    Action("flag_negative", _p_flag_neg, _a_flag_neg),
]}
ORDER = list(ACTIONS)


# ----------------------------------------------------------------------------- session

class CleaningSession:
    """Holds the untouched original and the list of approved actions; the working data is derived."""

    def __init__(self, raw: pd.DataFrame, mapping: Mapping, today: date | None = None):
        self.raw = raw
        self.mapping = mapping
        self.today = today or date.today()
        self.base = apply_mapping(raw, mapping)
        self.typed, self._typing_log = _typing(self.base)
        self.applied: list[tuple[str, dict, dict]] = []
        self._working: pd.DataFrame | None = None

    @property
    def working(self) -> pd.DataFrame:
        if self._working is None:
            df = self.typed.copy()
            for aid, params, _ in self.applied:
                df, _ = ACTIONS[aid].apply(df, params, self)
            self._working = df
        return self._working

    def plan(self) -> list[ActionSpec]:
        out = []
        for aid in ORDER:
            spec = ACTIONS[aid].propose(self.working, self)
            if spec is not None:
                out.append(spec)
        return out

    def apply(self, ids: list[str]) -> list[dict]:
        done = []
        for aid in ORDER:
            if aid not in ids:
                continue
            spec = ACTIONS[aid].propose(self.working, self)
            if spec is None:
                continue
            before = len(self.working)
            df, info = ACTIONS[aid].apply(self.working, spec.params, self)
            self._working = df
            entry = {"action": aid, "title": spec.title, "rows_before": before, "rows_after": len(df),
                     "rows_changed": info.get("rows_changed", 0), "detail": "", "time": time.strftime("%H:%M:%S")}
            self.applied.append((aid, spec.params, entry))
            done.append(entry)
        return done

    def approve_all(self) -> list[dict]:
        done: list[dict] = []
        for _ in range(4):
            ids = [a.id for a in self.plan()]
            if not ids:
                break
            done += self.apply(ids)
        return done

    def undo(self) -> dict | None:
        if not self.applied:
            return None
        _, _, entry = self.applied.pop()
        self._working = None
        return entry

    def reset(self) -> None:
        self.applied.clear()
        self._working = None

    def canonical_frame(self) -> pd.DataFrame:
        df = self.working
        cols = [c for c in ENGINE_COLS if c in df.columns]
        return df[cols].reset_index(drop=True)

    def log_df(self) -> pd.DataFrame:
        rows = [{"step": "auto", **e} for e in self._typing_log if e["rows_changed"] or e["detail"]]
        rows += [{"step": str(i + 1), **e} for i, (_, _, e) in enumerate(self.applied)]
        cols = ["step", "title", "rows_before", "rows_after", "rows_changed", "detail"]
        return pd.DataFrame(rows, columns=cols) if rows else pd.DataFrame(columns=cols)

    def report_markdown(self) -> str:
        log = self.log_df()
        lines = ["# Data cleaning report", "",
                 f"- Original rows uploaded: **{len(self.raw):,}**",
                 f"- Rows in working data now: **{len(self.working):,}**",
                 f"- Columns mapped: {', '.join(f'{k} ← {v}' for k, v in self.mapping.selected().items())}",
                 "- The original file was not modified. Every step below was approved before it was applied.", "",
                 "| Step | What was done | Rows before | Rows after | Rows affected | Detail |", "|---|---|---:|---:|---:|---|"]
        for r in log.itertuples():
            lines.append(f"| {r.step} | {r.title} | {r.rows_before:,} | {r.rows_after:,} | {r.rows_changed:,} | {r.detail} |")
        return "\n".join(lines) + "\n"
