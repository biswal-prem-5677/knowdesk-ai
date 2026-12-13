"""Dataset intelligence: what is in the file, what is wrong with it, and a transparent health score."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .cleaning import (CleaningSession, NUM_COLS, TEXT_COLS, _critical_mask, _invalid_date_mask, _negative_mask,
                       outlier_mask)
from .fmt import money
from .parsing import as_text, fuzzy_merge_candidates, parse_dates, standardise_text


@dataclass
class DatasetProfile:
    summary: dict
    issues: list[dict]
    columns: pd.DataFrame
    health: dict      # {"score": int, "components": DataFrame}


def profile_dataset(ses: CleaningSession, stage: str = "raw") -> DatasetProfile:
    """stage='raw' profiles the upload as received; stage='current' profiles the working data."""
    if stage == "raw":
        base, typed = ses.base, ses.typed
    else:
        base = typed = ses.working
    n = max(len(base), 1)

    key_cols = [c for c in ("date", "revenue", "product", "customer_id", "region") if c in base.columns]
    miss_share = {c: float(as_text(base[c]).isna().mean()) if not pd.api.types.is_numeric_dtype(base[c])
                  and not pd.api.types.is_datetime64_any_dtype(base[c]) else float(base[c].isna().mean())
                  for c in key_cols}
    crit_missing = float(np.mean(list(miss_share.values()))) if miss_share else 0.0

    text_num = {}
    for c in NUM_COLS:
        if c in base.columns and not pd.api.types.is_numeric_dtype(base[c]):
            t = as_text(base[c])
            needs = t.notna() & pd.to_numeric(t, errors="coerce").isna()
            if needs.any():
                text_num[c] = int(needs.sum())
    text_num_share = max([v / n for v in text_num.values()], default=0.0)

    _, dinfo = parse_dates(base["date"])
    fmts = {k: v for k, v in dinfo["counts"].items() if v}
    mixed_dates = sum(1 for v in fmts.values() if v / n >= 0.05) >= 2

    tmp = typed.copy()
    variant_rows, variant_cols = 0, []
    for c in TEXT_COLS:
        if c in tmp.columns:
            out, mp = standardise_text(tmp[c])
            tmp[c] = out
            k = int(typed[c].isin(list(mp)).sum())
            k += int(tmp[c].isin(list(fuzzy_merge_candidates(tmp[c]))).sum())
            if k:
                variant_rows += k
                variant_cols.append(c)
    dup = int(tmp.duplicated(subset=[c for c in tmp.columns if not c.startswith("_flag")]).sum())
    out_mask = outlier_mask(typed)
    n_out = int(out_mask.sum())
    out_rev = float(typed.loc[out_mask, "revenue"].sum()) if (n_out and "revenue" in typed.columns) else 0.0
    tot_rev = float(typed["revenue"].abs().sum()) if "revenue" in typed.columns else 0.0
    out_share = abs(out_rev) / tot_rev if tot_rev else 0.0
    neg = _negative_mask(typed)
    n_neg = int(neg.sum())
    mismatch = 0
    if {"revenue", "quantity"} <= set(typed.columns):
        mismatch = int((((typed["revenue"] > 0) & (typed["quantity"] < 0)) | ((typed["revenue"] < 0) & (typed["quantity"] > 0))).sum())
    bad_dates = int(_invalid_date_mask(typed, ses.today).sum())
    unparsed_num = 0
    for c in NUM_COLS:
        if c in base.columns:
            unparsed_num += int((as_text(base[c]).notna() & typed[c].isna()).sum())
    unparsed_dates = int(dinfo["unparsed"]) if stage == "raw" else 0
    missing_crit_rows = int(_critical_mask(typed).sum())

    d = typed["date"].dropna()
    span = (d.max() - d.min()).days + 1 if len(d) else 0
    distinct_days = int(d.dt.normalize().nunique()) if len(d) else 0
    gap_days = max(span - distinct_days, 0)
    gap_share = gap_days / span if span else 0.0

    invalid_share = (unparsed_num + unparsed_dates + bad_dates + mismatch) / n
    comps = [
        ("Completeness", 25, f"{crit_missing:.1%} of key cells blank", 25 * min(1, crit_missing * 4)),
        ("Uniqueness", 15, f"{dup:,} duplicate rows ({dup / n:.2%})", 15 * min(1, dup / n * 20)),
        ("Consistency", 25, f"text-formatted numbers {text_num_share:.0%}; mixed date formats {'yes' if mixed_dates else 'no'}; "
                            f"name variants {variant_rows / n:.1%}",
         25 * float(np.mean([min(1, text_num_share * 3), 1.0 if mixed_dates else 0.0, min(1, variant_rows / n * 5)]))),
        ("Validity", 20, f"{unparsed_num + unparsed_dates + bad_dates + mismatch:,} unreadable or impossible values",
         20 * min(1, invalid_share * 20)),
        ("Outliers", 10, f"{n_out:,} suspicious amounts worth {money(out_rev)} ({out_share:.1%} of revenue)", 10 * min(1, max(n_out / n * 200, out_share * 50))),
        ("Date coverage", 5, f"{gap_days:,} days with no rows in a {span:,}-day span", 5 * min(1, gap_share * 10)),
    ]
    comp_df = pd.DataFrame([{"Check": a, "Max points lost": b, "What was measured": c, "Points lost": round(p, 1)}
                            for a, b, c, p in comps])
    score = int(round(max(0.0, 100 - sum(p for *_, p in comps))))

    issues: list[dict] = []

    def add(sev, title, rows, detail, impact, fix):
        if rows:
            issues.append({"severity": sev, "title": title, "rows": int(rows), "detail": detail, "impact": impact, "fix": fix})

    add("high", "Duplicate rows", dup, "Rows repeated exactly.", "Inflates revenue and order counts.", "Remove exact duplicate rows")
    add("high", "Suspicious amounts", n_out, f"Unit price far from the product's normal price; together worth {money(out_rev)} ({out_share:.1%} of revenue).",
        "One slipped decimal can distort a month's revenue and margin.", "Flag, then review before excluding")
    add("high", "Rows without a date or amount", missing_crit_rows, "Cannot be placed in time or valued.",
        "Understates totals.", "Exclude rows with no date or no amount")
    if mixed_dates:
        add("high", "Mixed date formats", sum(fmts.values()), "; ".join(f"{k}: {v:,}" for k, v in fmts.items()),
            "A day/month swap puts sales in the wrong month.", "Dates are converted to one format automatically")
    for c, v in text_num.items():
        add("medium", f"'{c}' stored as text", v, "Values such as '₹1,299.00' or 'Rs. 2,499'.",
            "Cannot be summed until converted.", "Converted automatically")
    add("medium", "Names that differ only by spelling or case", variant_rows, f"Columns: {', '.join(variant_cols)}",
        "The same product appears as several, splitting rankings and trends.", "Merge names / merge likely typos")
    blanks = {c: int(as_text(base[c]).isna().sum()) for c in TEXT_COLS if c in base.columns}
    add("medium", "Blank product/category/region values", sum(blanks.values()),
        ", ".join(f"{c}: {v:,}" for c, v in blanks.items() if v), "Revenue with no label hides in reports.", "Label blanks as 'Unknown'")
    add("low", "Negative lines", n_neg, "Negative quantity or amount.", "Treated as refunds and netted off revenue.", "Mark as returns")
    add("low", "Quantity/amount sign mismatch", mismatch, "Positive amount with negative quantity or vice versa.",
        "Possible data-entry error.", "Review manually")
    add("low", "Dates in the future or before 2000", bad_dates, "Almost always format errors.", "Misplaces sales in time.",
        "Exclude rows dated outside a valid range")
    add("low", "Days with no data", gap_days, f"{gap_days:,} calendar days have no rows.",
        "A missing export period would bias trends and forecasts.", "Check the export covers the full period")
    order = {"high": 0, "medium": 1, "low": 2}
    issues.sort(key=lambda i: (order[i["severity"]], -i["rows"]))

    cols = []
    for c in ses.raw.columns:
        mapped = next((k for k, v in ses.mapping.selected().items() if v == c), "")
        s = ses.raw[c]
        cols.append({"Column": c, "Used as": mapped or "(not used)", "Blank %": round(float(as_text(s).isna().mean() * 100), 1),
                     "Unique values": int(as_text(s).nunique()), "Examples": ", ".join(as_text(s).dropna().astype(str).head(3).tolist())})
    n_num = sum(1 for c in ses.raw.columns if (mp := next((k for k, v in ses.mapping.selected().items() if v == c), None)) and mp in NUM_COLS)
    summary = {
        "rows": len(base), "columns": ses.raw.shape[1], "date_min": d.min() if len(d) else None, "date_max": d.max() if len(d) else None,
        "span_days": span, "distinct_days": distinct_days, "gap_days": gap_days, "numeric_columns": n_num,
        "categorical_columns": sum(1 for c in ses.mapping.selected() if c in TEXT_COLS + ["order_id", "customer_id"]),
        "missing_share": float(crit_missing), "duplicates": dup, "suspicious_amounts": n_out,
        "columns_needing_attention": len(set(text_num) | set(variant_cols) | ({"date"} if mixed_dates else set())),
        "potential_anomalies": n_out + mismatch + bad_dates,
    }
    return DatasetProfile(summary, issues, pd.DataFrame(cols), {"score": score, "components": comp_df})
