"""Column mapping: detect which uploaded column plays which business role.

Detection is deterministic (header synonyms + content checks). The user always confirms it in the UI.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import pandas as pd

from .parsing import parse_dates, parse_number

FIELDS: dict[str, dict] = {
    "date": dict(label="Order date", kind="date", priority=0, syn=[
        "date", "orderdate", "invoicedate", "billdate", "transactiondate", "txndate", "saledate", "salesdate",
        "createdat", "orderedat", "datetime", "timestamp", "bookingdate", "voucherdate", "day", "purchasedate"]),
    "revenue": dict(label="Revenue / amount", kind="number", priority=1, syn=[
        "revenue", "sales", "amount", "totalamount", "saleamount", "netamount", "total", "invoicevalue",
        "lineamount", "grossamount", "turnover", "value", "netsales", "itemtotal", "sellingamount", "salesamount",
        "orderamount", "ordervalue", "linetotal", "netrevenue"]),
    "quantity": dict(label="Quantity", kind="number", priority=2, syn=[
        "quantity", "qty", "units", "unitssold", "pieces", "pcs", "nos", "count", "orderquantity", "qtysold"]),
    "unit_price": dict(label="Unit price", kind="number", priority=3, syn=[
        "unitprice", "price", "rate", "sellingprice", "mrp", "priceperunit", "itemprice", "saleprice", "listprice"]),
    "order_id": dict(label="Order / invoice ID", kind="id", priority=4, syn=[
        "orderid", "orderno", "ordernumber", "ordno", "invoiceno", "invoicenumber", "invoiceid", "billno",
        "receiptno", "transactionid", "txnid", "voucherno", "orderref", "invoice"]),
    "customer_id": dict(label="Customer", kind="id", priority=5, syn=[
        "customerid", "customer", "customername", "clientid", "client", "party", "partyname", "buyer",
        "customercode", "userid", "accountname", "custid", "buyername"]),
    "product": dict(label="Product / item", kind="cat", priority=6, syn=[
        "product", "productname", "item", "itemname", "sku", "description", "article", "itemdescription",
        "goods", "service", "productid", "skuname"]),
    "category": dict(label="Category", kind="cat", priority=7, syn=[
        "category", "productcategory", "itemgroup", "group", "department", "itemcategory", "subcategory",
        "productgroup", "producttype", "itemtype"]),
    "region": dict(label="Region / city / state", kind="cat", priority=8, syn=[
        "region", "state", "city", "area", "zone", "location", "territory", "district", "branch", "store",
        "outlet", "market", "shippingcity", "shipstate"]),
    "channel": dict(label="Sales channel", kind="cat", priority=9, syn=[
        "channel", "source", "saleschannel", "platform", "marketplace", "medium", "mode", "orderchannel"]),
    "cost": dict(label="Total cost (COGS)", kind="number", priority=10, syn=[
        "cost", "totalcost", "cogs", "costofgoods", "costofgoodssold", "purchasecost", "linecost", "totalcostcogs"]),
    "unit_cost": dict(label="Unit cost", kind="number", priority=11, syn=[
        "unitcost", "costprice", "cp", "itemcost", "purchaseprice", "buyingprice", "costperunit"]),
    "discount": dict(label="Discount amount", kind="number", priority=12, syn=[
        "discount", "discountamount", "disc", "rebate", "markdown", "discountvalue"]),
}
CANONICAL_ORDER = list(FIELDS)
THRESHOLD = 0.55


def _norm(h) -> str:
    return re.sub(r"[^a-z0-9]", "", str(h).lower())


def _name_score(col_norm: str, syns: list[str]) -> float:
    best = 0.0
    for s in syns:
        if col_norm == s:
            return 1.0
        if len(s) >= 4 and s in col_norm:
            best = max(best, 0.75)
        elif len(col_norm) >= 4 and col_norm in s:
            best = max(best, 0.6)
    return best


def _content_score(kind: str, sample: pd.Series) -> float:
    if sample.empty:
        return 0.0
    if kind == "date":
        return float(parse_dates(sample)[0].notna().mean())
    num_share = float(parse_number(sample, strip_units=True).notna().mean())
    if kind == "number":
        return num_share
    uniq = sample.nunique() / len(sample)
    if kind == "id":
        return 1.0 if uniq > 0.02 else 0.3
    return 1.0 if (num_share < 0.5 and uniq < 0.5) else 0.3


@dataclass
class Mapping:
    fields: dict[str, str | None]
    confidence: dict[str, float] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def selected(self) -> dict[str, str]:
        return {k: v for k, v in self.fields.items() if v}

    def problems(self) -> list[str]:
        f, out = self.fields, []
        if not f.get("date"):
            out.append("No date column selected.")
        if not f.get("revenue") and not (f.get("quantity") and f.get("unit_price")):
            out.append("Select a revenue/amount column, or both quantity and unit price.")
        chosen = [v for v in f.values() if v]
        if len(chosen) != len(set(chosen)):
            out.append("The same column is used for more than one field.")
        return out


def detect_mapping(df: pd.DataFrame) -> Mapping:
    n = len(df)
    sample_n = min(300, n)
    cands = []
    for col in df.columns:
        sample = df[col].dropna()
        if len(sample) > sample_n:
            sample = sample.sample(sample_n, random_state=0)
        cn = _norm(col)
        for canon, meta in FIELDS.items():
            ns = _name_score(cn, meta["syn"])
            if ns == 0:
                continue
            score = 0.65 * ns + 0.35 * _content_score(meta["kind"], sample)
            if score >= THRESHOLD:
                cands.append((score, meta["priority"], canon, col))
    cands.sort(key=lambda c: (-c[0], c[1]))
    fields: dict[str, str | None] = {k: None for k in FIELDS}
    conf: dict[str, float] = {}
    used: set[str] = set()
    for score, _, canon, col in cands:
        if fields[canon] is None and col not in used:
            fields[canon], conf[canon] = col, round(score, 2)
            used.add(col)
    notes = []
    if not fields["date"]:  # content-only fallback: a single strongly date-like column
        for col in df.columns:
            if col not in used and _content_score("date", df[col].dropna().head(300)) >= 0.97:
                fields["date"], conf["date"] = col, 0.6
                used.add(col)
                notes.append(f"'{col}' looks like dates, so it was suggested for the date field.")
                break
    if not fields["revenue"] and fields["quantity"] and fields["unit_price"]:
        notes.append("No revenue column found: revenue will be calculated as quantity × unit price − discount.")
    return Mapping(fields, conf, notes)


def apply_mapping(df: pd.DataFrame, mapping: Mapping) -> pd.DataFrame:
    """Return a frame with canonical column names for mapped columns; unmapped columns are kept as x_<name>."""
    sel = mapping.selected()
    rename = {src: canon for canon, src in sel.items()}
    out = df.rename(columns=rename)
    keep = [c for c in CANONICAL_ORDER if c in out.columns]
    extras = [c for c in out.columns if c not in rename.values()]
    base = out[keep].copy()
    for c in extras:
        base[f"x_{c}"] = out[c]
    return base
