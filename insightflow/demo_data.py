"""Synthetic demo business with *planted, known causes*.

Why synthetic: every feature (cleaning, driver analysis, anomaly detection, Q&A) can be verified against
ground truth, and no real customer data is ever needed for a demo. All numbers are fictional.

Planted in the data (see `DemoBundle.truth`):
  * Wireless Earbuds Pro has no sales between 9 and 23 Oct 2026 (a stock-out).
  * East region gets heavy extra discounts from 1 Oct 2026 (price/margin erosion).
  * New-customer acquisition and order volume dip ~4% in Oct 2026.
  * A site outage on 17 Aug 2025 and one bulk order on 14 Mar 2026 (anomalies).
  * The "messy" export has duplicates, text-formatted amounts, mixed date formats, name variants,
    typos, blanks and a few decimal-slip outliers.
"""
from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

PRODUCTS = [  # name, category, list price, gross margin, popularity weight
    ("Wireless Earbuds Pro", "Electronics", 2499, 0.38, 9.0),
    ("Bluetooth Speaker Mini", "Electronics", 1799, 0.35, 5.0),
    ("Fast Charger 65W", "Electronics", 1299, 0.12, 6.0),
    ("USB-C Cable 2m", "Electronics", 349, 0.45, 9.0),
    ("Smartwatch Active", "Electronics", 3999, 0.30, 3.0),
    ("Power Bank 20000mAh", "Electronics", 1899, 0.25, 4.5),
    ("Air Fryer 4L", "Home & Kitchen", 5499, 0.10, 3.2),
    ("Steel Water Bottle 1L", "Home & Kitchen", 599, 0.50, 7.0),
    ("Non-stick Pan Set", "Home & Kitchen", 1999, 0.35, 3.0),
    ("Electric Kettle 1.5L", "Home & Kitchen", 1199, 0.28, 4.0),
    ("Storage Container Set", "Home & Kitchen", 799, 0.42, 4.5),
    ("LED Desk Lamp", "Home & Kitchen", 999, 0.40, 3.5),
    ("Cotton Kurta", "Fashion", 1299, 0.52, 6.0),
    ("Running Shoes", "Fashion", 2999, 0.40, 3.5),
    ("Denim Jacket", "Fashion", 2499, 0.45, 2.5),
    ("Canvas Backpack", "Fashion", 1499, 0.48, 3.5),
    ("Leather Wallet", "Fashion", 799, 0.55, 4.0),
    ("Vitamin C Serum", "Beauty", 699, 0.60, 5.0),
    ("Sunscreen SPF50", "Beauty", 449, 0.55, 5.5),
    ("Herbal Shampoo 500ml", "Beauty", 399, 0.50, 6.0),
    ("Beard Trimmer", "Beauty", 1599, 0.30, 3.0),
    ("Yoga Mat 6mm", "Fitness", 899, 0.45, 4.0),
    ("Resistance Band Set", "Fitness", 549, 0.55, 4.0),
    ("Adjustable Dumbbells", "Fitness", 3499, 0.30, 2.0),
]
STOCKOUT_PRODUCT = "Wireless Earbuds Pro"
STOCKOUT_WINDOW = ("2026-10-09", "2026-10-23")
EAST_DISCOUNT_FROM = "2026-10-01"
OUTAGE_DATE = "2025-08-17"
SPIKE_DATE = "2026-03-14"

MESSY_COLUMNS = {
    "date": "Invoice Date", "order_id": "Invoice No", "customer_id": "Party Name", "product": "Item Name",
    "category": "Item Group", "region": "Zone", "channel": "Sales Channel", "quantity": "Qty", "unit_price": "Rate",
    "discount": "Disc", "revenue": "Amount", "cost": "Total Cost (COGS)",
}


@dataclass
class DemoBundle:
    clean: pd.DataFrame          # ground-truth transactions
    messy: pd.DataFrame          # what a client might actually upload (all text)
    expected_clean: pd.DataFrame  # what a perfect cleaning of `messy` should produce
    stock: pd.DataFrame
    truth: dict


def _inr(x: float) -> str:
    neg, x = x < 0, abs(x)
    ip, fp = f"{x:.2f}".split(".")
    if len(ip) > 3:
        head = re.sub(r"(\d)(?=(\d\d)+$)", r"\1,", ip[:-3])
        ip = head + "," + ip[-3:]
    return ("-" if neg else "") + ip + "." + fp


def make_demo(seed: int = 7, start: str = "2025-01-01", end: str = "2026-10-31") -> DemoBundle:
    rng = np.random.default_rng(seed)
    days = pd.date_range(start, end, freq="D")
    nd = len(days)
    names = [p[0] for p in PRODUCTS]
    cats = np.array([p[1] for p in PRODUCTS])
    price = np.array([p[2] for p in PRODUCTS], float)
    margin = np.array([p[3] for p in PRODUCTS], float)
    pop = np.array([p[4] for p in PRODUCTS], float)
    logp = np.log(pop / pop.sum())
    P = len(PRODUCTS)
    regions = np.array(["North", "South", "West", "East"])
    channels = np.array(["Website", "Amazon", "Flipkart", "Offline"])
    rw, cw = np.array([0.30, 0.27, 0.24, 0.19]), np.array([0.45, 0.25, 0.18, 0.12])

    n_cust = 2200
    jw = np.linspace(1.5, 0.8, nd) * np.where(days >= pd.Timestamp(EAST_DISCOUNT_FROM), 0.5, 1.0)
    join_idx = rng.choice(nd, size=n_cust, p=jw / jw.sum())
    join_idx[:200] = 0
    activity = rng.lognormal(0.0, 1.0, n_cust)
    dow = np.array([0.95, 0.92, 0.93, 0.97, 1.05, 1.18, 1.12])
    ear = names.index(STOCKOUT_PRODUCT)
    so0, so1 = pd.Timestamp(STOCKOUT_WINDOW[0]), pd.Timestamp(STOCKOUT_WINDOW[1])
    oct1, outage = pd.Timestamp(EAST_DISCOUNT_FROM), pd.Timestamp(OUTAGE_DATE)

    acc: dict[str, list] = {k: [] for k in ("di", "oid", "cust", "prod", "reg", "ch", "qty", "drate")}
    oid_base = 0
    for di, d in enumerate(days):
        lam = (38 * 1.014 ** (di / 30.4) * dow[d.weekday()] * (1 + 0.03 * np.sin(2 * np.pi * (d.month - 2) / 12))
               * rng.lognormal(0, 0.07))
        if d == outage:
            lam *= 0.04
        if d >= oct1:
            lam *= 0.96
        n_orders = int(rng.poisson(lam))
        if n_orders == 0:
            continue
        active = np.flatnonzero(join_idx <= di)
        w = activity[active] / activity[active].sum()
        cust = rng.choice(active, size=n_orders, p=w)
        reg = rng.choice(4, size=n_orders, p=rw)
        ch = rng.choice(4, size=n_orders, p=cw)
        nl = 1 + np.minimum(2, rng.poisson(0.45, n_orders))
        top = np.argsort(-(rng.gumbel(size=(n_orders, P)) + logp), axis=1)[:, :3]
        mask = np.arange(3)[None, :] < nl[:, None]
        prod, order_idx = top[mask], np.repeat(np.arange(n_orders), nl)
        keep = ~((prod == ear) & bool(so0 <= d <= so1))
        prod, order_idx = prod[keep], order_idx[keep]
        if prod.size == 0:
            continue
        uniq, inv = np.unique(order_idx, return_inverse=True)
        L = prod.size
        qty = 1 + np.minimum(3, rng.poisson(np.where(price[prod] > 1500, 0.35, 0.7)))
        drate = np.where(rng.random(L) < 0.30, rng.uniform(0.05, 0.15, L), 0.0)
        east = (reg[order_idx] == 3) & (d >= oct1) & (rng.random(L) < 0.9)
        drate = np.where(east, rng.uniform(0.15, 0.30, L), drate)
        for k, v in (("di", np.full(L, di)), ("oid", oid_base + inv.reshape(-1) + 1), ("cust", cust[order_idx]),
                     ("prod", prod), ("reg", reg[order_idx]), ("ch", ch[order_idx]), ("qty", qty), ("drate", drate)):
            acc[k].append(v)
        oid_base += len(uniq)

    a = {k: np.concatenate(v) for k, v in acc.items()}
    df = pd.DataFrame({
        "date": days[a["di"]].astype("datetime64[ns]"),
        "order_id": [f"ORD-{n:06d}" for n in a["oid"]],
        "customer_id": [f"C{c + 1:04d}" for c in a["cust"]],
        "product": [names[i] for i in a["prod"]],
        "category": cats[a["prod"]],
        "region": regions[a["reg"]],
        "channel": channels[a["ch"]],
        "quantity": a["qty"].astype(float),
        "unit_price": price[a["prod"]],
    })
    gross = df["quantity"] * df["unit_price"]
    df["discount"] = (gross * a["drate"]).round(2)
    df["revenue"] = (gross - df["discount"]).round(2)
    df["cost"] = (gross * (1 - margin[a["prod"]])).round(2)

    spk = names.index("Bluetooth Speaker Mini")
    g = 150 * price[spk]
    bulk = pd.DataFrame([{
        "date": pd.Timestamp(SPIKE_DATE), "order_id": "ORD-BULK1", "customer_id": "C9001", "product": names[spk],
        "category": cats[spk], "region": "West", "channel": "Offline", "quantity": 150.0, "unit_price": price[spk],
        "discount": round(g * 0.12, 2), "revenue": round(g * 0.88, 2), "cost": round(g * (1 - margin[spk]), 2)}])
    df = pd.concat([df, bulk], ignore_index=True)

    ret = df[(rng.random(len(df)) < 0.004) & (df["quantity"] > 0)].copy()
    ret["date"] = ret["date"] + pd.to_timedelta(rng.integers(3, 11, len(ret)), unit="D")
    ret = ret[ret["date"] <= pd.Timestamp(end)]
    ret["order_id"] = "RET-" + ret["order_id"].str.replace("ORD-", "", regex=False)
    for c in ("quantity", "discount", "revenue", "cost"):
        ret[c] = -ret[c]
    df = pd.concat([df, ret], ignore_index=True).sort_values(["date", "order_id", "product"]).reset_index(drop=True)
    df["date"] = df["date"].astype("datetime64[ns]")

    last30 = df[(df["date"] > pd.Timestamp(end) - pd.Timedelta(days=30)) & (df["quantity"] > 0)]
    avg = (last30.groupby("product")["quantity"].sum() / 30).reindex(names).fillna(0.2)
    cover = rng.choice([3, 6, 12, 20, 35, 60], size=P, p=[0.1, 0.15, 0.2, 0.2, 0.2, 0.15])
    stock = pd.DataFrame({"product": names, "stock_on_hand": np.round(avg.values * cover).astype(int),
                          "lead_time_days": rng.choice([5, 7, 10, 14], size=P)})

    messy, expected, planted = _make_messy(df, rng)
    truth = {
        "stockout_product": STOCKOUT_PRODUCT, "stockout_window": STOCKOUT_WINDOW,
        "east_discount_from": EAST_DISCOUNT_FROM, "outage_date": OUTAGE_DATE, "spike_date": SPIKE_DATE,
        "low_margin_products": [p[0] for p in PRODUCTS if p[3] <= 0.12], **planted,
    }
    return DemoBundle(df, messy, expected.reset_index(drop=True), stock, truth)


def _make_messy(clean: pd.DataFrame, rng: np.random.Generator):
    df = clean.copy().reset_index(drop=True)
    for c in ("order_id", "customer_id", "product", "category", "region", "channel"):
        df[c] = df[c].astype(object)
    n = len(df)
    pos = rng.permutation(np.flatnonzero((df["quantity"] > 0).to_numpy()))
    cut = np.cumsum([0, 5, 3, int(0.008 * n), int(0.005 * n), int(0.10 * n), int(0.005 * n)])
    idx_out, idx_nd, idx_mp, idx_mr, idx_var, idx_typo = (pos[cut[i]:cut[i + 1]] for i in range(6))

    exp = df.copy()
    exp.loc[idx_mp, "product"] = "Unknown"
    exp.loc[idx_mr, "region"] = "Unknown"
    exp = exp.drop(index=np.concatenate([idx_out, idx_nd]))

    m = df.copy()
    m.loc[idx_out, "unit_price"] = m.loc[idx_out, "unit_price"] * 100   # decimal slips
    m.loc[idx_out, "revenue"] = m.loc[idx_out, "revenue"] * 100
    m.loc[idx_mp, "product"] = None
    m.loc[idx_mr, "region"] = None

    def variant(s: str) -> str:
        r = int(rng.integers(3))
        return s.lower() if r == 0 else (s.upper() if r == 1 else f"  {s} ")
    m.loc[idx_var, "product"] = [variant(s) for s in m.loc[idx_var, "product"]]
    m.loc[idx_typo, "product"] = [s[:k] + s[k + 1:] for s, k in zip(m.loc[idx_typo, "product"], rng.integers(2, 6, len(idx_typo)))]

    r = rng.random(n)
    d = m["date"]
    fmt = np.where(r < 0.55, d.dt.strftime("%Y-%m-%d").to_numpy(dtype=object),
                   np.where(r < 0.85, d.dt.strftime("%d/%m/%Y").to_numpy(dtype=object),
                            d.dt.strftime("%d-%b-%y").to_numpy(dtype=object)))
    m["date"] = pd.Series(fmt, index=m.index, dtype=object)
    m.loc[idx_nd, "date"] = None

    def money_text(col: str, share: float) -> pd.Series:
        vals, styles, out = m[col].to_numpy(float), rng.random(n), []
        for v, s in zip(vals, styles):
            if s < share / 2:
                out.append(f"₹{_inr(v)}")
            elif s < share:
                out.append(f"Rs. {_inr(v)}")
            else:
                out.append(f"{v:.2f}")
        return pd.Series(out, index=m.index, dtype=object)

    m["revenue"] = money_text("revenue", 0.30)
    m["unit_price"] = money_text("unit_price", 0.20)
    for c in ("discount", "cost"):
        m[c] = m[c].map(lambda v: f"{v:.2f}").astype(object)
    m["quantity"] = m["quantity"].map(lambda v: str(int(v))).astype(object)

    ok = np.setdiff1d(np.arange(n), np.concatenate([idx_out, idx_nd]))
    dup = m.iloc[rng.choice(ok, size=140, replace=False)]
    m = pd.concat([m, dup], ignore_index=True).sample(frac=1, random_state=int(rng.integers(1_000_000))).reset_index(drop=True)
    m = m.rename(columns=MESSY_COLUMNS)[list(MESSY_COLUMNS.values())]
    planted = {"n_duplicates": 140, "n_outliers": len(idx_out), "n_missing_dates": len(idx_nd),
               "n_missing_product": len(idx_mp), "n_missing_region": len(idx_mr),
               "n_name_variants": len(idx_var), "n_typos": len(idx_typo)}
    return m, exp, planted


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Write the synthetic demo files to a folder.")
    ap.add_argument("--out", default="data/sample")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    b = make_demo(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    b.messy.to_csv(out / "demo_orders_messy.csv", index=False)
    b.clean.to_csv(out / "demo_orders_clean.csv", index=False)
    b.stock.to_csv(out / "demo_stock.csv", index=False)
    print(f"Wrote {len(b.messy):,} messy rows, {len(b.clean):,} clean rows to {out}/")
