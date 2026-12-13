"""Driver analysis: *why* did a metric change between two periods?

Everything here is arithmetic on the data, not a model: contributions by dimension, a price/volume/mix
split, and an orders-versus-order-value split. The parts add up exactly to the total change.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .anomalies import detect_stockouts
from .engine import Engine
from .fmt import change_pct, money, number, pct, signed_money
from .metrics import DIMENSIONS, METRICS
from .periods import Period

ADDITIVE = ("revenue", "profit", "units", "returns")


@dataclass
class DriverReport:
    metric: str
    cur: Period
    base: Period
    base_value: float
    cur_value: float
    delta: float
    pct: float | None
    contributions: dict = field(default_factory=dict)       # dim -> DataFrame
    pvm: dict | None = None                                   # totals: price, volume, mix, new_lost
    pvm_by: dict = field(default_factory=dict)                # dim -> DataFrame
    orders_aov: dict | None = None
    discount_by: pd.DataFrame | None = None
    stockouts: pd.DataFrame = field(default_factory=pd.DataFrame)
    narrative: list[str] = field(default_factory=list)
    caveats: list[str] = field(default_factory=list)
    sql: list[str] = field(default_factory=list)


def contributions(eng: Engine, metric: str, cur: Period, base: Period, dim: str, top: int = 8):
    a, sql_a = eng.breakdown(metric, base, by=dim)
    b, sql_b = eng.breakdown(metric, cur, by=dim)
    m = (a.rename(columns={metric: "base"}).merge(b.rename(columns={metric: "current"}), on=dim, how="outer")
         .fillna({"base": 0.0, "current": 0.0}))
    m[dim] = m[dim].fillna("(blank)")
    m["delta"] = m["current"] - m["base"]
    total = float(m["delta"].sum())
    m["pct_change"] = np.where(m["base"].abs() > 1e-9, m["delta"] / m["base"].abs() * 100, np.nan)
    m["share_of_change"] = np.where(abs(total) > 1e-9, m["delta"] / total * 100, np.nan)
    m = m.sort_values("delta", ascending=bool(total < 0)).reset_index(drop=True)
    if len(m) > top:
        rest = m.iloc[top:]
        row = {dim: f"All other ({len(rest)})", "base": rest["base"].sum(), "current": rest["current"].sum(),
               "delta": rest["delta"].sum()}
        row["pct_change"] = row["delta"] / abs(row["base"]) * 100 if abs(row["base"]) > 1e-9 else np.nan
        row["share_of_change"] = row["delta"] / total * 100 if abs(total) > 1e-9 else np.nan
        m = pd.concat([m.iloc[:top], pd.DataFrame([row])], ignore_index=True)
    return m, [sql_a, sql_b]


def price_volume_mix(eng: Engine, cur: Period, base: Period, by: str | None = None):
    """Split the revenue change into price, volume, mix and new/lost-product effects. Sums to the total."""
    if not (eng.has("product") and eng.has("quantity")):
        return None, None
    grp = ["product"] + ([by] if by and by != "product" and eng.has(by) else [])
    sel = ", ".join(f"COALESCE({g}, '(blank)') AS {g}" for g in grp)
    gb = ", ".join(str(i + 1) for i in range(len(grp)))

    def pull(p: Period) -> pd.DataFrame:
        return eng.q(f"SELECT {sel}, SUM(revenue) AS rev, SUM(quantity) AS qty FROM orders WHERE {p.sql()} GROUP BY {gb}")

    m = pull(base).merge(pull(cur), on=grp, how="outer", suffixes=("0", "1")).fillna(0.0)
    cont = (m["qty0"] > 0) & (m["qty1"] > 0)
    p0 = np.where(m["qty0"] > 0, m["rev0"] / m["qty0"].where(m["qty0"] > 0, 1), 0.0)
    p1 = np.where(m["qty1"] > 0, m["rev1"] / m["qty1"].where(m["qty1"] > 0, 1), 0.0)
    m["price"] = np.where(cont, (p1 - p0) * m["qty1"], 0.0)
    m["vol"] = np.where(cont, (m["qty1"] - m["qty0"]) * p0, 0.0)
    m["new_lost"] = np.where(cont, 0.0, m["rev1"] - m["rev0"])
    q0c, r0c, q1c = m.loc[cont, "qty0"].sum(), m.loc[cont, "rev0"].sum(), m.loc[cont, "qty1"].sum()
    pure = (q1c - q0c) * (r0c / q0c) if q0c > 0 else 0.0
    totals = {"price": float(m["price"].sum()), "volume": float(pure), "mix": float(m["vol"].sum() - pure),
              "new_lost": float(m["new_lost"].sum())}
    totals["total"] = sum(totals.values())
    by_tbl = None
    if by and by != "product" and by in grp:
        by_tbl = (m.groupby(by)[["price", "vol", "new_lost"]].sum().rename(columns={"vol": "volume_and_mix"}))
        by_tbl["total"] = by_tbl.sum(axis=1)
        by_tbl = by_tbl.sort_values("price").reset_index()
    return totals, by_tbl


def explain_change(eng: Engine, metric: str, cur: Period, base: Period, dims: list[str] | None = None,
                   top: int = 6) -> DriverReport:
    k_cur, k_base = eng.kpis(cur, [metric])[metric], eng.kpis(base, [metric])[metric]
    k_cur, k_base = k_cur or 0.0, k_base or 0.0
    rep = DriverReport(metric, cur, base, k_base, k_cur, k_cur - k_base, change_pct(k_cur, k_base))
    label = METRICS[metric].label
    if metric not in ADDITIVE + ("orders",):
        rep.caveats.append(f"A driver breakdown is not defined for '{label}' (it is a ratio). Compare it by segment instead.")
    dims = [d for d in (dims or ["product", "region", "category", "channel"]) if eng.has(d)]
    if metric == "orders":
        dims = [d for d in dims if d in ("region", "channel")]
    if metric in ADDITIVE + ("orders",):
        for d in dims:
            rep.contributions[d], sqls = contributions(eng, metric, cur, base, d, top)
            rep.sql += sqls[:1] + sqls[1:]
    if metric == "revenue":
        rep.pvm, _ = price_volume_mix(eng, cur, base)
        for d in [x for x in dims if x in ("region", "channel", "category")][:2]:
            _, tbl = price_volume_mix(eng, cur, base, by=d)
            if tbl is not None:
                rep.pvm_by[d] = tbl
        o0, o1 = eng.kpis(base, ["orders"])["orders"], eng.kpis(cur, ["orders"])["orders"]
        if o0 and o1:
            a0, a1 = k_base / o0, k_cur / o1
            rep.orders_aov = {"orders_base": o0, "orders_cur": o1, "aov_base": a0, "aov_cur": a1,
                              "order_effect": (o1 - o0) * a0, "aov_effect": o1 * (a1 - a0)}
        if eng.has("discount"):
            dim = "region" if eng.has("region") else ("channel" if eng.has("channel") else None)
            if dim:
                d0, _ = eng.breakdown("discount_rate", base, by=dim)
                d1, _ = eng.breakdown("discount_rate", cur, by=dim)
                t = d0.rename(columns={"discount_rate": "base_%"}).merge(d1.rename(columns={"discount_rate": "current_%"}), on=dim)
                t["change_pp"] = t["current_%"] - t["base_%"]
                rep.discount_by = t.sort_values("change_pp", ascending=False).reset_index(drop=True)
    try:
        so = detect_stockouts(eng)
        if not so.empty:
            so = so[(so["end"] >= pd.Timestamp(cur.start)) & (so["start"] <= pd.Timestamp(cur.end))]
        rep.stockouts = so
    except Exception:  # noqa: BLE001 - evidence is optional
        rep.stockouts = pd.DataFrame()
    rep.narrative = _narrate(rep, eng)
    rep.caveats += ["These are contributions to the change, not proof of cause. Use them to decide where to look first.",
                    "Both periods are compared like-for-like on the same data; returns are netted off revenue."]
    return rep


def _verb(delta: float) -> str:
    return "rose" if delta > 0 else "fell" if delta < 0 else "was flat"


def _narrate(r: DriverReport, eng: Engine) -> list[str]:
    kind = METRICS[r.metric].kind
    fv = (lambda x: money(x)) if kind == "money" else (lambda x: number(x))
    out = [f"{METRICS[r.metric].label} {_verb(r.delta)} {pct(abs(r.pct)) if r.pct is not None else ''} "
           f"from {fv(r.base_value)} in {r.base.label} to {fv(r.cur_value)} in {r.cur.label}"
           f"{' (' + (signed_money(r.delta) if kind == 'money' else number(r.delta)) + ')' if r.delta else ''}.".replace("  ", " ")]
    if r.orders_aov and abs(r.delta) > 0:
        o = r.orders_aov
        oc, ac = change_pct(o["orders_cur"], o["orders_base"]), change_pct(o["aov_cur"], o["aov_base"])
        out.append(f"Orders {_verb(o['orders_cur'] - o['orders_base'])} {pct(abs(oc or 0))} ({number(o['orders_base'])} → "
                   f"{number(o['orders_cur'])}) and average order value {_verb(o['aov_cur'] - o['aov_base'])} {pct(abs(ac or 0))} "
                   f"({money(o['aov_base'])} → {money(o['aov_cur'])}): {signed_money(o['order_effect'])} from the number of orders "
                   f"and {signed_money(o['aov_effect'])} from order size.")
    for dim in ("product", "region", "category", "channel"):
        t = r.contributions.get(dim)
        if t is None or t.empty:
            continue
        lead = t.iloc[0]
        if abs(lead["delta"]) < 1e-9 or str(lead[dim]).startswith("All other"):
            continue
        sh = lead["share_of_change"]
        pc = lead["pct_change"]
        out.append(f"By {dim}, the largest {'drag' if r.delta < 0 else 'lift'} was {lead[dim]} "
                   f"({signed_money(lead['delta']) if kind == 'money' else number(lead['delta'])}"
                   f"{', ' + pct(pc, 0, True) if pd.notna(pc) else ''}"
                   f"{', about ' + pct(abs(sh), 0) + ' of the net change' if pd.notna(sh) and abs(sh) >= 5 else ''}).")
        if dim == "product" and len(t) > 1 and pd.notna(t.iloc[1]["share_of_change"]) and abs(t.iloc[1]["delta"]) > 0.25 * abs(lead["delta"]) \
                and not str(t.iloc[1][dim]).startswith("All other"):
            out[-1] = out[-1][:-1] + f"; next was {t.iloc[1][dim]} ({signed_money(t.iloc[1]['delta'])})."
    if r.pvm:
        p = r.pvm
        out.append(f"Price and discounting effect {signed_money(p['price'])}, sales volume {signed_money(p['volume'])}, "
                   f"product mix {signed_money(p['mix'])}, products that appeared or stopped selling {signed_money(p['new_lost'])}.")
    if r.discount_by is not None and not r.discount_by.empty:
        t = r.discount_by.iloc[0]
        if t["change_pp"] >= 1.5:
            dim = r.discount_by.columns[0]
            out.append(f"Discounting rose most in {t[dim]}: {pct(t['base_%'])} → {pct(t['current_%'])} of pre-discount sales.")
    if not r.stockouts.empty:
        for _, s in r.stockouts.sort_values("est_lost_revenue", ascending=False).head(2).iterrows():
            out.append(f"{s['product']} recorded no sales for {int(s['days'])} consecutive days "
                       f"({s['start']:%d %b}–{s['end']:%d %b}) after selling on {s['prior_sell_rate']:.0f}% of days before. "
                       f"Check stock availability; the lost sales are roughly {money(s['est_lost_revenue'])}.")
    return out
