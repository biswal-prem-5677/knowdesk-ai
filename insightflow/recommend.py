"""Evidence-backed recommendations.

Rules are deterministic and every line of evidence is a number computed from the data. Nothing here is written by a
language model, so nothing can be invented. Each recommendation states how confident we are and why.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from .fmt import change_pct, money, number, pct, signed_money
from .periods import Period, like_for_like

CAUTION = "These are associations in your data, not proof of cause: confirm with your own records before acting."


@dataclass
class Recommendation:
    id: str
    priority: int                    # 1 = look at this first
    title: str
    what_happened: str
    evidence: list[str] = field(default_factory=list)
    why_it_matters: str = ""
    next_steps: list[str] = field(default_factory=list)
    confidence: str = "Medium"
    confidence_reason: str = ""
    caution: str = CAUTION


def build_recommendations(ctx, period: Period | None = None, max_items: int = 8) -> list[Recommendation]:
    eng = ctx.engine
    cur0 = period or ctx.last_month()
    cur, base = like_for_like(cur0, eng.as_of)
    recs: list[Recommendation] = []
    rep = ctx.drivers("revenue", cur, base)
    rows_cur = eng.q(f"SELECT COUNT(*) n FROM orders WHERE {cur.sql()}")["n"].iloc[0]
    kc, kb = eng.kpis(cur), eng.kpis(base)

    # 1. headline trend
    if rep.pct is not None and abs(rep.pct) >= 5:
        down = rep.pct < 0
        ev = rep.narrative[1:2]
        s = ctx.series("revenue", "M")[0]
        if len(s) >= 4:
            last4 = s.tail(4).to_numpy()
            if all(last4[i] < last4[i - 1] for i in (1, 2, 3)):
                ev.append(f"Revenue has fallen three months in a row ({money(last4[0])} → {money(last4[3])}).")
        recs.append(Recommendation(
            "trend", 1 if down else 3,
            f"Revenue {'fell' if down else 'rose'} {pct(abs(rep.pct))} in {cur.label}", rep.narrative[0], ev,
            "A change this size is worth explaining before it compounds." if down else "Knowing what drove the gain lets you repeat it.",
            ["Start with the biggest contributors listed in the other recommendations.",
             "Compare with the same period last year if you have it, to rule out normal seasonality."],
            "High" if (abs(rep.pct) >= 8 and rows_cur >= 300) else "Medium",
            f"Based on {int(rows_cur):,} order lines in the period; the change is large relative to normal day-to-day noise." if rows_cur >= 300
            else "The period has few order lines, so the change could be noise."))

    # 2. concentrated driver
    pt = rep.contributions.get("product")
    if pt is not None and not pt.empty and rep.delta != 0:
        lead = pt.iloc[0]
        share = lead["share_of_change"]
        if pd.notna(share) and share >= 35 and not str(lead["product"]).startswith("All other"):
            matched = rep.stockouts[rep.stockouts["product"] == lead["product"]] if not rep.stockouts.empty else rep.stockouts
            ev = [f"{lead['product']}: {money(lead['base'])} → {money(lead['current'])} ({signed_money(lead['delta'])}, "
                  f"{pct(lead['pct_change'], 0, True) if pd.notna(lead['pct_change']) else 'n/a'}), {pct(share, 0)} of the net change."]
            steps = [f"Check whether {lead['product']} was in stock and listed on every channel throughout {cur.label}.",
                     f"Check price, discount and competitor changes for {lead['product']}."]
            conf, why = "Medium", "The product accounts for most of the change, but the data alone cannot say why it sold less."
            if len(matched):
                m = matched.iloc[0]
                ev.append(f"It recorded no sales for {int(m['days'])} consecutive days ({m['start']:%d %b}–{m['end']:%d %b}) after selling on "
                          f"{m['prior_sell_rate']:.0f}% of earlier days.")
                steps.append("If it was a stock-out, set a reorder point from the demand forecast so it does not recur.")
                conf, why = "High", "A sales gap this long on a product that normally sells every day is very unlikely to be chance."
            down = rep.delta < 0
            recs.append(Recommendation(
                "driver", 1 if (down and len(matched)) else 2,
                f"{lead['product']} explains {pct(share, 0)} of the {'decline' if down else 'growth'}",
                rep.narrative[min(2, len(rep.narrative) - 1)] if len(rep.narrative) > 2 else ev[0], ev,
                "Fixing one product is far cheaper than fixing the whole business." if down else "A single winner is a signal to protect stock and promote it.",
                steps, conf, why))

    # 3. stock-outs
    so = ctx.stockouts()
    if not so.empty:
        recent = so[so["end"] >= pd.Timestamp(eng.as_of) - pd.Timedelta(days=60)]
        if not recent.empty:
            ev = [f"{r['product']}: no sales {r['start']:%d %b}–{r['end']:%d %b} ({int(r['days'])} days), est. lost sales {money(r['est_lost_revenue'])}"
                  f"{' (still ongoing)' if r['ongoing'] else ''}." for _, r in recent.head(4).iterrows()]
            tot = recent["est_lost_revenue"].sum()
            recs.append(Recommendation(
                "stockouts", 1 if recent["ongoing"].any() else 2,
                f"{len(recent)} product{'s' if len(recent) > 1 else ''} went quiet for {int(recent['days'].min())}+ days",
                f"Products that normally sell regularly had unusually long gaps with no sales, worth roughly {money(tot)} in missed revenue.", ev,
                "Lost sales from stock-outs are the most avoidable kind of revenue loss.",
                ["Confirm against your stock records whether these were stock-outs, delistings or listing problems.",
                 "Set a reorder point per product (see the restock table if you uploaded stock levels)."]
                + (["Some gaps are still ongoing: check these first."] if recent["ongoing"].any() else []),
                "Medium", "Sales data cannot prove a stock-out: a delisting or supplier issue looks identical. The gap itself is statistically very unlikely to be chance."))

    # 4. margin / discount erosion
    if kc.get("margin_pct") is not None and kb.get("margin_pct") is not None:
        dm = kc["margin_pct"] - kb["margin_pct"]
        dd = (kc.get("discount_rate") or 0) - (kb.get("discount_rate") or 0)
        if dm <= -1.0 or dd >= 2.0:
            ev = [f"Gross margin {pct(kb['margin_pct'])} → {pct(kc['margin_pct'])} ({dm:+.1f} points)."]
            steps = ["Review who approved the discounts and whether they bought extra volume.", "Set a maximum discount per product and region."]
            if kc.get("discount_rate") is not None:
                gross = kc["revenue"] / (1 - kc["discount_rate"] / 100)
                extra = dd / 100 * gross
                ev.append(f"Discount rate {pct(kb['discount_rate'])} → {pct(kc['discount_rate'])}; about {money(extra)} of extra discount was given.")
            if rep.discount_by is not None and not rep.discount_by.empty and rep.discount_by.iloc[0]["change_pp"] >= 3:
                t = rep.discount_by.iloc[0]
                dim = rep.discount_by.columns[0]
                ev.append(f"Biggest rise in {t[dim]}: {pct(t['base_%'])} → {pct(t['current_%'])}.")
                steps.insert(0, f"Look at discounting in {t[dim]} first.")
            recs.append(Recommendation("margin", 2, "Margin is being eroded by discounting" if dd >= 2 else "Gross margin slipped",
                                       f"Gross margin moved {dm:+.1f} points versus {base.label}.", ev,
                                       "Each point of margin lost is profit given away on every sale.", steps, "High",
                                       "This is direct arithmetic on discount and cost columns, not an estimate."))

    # 5. customers
    wb = ctx.winback()
    if wb is not None and len(wb) >= 3:
        ev = [f"{r['customer_id']}: {int(r['orders'])} orders, usually every {r['typical_gap_days']:.0f} days, none for {int(r['days_since_last'])} days."
              for _, r in wb.head(3).iterrows()]
        recs.append(Recommendation(
            "winback", 3, f"{len(wb)} loyal customers are overdue to reorder",
            f"These customers have each bought 3+ times and are now at least twice past their usual gap. Together they have spent {money(wb['revenue'].sum())}.",
            ev, "Repeat customers are the cheapest revenue you have; a short personal nudge often recovers some.",
            ["Send a personal message or reminder to the top names (download the full list in the Customers section).",
             "Offer help or a small incentive rather than a blanket discount."],
            "Medium", "Based on each customer's own past rhythm; some will have paused or moved elsewhere for good."))
    conc = ctx.concentration()
    if conc and conc["top_share_of_revenue"] >= 40:
        recs.append(Recommendation(
            "concentration", 4, "Revenue depends on a small group of customers",
            f"The top {conc['top_n']:,} customers (10%) account for {pct(conc['top_share_of_revenue'], 0)} of revenue.", [],
            "Losing a few of them would be felt immediately.", ["Protect these relationships with service reviews and early access offers.",
                                                                   "Track their order rhythm weekly."], "High", "Direct calculation on all customers."))

    # 6. thin-margin sellers
    if eng.has("cost") and eng.has("product"):
        q = ctx.quadrant("product", cur)
        flagged = q["table"][q["table"]["flag"] == "High sales, thin margin"]
        if len(flagged):
            ev = [f"{r['product']}: {money(r['revenue'])} revenue at {pct(r['margin_pct'])} margin (shop average {pct(q['overall_margin'])})."
                  for _, r in flagged.head(3).iterrows()]
            recs.append(Recommendation("thin_margin", 3, f"{len(flagged)} high-selling product{'s' if len(flagged) > 1 else ''} earn thin margins",
                                       "These sell a lot but keep little of each sale, so growth in them adds less profit than it appears.", ev,
                                       "Revenue rankings can hide products that barely pay for themselves.",
                                       ["Review supplier cost and selling price for these products.", "Stop discounting them before discounting higher-margin items."],
                                       "High", "Direct calculation on revenue and cost."))

    # 7. new customer acquisition
    n_cur, n_base = eng.new_customers(cur), eng.new_customers(base)
    if n_cur is not None and n_base and (base.start - eng.min_date).days >= 90 and n_base >= 20:
        ch = change_pct(n_cur, n_base)
        if ch is not None and ch <= -15:
            recs.append(Recommendation("acquisition", 3, f"New-customer acquisition slowed {pct(abs(ch), 0)}",
                                       f"{number(n_cur)} customers made their first purchase in {cur.label}, versus {number(n_base)} in {base.label}.", [],
                                       "Fewer new customers shows up in revenue one to three months later.",
                                       ["Check ad spend and marketplace listing visibility for the period.", "Compare channels to see where new customers dried up."],
                                       "Medium", "'New' means first purchase seen in this file, so customers who bought before the file starts count as new."))

    # 8. forecast outlook
    fc = ctx.forecast("revenue", "D", 30)
    if fc.can_forecast:
        t = fc.total
        conf = "High" if (fc.skill or 0) >= 15 and fc.n_folds >= 4 else ("Medium" if (fc.skill or 0) >= 3 else "Low")
        ev = [fc.summary()] + fc.warnings[:2]
        lower = t["change_pct"] is not None and t["change_pct"] <= -5
        recs.append(Recommendation("outlook", 3 if lower else 4, f"Expect about {money(t['expected'])} over the next 30 days",
                                   f"{money(t['lo80'])}–{money(t['hi80'])} is the 80% range; sales have been {'trending down' if lower else 'steady to rising'}.",
                                   ev, "Plan stock and cash for the range, not a single number.",
                                   ["Plan purchasing for the upper-middle of the range and review weekly.", "Compare each week's actuals with this range to see how much to trust it."],
                                   conf, f"Backtested on {fc.n_folds} past windows; the range was calibrated on {fc.calib_folds} past forecasts "
                                   f"(80% band covered {fc.coverage80:.0f}% of them)."))

    # 9. data quality
    prof = ctx.profile("raw")
    if prof is not None and (prof.health["score"] < 90 or any(i["severity"] == "high" for i in prof.issues)):
        top = [f"{i['title']}: {i['rows']:,} rows." for i in prof.issues[:4]]
        recs.append(Recommendation("data_quality", 2 if prof.health["score"] < 70 else 5,
                                   f"The uploaded file needed cleaning (health score {prof.health['score']}/100)",
                                   "Problems in the raw export would have changed the numbers if left in.", top,
                                   "Wrong inputs give confident-looking wrong answers.",
                                   ["Ask whoever exports the file to fix the source (consistent dates, no duplicate exports).",
                                    "Review the cleaning log to confirm each fix was right for your business."], "High", "Counted directly from the file."))

    recs.sort(key=lambda r: (r.priority, {"High": 0, "Medium": 1, "Low": 2}[r.confidence]))
    return recs[:max_items]
