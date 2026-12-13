"""Vetted analysis tools. The only things a question can trigger, whether routed by rules or chosen by an LLM.

Each tool returns a ToolResult holding a plain-English summary, the evidence table, the SQL that ran, the columns
used and machine-readable facts. An LLM may only *narrate* these results; it never computes a number itself.
"""
from __future__ import annotations

import inspect
import math
import re
from dataclasses import dataclass, field
from datetime import date

import numpy as np
import pandas as pd

from ..context import AnalysisContext
from ..drivers import contributions
from ..fmt import change_pct, fmt_value, money, number, pct, signed_money
from ..metrics import DIM_LABELS, DIMENSIONS, METRICS, TIME_GRAINS, MetricUnavailable
from ..periods import Period, days_period, last_complete, like_for_like, month_period, parse_periods, previous_period
from ..scenarios import base_numbers, run_scenario
from ..sql_guard import SQLGuardError

PERIOD_HELP = ("A period such as 'October 2026', 'Q3 2026', '2025', 'last month', 'last 30 days', 'year to date', 'all time', "
               "or an ISO range '2026-10-01..2026-10-31'. Omit for the latest complete month.")


class ToolError(Exception):
    pass


@dataclass
class ToolResult:
    name: str
    args: dict
    ok: bool = True
    error: str | None = None
    summary: str = ""
    table: pd.DataFrame | None = None
    extra_tables: dict = field(default_factory=dict)
    sql: list = field(default_factory=list)
    columns: list = field(default_factory=list)
    chart: dict | None = None
    facts: dict = field(default_factory=dict)
    caveats: list = field(default_factory=list)
    notes: list = field(default_factory=list)
    followups: list = field(default_factory=list)
    definitions: list = field(default_factory=list)


def label_ts(ts, grain: str) -> str:
    ts = pd.Timestamp(ts)
    return {"month": ts.strftime("%B %Y"), "quarter": f"Q{(ts.month - 1) // 3 + 1} {ts.year}", "year": str(ts.year),
            "week": f"week of {ts:%d %b %Y}"}.get(grain, f"{ts:%d %b %Y}")


def pstr(p: Period) -> str:
    """Re-parseable text for a period: calendar labels keep their meaning ('October 2026'), others become ISO ranges."""
    if p.kind in ("month", "quarter", "year"):
        return p.label
    return f"{p.start.isoformat()}..{p.end.isoformat()}"


def _in(label: str) -> str:
    return "over all time" if label == "all time" else f"in {label}"


def _scope(filters: dict | None) -> str:
    return (" (" + ", ".join(f"{k}: {', '.join(map(str, v))}" for k, v in filters.items()) + ")") if filters else ""


def _plural_dim(d: str) -> str:
    return {"product": "products", "category": "categories", "region": "regions", "channel": "channels", "customer_id": "customers"}[d]


class Toolbox:
    def __init__(self, ctx: AnalysisContext):
        self.ctx = ctx
        self.eng = ctx.engine

    # ------------------------------------------------------------------ helpers
    def resolve(self, text, default: Period | None = None) -> tuple[Period, list[str]]:
        eng, notes = self.eng, []
        if text is None or str(text).strip() == "":
            return default, notes
        t = str(text).strip()
        if t.lower() in ("all", "all time", "overall", "everything", "ever", "total"):
            return Period(eng.min_date, eng.as_of, "all time", "range"), notes
        m = re.fullmatch(r"(\d{4}-\d{2}-\d{2})\s*(?:\.\.|to|/|–)\s*(\d{4}-\d{2}-\d{2})", t)
        if m:
            a, b = date.fromisoformat(m.group(1)), date.fromisoformat(m.group(2))
            p = Period(a, b, f"{a:%d %b %Y} – {b:%d %b %Y}", "range")
        elif re.fullmatch(r"\d{4}-\d{2}", t):
            p = month_period(int(t[:4]), int(t[5:]))
        else:
            ps = parse_periods(t, eng.as_of)
            if not ps:
                raise ToolError(f"I could not read the period '{text}'. Try 'October 2026', 'Q3 2026', 'last 30 days' or '2026-10-01..2026-10-31'.")
            p = ps[0]
        if p.note:
            notes.append(p.note)
        if p.end < eng.min_date or p.start > eng.as_of:
            raise ToolError(f"There is no data for {p.label}. Your data covers {eng.min_date:%d %b %Y} to {eng.as_of:%d %b %Y}.")
        return p, notes

    def clip(self, p: Period) -> tuple[Period, list[str]]:
        c = p.clip(self.eng.min_date, self.eng.as_of) or p
        notes = []
        if c.end < p.end or c.start > p.start:
            notes.append(f"{p.label} is only partly covered (data runs {self.eng.min_date:%d %b %Y} – {self.eng.as_of:%d %b %Y}); "
                         f"using {c.start:%d %b} – {c.end:%d %b %Y}.")
            c = Period(c.start, c.end, f"{p.label} (to {c.end:%d %b})" if c.end < p.end else p.label, c.kind)
        return c, notes

    def _metric(self, key: str) -> str:
        key = (key or "revenue").lower()
        if key not in METRICS:
            raise ToolError(f"Unknown metric '{key}'. Available: {', '.join(self.eng.available_metrics())}.")
        self.eng.metric_expr(key)
        return key

    def _by(self, by):
        if by in (None, "", "none"):
            return None
        by = {"customer": "customer_id", "customers": "customer_id", "city": "region", "state": "region"}.get(str(by).lower(), str(by).lower())
        if by not in DIMENSIONS + TIME_GRAINS:
            raise ToolError(f"Cannot break down by '{by}'. Options: {', '.join(self.eng.available_dimensions() + TIME_GRAINS)}.")
        return by

    # ------------------------------------------------------------------ tools
    def kpi_summary(self, period=None):
        p, notes = self.resolve(period, self.ctx.last_month())
        cur, base = like_for_like(p, self.eng.as_of)
        keys = [k for k in ["revenue", "orders", "units", "aov", "customers", "profit", "margin_pct", "discount_rate", "returns"]
                if k in self.eng.available_metrics()]
        kc, kb = self.eng.kpis(cur, keys), self.eng.kpis(base, keys)
        rows, facts = [], {"period": cur.label, "previous_period": base.label}
        for k in keys:
            ch = change_pct(kc[k], kb[k]) if METRICS[k].kind != "pct" else (None if kc[k] is None or kb[k] is None else kc[k] - kb[k])
            rows.append({"metric": k, "label": METRICS[k].label, "kind": METRICS[k].kind, "current": kc[k], "previous": kb[k], "change": ch})
            facts[k], facts[f"{k}_previous"], facts[f"{k}_change"] = kc[k], kb[k], ch
        s = f"In {cur.label}, revenue was {money(kc['revenue'])} ({pct(facts['revenue_change'], 1, True)} versus {base.label})"
        if kc.get("orders"):
            s += f", from {number(kc['orders'])} orders averaging {money(kc.get('aov'))}"
        if kc.get("margin_pct") is not None:
            s += f", with a gross margin of {pct(kc['margin_pct'])}"
        s += "."
        return ToolResult("kpi_summary", {"period": period}, summary=s, table=pd.DataFrame(rows), notes=notes, facts=facts,
                          sql=["-- one query computes every KPI for each period (see Metric definitions)"],
                          columns=["date", "revenue", "order_id", "quantity", "customer_id", "cost", "discount"],
                          definitions=[f"{METRICS[k].label}: {METRICS[k].definition}" for k in keys[:5]],
                          followups=[f"Why did revenue change in {cur.label}?", "What will revenue be over the next 30 days?"])

    def metric_breakdown(self, metric="revenue", period=None, by=None, order="desc", top=None, filters=None):
        metric, by = self._metric(metric), self._by(by)
        order = "asc" if str(order).lower().startswith("asc") else "desc"
        p, notes = self.resolve(period, Period(self.eng.min_date, self.eng.as_of, "all time", "range"))
        p, n2 = self.clip(p)
        notes += n2
        kind, label = METRICS[metric].kind, METRICS[metric].label
        filters = {k: v for k, v in (filters or {}).items() if k != by}
        top = int(top) if top else None
        if by is None:
            v = self.eng.kpis(p, [metric], filters)[metric]
            s = f"{label} {_in(p.label)}{_scope(filters)}: {fmt_value(v, kind)}."
            facts = {"value": v, "period": p.label}
            if p.kind in ("month", "quarter", "year", "week"):
                cur, base = like_for_like(p, self.eng.as_of)
                bv = self.eng.kpis(base, [metric], filters)[metric]
                ch = change_pct(v, bv)
                if ch is not None and kind != "pct":
                    s = s[:-1] + f", {pct(ch, 1, True)} versus {base.label} ({fmt_value(bv, kind)})."
                    facts.update(previous=bv, change_pct=ch)
            return ToolResult("metric_breakdown", dict(metric=metric, period=period), summary=s, facts=facts, notes=notes,
                              table=pd.DataFrame([{"period": p.label, metric: v}]), sql=[f"SELECT {self.eng.metric_expr(metric)} AS {metric} FROM orders {self.eng.where(p, filters)}"],
                              columns=["date", "revenue"], definitions=[METRICS[metric].definition],
                              followups=[f"Show {label.lower()} by month", f"Why did {label.lower()} change?"])
        if by in TIME_GRAINS:
            if top:
                df, sql = self.eng.breakdown(metric, p, by=by, filters=filters, order=order, limit=top, by_value=True)
            else:
                df, sql = self.eng.breakdown(metric, p, by=by, filters=filters)
                df = df.tail(36)
            if df.empty:
                raise ToolError("No data for that selection.")
            labels = [label_ts(t, by) for t in df[by]]
            facts = {"members": labels, "values": df[metric].tolist(), "top_label": labels[0], "top_value": float(df[metric].iloc[0])}
            if top:
                word = "highest" if order == "desc" else "lowest"
                s = (f"The {word} {label.lower()} {by} was {labels[0]} at {fmt_value(df[metric].iloc[0], kind)}."
                     if top == 1 else f"The {top} {word} {label.lower()} {by}s: " + "; ".join(f"{l} ({fmt_value(v, kind)})" for l, v in zip(labels, df[metric])) + ".")
                chart = {"type": "bar", "x": by, "y": metric, "title": f"{label} by {by}"}
            else:
                peak = df.loc[df[metric].idxmax()]
                s = (f"{label} by {by}, {p.label if p.label != 'all time' else 'all time'}: latest {labels[-1]} {fmt_value(df[metric].iloc[-1], kind)}; "
                     f"peak {label_ts(peak[by], by)} {fmt_value(peak[metric], kind)}.")
                chart = {"type": "line", "x": by, "y": metric, "title": f"{label} by {by}"}
            return ToolResult("metric_breakdown", dict(metric=metric, by=by, period=period), summary=s, table=df, sql=[sql], notes=notes,
                              facts=facts, chart=chart, columns=["date", "revenue"], definitions=[METRICS[metric].definition],
                              followups=[f"Why did {label.lower()} change in {labels[-1]}?", "What will happen over the next 30 days?"])
        n = top or 10
        df, sql = self.eng.breakdown(metric, p, by=by, filters=filters, order=order, limit=n)
        df[by] = df[by].fillna("(blank)")
        if METRICS[metric].additive:
            tot = self.eng.kpis(p, [metric], filters)[metric]
            df["share_pct"] = df[metric] / tot * 100 if tot else np.nan
        names = df[by].astype(str).tolist()
        word = "Top" if order == "desc" else "Bottom"
        lead = "; ".join(f"{a} ({fmt_value(v, kind)}" + (f", {pct(sp, 1 if sp < 10 else 0)} of the total" if "share_pct" in df.columns and pd.notna(sp) else "") + ")"
                         for a, v, sp in zip(names[:3], df[metric][:3], df.get("share_pct", pd.Series([np.nan] * len(df)))[:3]))
        s = f"{word} {_plural_dim(by)} by {label.lower()} {_in(p.label)}{_scope(filters)}: {lead}."
        return ToolResult("metric_breakdown", dict(metric=metric, by=by, period=period, top=top), summary=s, table=df, sql=[sql], notes=notes,
                          facts={"members": names, "values": df[metric].tolist(), "top_label": names[0], "top_value": float(df[metric].iloc[0]), "period": p.label},
                          chart={"type": "bar", "x": by, "y": metric, "title": f"{label} by {DIM_LABELS[by].lower()}"},
                          columns=["date", by, "revenue"], definitions=[METRICS[metric].definition],
                          followups=[f"Which {_plural_dim(by)} are declining?", f"Show {label.lower()} by month"])

    def compare_periods(self, metric="revenue", period_a=None, period_b=None, by=None):
        metric, by = self._metric(metric), self._by(by)
        if by in TIME_GRAINS:
            raise ToolError("Choose a product, category, region, channel or customer to break the comparison down by.")
        pa, notes = self.resolve(period_a, self.ctx.last_month())
        if period_b:
            pb, n2 = self.resolve(period_b)
            notes += n2
            cur, c1 = self.clip(pa)
            base, c2 = self.clip(pb)
            notes += c1 + c2
            if (c1 or c2) and abs(cur.days - base.days) > 3:
                n = min(cur.days, base.days)
                cur = Period(cur.start, cur.start + pd.Timedelta(days=n - 1).to_pytimedelta(), cur.label if "(to" in cur.label else cur.label + f" (first {n} days)", cur.kind)
                base = Period(base.start, base.start + pd.Timedelta(days=n - 1).to_pytimedelta(), base.label + f" (first {n} days)", base.kind)
                notes.append(f"Both periods were shortened to the same {n} days so the comparison is fair.")
        else:
            cur, base = like_for_like(pa, self.eng.as_of)
            if cur.end < pa.end:
                notes.append(f"{pa.label} is incomplete; compared the same {cur.days} days of {base.label.split(' (')[0]}.")
        kind, label = METRICS[metric].kind, METRICS[metric].label
        a, b = self.eng.kpis(cur, [metric])[metric], self.eng.kpis(base, [metric])[metric]
        delta = None if a is None or b is None else a - b
        ch = change_pct(a, b) if kind != "pct" else delta
        s = f"{label}: {cur.label} {fmt_value(a, kind)} versus {base.label} {fmt_value(b, kind)}"
        if delta is not None:
            s += f", a change of {signed_money(delta) if kind == 'money' else (f'{delta:+.1f} points' if kind == 'pct' else number(delta))}"
            if ch is not None and kind != "pct":
                s += f" ({pct(ch, 1, True)})"
        s += "."
        res = ToolResult("compare_periods", dict(metric=metric, period_a=period_a, period_b=period_b, by=by), summary=s, notes=notes,
                         facts={"a_value": a, "b_value": b, "delta": delta, "delta_pct": ch, "a_label": cur.label, "b_label": base.label},
                         table=pd.DataFrame([{"period": cur.label, metric: a}, {"period": base.label, metric: b}]),
                         sql=[f"-- {cur.label}", f"SELECT {self.eng.metric_expr(metric)} FROM orders {self.eng.where(cur)}",
                              f"-- {base.label}", f"SELECT {self.eng.metric_expr(metric)} FROM orders {self.eng.where(base)}"],
                         columns=["date", "revenue"], definitions=[METRICS[metric].definition],
                         followups=[f"Why did {label.lower()} change?", f"Compare by product"])
        if by and METRICS[metric].additive:
            t, _ = contributions(self.eng, metric, cur, base, by, top=10)
            res.table = t
            res.chart = {"type": "bar", "x": by, "y": "delta", "title": f"Change in {label.lower()} by {DIM_LABELS[by].lower()}"}
        return res

    def explain_change(self, metric="revenue", period=None, baseline=None):
        metric = self._metric(metric)
        p, notes = self.resolve(period, self.ctx.last_month())
        if baseline:
            b, n2 = self.resolve(baseline)
            notes += n2
            cur, base = self.clip(p)[0], self.clip(b)[0]
        else:
            cur, base = like_for_like(p, self.eng.as_of)
            if cur.end < p.end:
                notes.append(f"{p.label} is incomplete; compared with the same {cur.days} days of the previous period.")
        rep = self.ctx.drivers(metric, cur, base)
        t = rep.contributions.get("product")
        facts = {"delta": rep.delta, "delta_pct": rep.pct, "base_value": rep.base_value, "cur_value": rep.cur_value,
                 "period": cur.label, "baseline": base.label}
        if t is not None and len(t):
            facts.update(top_product=str(t.iloc[0]["product"]), top_product_delta=float(t.iloc[0]["delta"]),
                         top_product_share=None if pd.isna(t.iloc[0]["share_of_change"]) else float(t.iloc[0]["share_of_change"]))
        if len(rep.stockouts):
            facts["stockout_products"] = rep.stockouts["product"].tolist()
        if rep.pvm:
            facts.update({f"pvm_{k}": v for k, v in rep.pvm.items()})
        if rep.discount_by is not None and len(rep.discount_by):
            facts["discount_top"] = str(rep.discount_by.iloc[0, 0])
        first = next((d for d in ("product", "region", "category", "channel") if d in rep.contributions), None)
        extra = {f"By {d}": tb for d, tb in rep.contributions.items() if d != first}
        if rep.discount_by is not None:
            extra["Discount rate by " + rep.discount_by.columns[0]] = rep.discount_by
        for d, tb in rep.pvm_by.items():
            extra[f"Price / volume effect by {d}"] = tb
        return ToolResult("explain_change", dict(metric=metric, period=period, baseline=baseline), summary=rep.narrative[0] + ("\n\n" + "\n".join("- " + x for x in rep.narrative[1:]) if len(rep.narrative) > 1 else ""),
                          table=rep.contributions.get(first) if first else None, extra_tables=extra, sql=rep.sql[:4], notes=notes,
                          facts=facts, caveats=rep.caveats, definitions=[METRICS[metric].definition],
                          chart={"type": "waterfall", "x": first, "y": "delta", "title": f"What moved {METRICS[metric].label.lower()}: {base.label} → {cur.label}"} if first else None,
                          columns=["date", "revenue", "product", "region", "quantity", "discount"],
                          followups=["What will happen over the next 30 days?", "Which products have high sales but low profit?"])

    def top_decliners(self, dimension="product", metric="revenue", months=3, top=5, direction="decline"):
        dim, metric = self._by(dimension), self._metric(metric)
        if dim in TIME_GRAINS or not self.eng.has(dim):
            raise ToolError("Pick product, category, region, channel or customer.")
        months = max(1, min(int(months), 12))
        end = last_complete("month", self.eng.as_of)
        y, m = end.start.year, end.start.month
        idx = y * 12 + m - 1
        def mstart(i): return date(i // 12, i % 12 + 1, 1)
        cur = Period(mstart(idx - months + 1), end.end, f"the last {months} months", "range")
        base = Period(mstart(idx - 2 * months + 1), mstart(idx - months + 1) - pd.Timedelta(days=1).to_pytimedelta(), f"the {months} months before", "range")
        if base.start < self.eng.min_date:
            raise ToolError(f"Needs at least {2 * months} months of data to compare trends.")
        t, sqls = contributions(self.eng, metric, cur, base, dim, top=100000)
        t = t[~t[dim].astype(str).str.startswith("All other")]
        t = t[t["base"] >= 0.01 * t["base"].sum()]
        if direction == "growth":
            t = t[t["delta"] > 0].sort_values("pct_change", ascending=False).head(int(top))
        else:
            t = t[t["delta"] < 0].sort_values("pct_change").head(int(top))
        word = "growing" if direction == "growth" else "declining"
        if t.empty:
            s = f"No {_plural_dim(dim)} are {word} meaningfully over {cur.label} versus {base.label}."
        else:
            s = (f"{_plural_dim(dim).capitalize()} with {METRICS[metric].label.lower()} {word}, {cur.label} versus {base.label}: "
                 + "; ".join(f"{r[dim]} ({pct(r['pct_change'], 0, True)}, {signed_money(r['delta'])})" for _, r in t.iterrows()) + ".")
        return ToolResult("top_decliners", dict(dimension=dim, metric=metric, months=months, direction=direction), summary=s, table=t.reset_index(drop=True),
                          sql=sqls, facts={"members": t[dim].astype(str).tolist(), "values": t["pct_change"].tolist()},
                          chart={"type": "bar", "x": dim, "y": "pct_change", "title": f"{word.capitalize()} {_plural_dim(dim)}"},
                          columns=["date", dim, "revenue"], caveats=["Members with under 1% of the earlier period's total are ignored as too small to judge."],
                          followups=[f"Why did revenue change for {t.iloc[0][dim]}?" if len(t) else "Show revenue by month"])

    def profit_quadrant(self, dimension="product", period=None):
        dim = self._by(dimension)
        if not self.eng.has("cost"):
            raise ToolError("This needs a cost column (cost of goods) which is not in the dataset.")
        p, notes = self.resolve(period, Period(self.eng.min_date, self.eng.as_of, "all time", "range"))
        p, n2 = self.clip(p)
        q = self.ctx.quadrant(dim, p)
        t = q["table"]
        flagged = t[t["flag"] == "High sales, thin margin"]
        if flagged.empty:
            s = f"No {_plural_dim(dim)} combine high sales with a clearly thin margin {_in(p.label)} (overall margin {pct(q['overall_margin'])})."
        else:
            s = (f"{_plural_dim(dim).capitalize()} with high sales but thin margins {_in(p.label)} (overall margin {pct(q['overall_margin'])}): "
                 + "; ".join(f"{r[dim]} ({money(r['revenue'])} at {pct(r['margin_pct'])})" for _, r in flagged.iterrows()) + ".")
        return ToolResult("profit_quadrant", dict(dimension=dim, period=period), summary=s, table=t, sql=[q["sql"]], notes=notes + n2,
                          facts={"members": flagged[dim].astype(str).tolist(), "overall_margin": q["overall_margin"]},
                          chart={"type": "scatter", "x": "revenue", "y": "margin_pct", "label": dim, "title": "Sales versus margin"},
                          columns=["date", dim, "revenue", "cost"], definitions=[METRICS["margin_pct"].definition],
                          caveats=["'High sales' = top 40% by revenue; 'thin margin' = at least 8 points below the overall margin."],
                          followups=["What if I increase prices by 5%?"])

    def forecast(self, metric="revenue", horizon_days=30, product=None):
        metric = self._metric(metric)
        h = max(7, min(int(horizon_days or 30), 90))
        filt, freq = None, "D"
        if product:
            names = {str(v).lower(): v for v in self.ctx.known_values("product")}
            if str(product).lower() not in names:
                raise ToolError(f"I don't know a product called '{product}'.")
            filt, freq = {"product": [names[str(product).lower()]]}, "W"
        hh = max(2, math.ceil(h / 7)) if freq == "W" else h
        fc = self.ctx.forecast(metric, freq, hh, filt)
        unit = "week" if freq == "W" else "day"
        if not fc.can_forecast:
            raise ToolError(fc.summary())
        hist = fc.history.tail(120 if freq == "D" else 40).rename("actual").reset_index().rename(columns={"index": "date"})
        t = fc.total
        return ToolResult("forecast", dict(metric=metric, horizon_days=h, product=product), summary=fc.summary(), table=fc.table.copy(),
                          extra_tables={"Recent history": hist, "Model comparison (backtest)": fc.leaderboard.copy()}, sql=["-- history from: "
                          f"SELECT date_trunc('{'week' if freq == 'W' else 'day'}', date), {self.eng.metric_expr(metric)} FROM orders GROUP BY 1"],
                          facts={"expected": t["expected"], "lo80": t["lo80"], "hi80": t["hi80"], "lo95": t["lo95"], "hi95": t["hi95"],
                                 "previous": t["previous"], "change_pct": t["change_pct"], "model": fc.model, "baseline": fc.baseline,
                                 "skill_vs_baseline_pct": fc.skill, "coverage80_pct": fc.coverage80, "horizon": hh, "unit": unit},
                          caveats=fc.warnings + fc.assumptions, columns=["date", "revenue"],
                          chart={"type": "forecast", "title": f"{METRICS[metric].label} forecast", "freq": freq},
                          definitions=["80% range: about 8 in 10 comparable past forecasts landed inside a band calculated the same way."],
                          followups=["Which products might run out of stock?", "What if I increase prices by 5%?"])

    def what_if(self, price_change_pct=0.0, volume_change_pct=0.0, cost_change_pct=0.0, elasticity=0.0, period=None):
        p, notes = self.resolve(period, days_period(self.eng.as_of, 30))
        p, n2 = self.clip(p)
        base, sql = base_numbers(self.eng, p)
        r = run_scenario(base, float(price_change_pct or 0), float(volume_change_pct or 0), float(cost_change_pct or 0), float(elasticity or 0))
        changes = []
        for k, v in (("price", price_change_pct), ("volume", volume_change_pct), ("cost", cost_change_pct)):
            if v:
                changes.append(f"{k} {float(v):+g}%")
        row = r.table.set_index("Metric")
        s = f"Scenario ({', '.join(changes) or 'no change'}) on {p.label}: revenue {money(row.loc['Revenue', 'Current'])} → {money(row.loc['Revenue', 'Scenario'])}"
        if "Gross profit" in row.index:
            s += f"; gross profit {money(row.loc['Gross profit', 'Current'])} → {money(row.loc['Gross profit', 'Scenario'])} ({pct(row.loc['Gross profit', 'Change %'], 1, True)})"
        if r.breakeven_volume_pct is not None and price_change_pct:
            s += f". A {float(price_change_pct):+g}% price change keeps profit level only if volume changes by {pct(r.breakeven_volume_pct, 1, True)}"
        s += "."
        return ToolResult("what_if", dict(price_change_pct=price_change_pct, volume_change_pct=volume_change_pct, cost_change_pct=cost_change_pct,
                          elasticity=elasticity, period=period), summary=s, table=r.table.drop(columns="kind"), sql=[sql], notes=notes + n2,
                          facts={**r.facts, "period": p.label}, caveats=r.assumptions, columns=["date", "revenue", "cost", "quantity"],
                          followups=["What will revenue be over the next 30 days?"])

    def find_anomalies(self, period=None):
        p, notes = self.resolve(period, Period(self.eng.min_date, self.eng.as_of, "all time", "range"))
        p, n2 = self.clip(p)
        an = self.ctx.anomalies()
        an = an[(an["date"] >= pd.Timestamp(p.start)) & (an["date"] <= pd.Timestamp(p.end))]
        so = self.ctx.stockouts()
        if len(so):
            so = so[(so["end"] >= pd.Timestamp(p.start)) & (so["start"] <= pd.Timestamp(p.end))]
        parts = []
        if len(an):
            parts.append(f"{len(an)} unusual day{'s' if len(an) > 1 else ''} {_in(p.label)}: " + "; ".join(
                f"{r['date']:%d %b %Y} ({pct(r['deviation_pct'], 0, True)} versus a normal {r['date']:%A}, {money(r['actual'])})" for _, r in an.head(3).iterrows()) + ".")
        if len(so):
            parts.append("Products that stopped selling for unusually long: " + "; ".join(
                f"{r['product']} ({int(r['days'])} days from {r['start']:%d %b %Y}, about {money(r['est_lost_revenue'])} missed)" for _, r in so.head(3).iterrows()) + ".")
        if not parts:
            parts = [f"No unusual days or unexplained sales gaps found {_in(p.label)}."]
        return ToolResult("find_anomalies", dict(period=period), summary=" ".join(parts), table=an.reset_index(drop=True),
                          extra_tables={"Unusual sales gaps": so.reset_index(drop=True)} if len(so) else {}, notes=notes + n2,
                          facts={"anomaly_dates": [d.strftime("%Y-%m-%d") for d in an["date"]], "stockout_products": so["product"].tolist() if len(so) else []},
                          sql=["-- unusual days: robust comparison with the same weekday in recent weeks (MAD-based)"],
                          chart={"type": "anomalies", "title": "Daily revenue with unusual days"}, columns=["date", "revenue", "product"],
                          caveats=["An unusual day is not necessarily a problem: a bulk order or a promotion will show up too."],
                          followups=["Why did revenue change last month?"])

    def customer_insights(self, kind="segments"):
        if not self.eng.has("customer_id"):
            raise ToolError("This needs a customer column, which is not in the dataset.")
        kind = (kind or "segments").lower()
        if kind in ("top", "best"):
            return self.metric_breakdown("revenue", None, "customer_id", "desc", 10)
        if kind in ("winback", "at_risk", "lapsed"):
            wb = self.ctx.winback()
            s = (f"{len(wb)} customers who normally reorder are now at least twice past their usual gap. " +
                 ("Largest: " + "; ".join(f"{r['customer_id']} (usually every {r['typical_gap_days']:.0f} days, none for {int(r['days_since_last'])})" for _, r in wb.head(3).iterrows()) + "." if len(wb) else ""))
            return ToolResult("customer_insights", {"kind": kind}, summary=s, table=wb.head(50), facts={"count": len(wb), "members": wb["customer_id"].head(10).tolist()},
                              sql=["-- per-customer order history compared with each customer's own typical gap"], columns=["customer_id", "date", "order_id", "revenue"],
                              caveats=["Based on each customer's own past rhythm. Some will have paused for good."], followups=["Show the customer segments"])
        _, g = self.ctx.rfm()
        lead = g.sort_values("share_of_revenue", ascending=False).iloc[0]
        s = (f"Customers fall into {len(g)} segments. {lead['segment']} are {pct(lead['share_of_customers'], 0)} of customers but "
             f"{pct(lead['share_of_revenue'], 0)} of revenue. " + "; ".join(f"{r['segment']}: {int(r['customers']):,}" for _, r in g.iterrows()) + ".")
        return ToolResult("customer_insights", {"kind": "segments"}, summary=s, table=g, facts={"segments": g["segment"].tolist()},
                          sql=["-- RFM: recency, frequency and monetary scores from each customer's orders"], columns=["customer_id", "date", "order_id", "revenue"],
                          definitions=["Segments use recency (days since last order), frequency (orders) and monetary value (revenue), scored 1–5 relative to your other customers."],
                          chart={"type": "bar", "x": "segment", "y": "share_of_revenue", "title": "Share of revenue by customer segment"},
                          followups=["Which customers are overdue to reorder?"])

    def data_quality(self):
        raw, cur = self.ctx.profile("raw"), self.ctx.profile("current")
        if raw is None:
            raise ToolError("No cleaning information is available for this dataset.")
        log = self.ctx.session.log_df()
        s = (f"The file scored {raw.health['score']}/100 for data health as uploaded and {cur.health['score']}/100 after cleaning. "
             f"Main issues: " + "; ".join(f"{i['title']} ({i['rows']:,} rows)" for i in raw.issues[:4]) + ".")
        return ToolResult("data_quality", {}, summary=s, table=log, extra_tables={"Health score (after cleaning)": cur.health["components"]},
                          facts={"score_raw": raw.health["score"], "score_now": cur.health["score"]}, sql=["-- profile computed on the uploaded file"],
                          columns=["all columns"], followups=["Show a summary of last month"])

    def restock(self):
        rs = self.ctx.restock()
        if rs is None or rs.empty:
            raise ToolError("Upload a stock sheet (product, stock_on_hand, lead_time_days) in the Data workspace to get restock suggestions.")
        now = rs[rs["status"] == "Reorder now"]
        s = (f"{len(now)} product{'s' if len(now) != 1 else ''} should be reordered now"
             + (": " + "; ".join(f"{r['product']} (cover {r['days_of_cover']:.0f} days, lead time {int(r['lead_time_days'])}, order about {int(r['suggested_order_qty'])})" for _, r in now.head(3).iterrows()) if len(now) else "")
             + ".")
        return ToolResult("restock", {}, summary=s, table=rs, facts={"members": now["product"].tolist()}, sql=["-- weekly unit forecast per product + your stock sheet"],
                          columns=["date", "product", "quantity"], caveats=["Suggested quantities cover lead time plus a 7-day review period and a safety buffer (95% service level)."],
                          followups=["What will revenue be over the next 30 days?"])

    def run_sql(self, query):
        try:
            df, safe = self.eng.run_user_sql(query)
        except SQLGuardError as e:
            raise ToolError(str(e)) from e
        return ToolResult("run_sql", {"query": query}, summary=f"The query returned {len(df):,} row{'s' if len(df) != 1 else ''}.", table=df, sql=[safe],
                          facts={"rows": len(df)}, columns=["as written"],
                          caveats=["Custom SQL runs read-only on the 'orders' table. Metric definitions such as 'revenue' are not applied automatically."])

    # ------------------------------------------------------------------ dispatch
    def call(self, name: str, args: dict | None = None) -> ToolResult:
        args = dict(args or {})
        extra_notes = args.pop("_notes", [])
        fn = getattr(self, name, None)
        if name.startswith("_") or name in ("call", "specs", "resolve", "clip") or not callable(fn):
            return ToolResult(name, args, ok=False, error=f"Unknown tool '{name}'.")
        sig = inspect.signature(fn)
        kwargs = {k: v for k, v in args.items() if k in sig.parameters}
        try:
            res = fn(**kwargs)
            res.notes = list(dict.fromkeys(extra_notes + res.notes))
            return res
        except (ToolError, MetricUnavailable, ValueError, KeyError) as e:
            return ToolResult(name, args, ok=False, error=str(e).strip("'\""))
        except Exception as e:  # noqa: BLE001 - never crash a chat on an analysis error
            return ToolResult(name, args, ok=False, error=f"That analysis could not be completed ({type(e).__name__}).")


def _obj(props: dict, required: list | None = None) -> dict:
    return {"type": "object", "properties": props, "required": required or []}


_P = {"type": "string", "description": PERIOD_HELP}
_METRIC = {"type": "string", "description": "revenue, orders, units, aov (average order value), customers, profit, margin_pct, discount_rate, returns, avg_price"}
_BY = {"type": "string", "description": "product, category, region, channel, customer_id, or a time grain: day, week, month, quarter, year"}
SPECS = [
    {"name": "kpi_summary", "description": "Headline KPIs for a period versus the previous period of equal length. Use for 'how is the business doing'.", "input_schema": _obj({"period": _P})},
    {"name": "metric_breakdown", "description": "A metric for a period, optionally broken down by a dimension or time grain, sorted. Use for totals, rankings (top/bottom N), best/worst month, trends.",
     "input_schema": _obj({"metric": _METRIC, "period": _P, "by": _BY, "order": {"type": "string", "enum": ["desc", "asc"]}, "top": {"type": "integer"},
                           "filters": {"type": "object", "description": "e.g. {\"region\": [\"East\"]}"}}, ["metric"])},
    {"name": "compare_periods", "description": "Compare a metric between two periods (default: previous period), optionally by a dimension.",
     "input_schema": _obj({"metric": _METRIC, "period_a": _P, "period_b": _P, "by": _BY}, ["metric"])},
    {"name": "explain_change", "description": "Why did a metric change? Contributions by product/region/category, price vs volume vs mix, orders vs order value, discounting and sales gaps. Always use this for 'why' questions.",
     "input_schema": _obj({"metric": {"type": "string", "description": "revenue, profit, units or orders"}, "period": _P, "baseline": _P})},
    {"name": "top_decliners", "description": "Products/categories/regions/channels/customers whose sales are falling (or growing): last N months vs the N before.",
     "input_schema": _obj({"dimension": _BY, "metric": _METRIC, "months": {"type": "integer"}, "top": {"type": "integer"}, "direction": {"type": "string", "enum": ["decline", "growth"]}})},
    {"name": "profit_quadrant", "description": "Which products (or other groups) have high sales but thin margins. Needs cost data.", "input_schema": _obj({"dimension": _BY, "period": _P})},
    {"name": "forecast", "description": "Backtested forecast with an uncertainty range for the next N days (7-90), for the whole business or one product.",
     "input_schema": _obj({"metric": _METRIC, "horizon_days": {"type": "integer"}, "product": {"type": "string"}})},
    {"name": "what_if", "description": "Arithmetic what-if on a period: change price, volume or cost by percentages; optional price elasticity.",
     "input_schema": _obj({"price_change_pct": {"type": "number"}, "volume_change_pct": {"type": "number"}, "cost_change_pct": {"type": "number"}, "elasticity": {"type": "number"}, "period": _P})},
    {"name": "find_anomalies", "description": "Unusual days and products that stopped selling for suspiciously long (possible stock-outs).", "input_schema": _obj({"period": _P})},
    {"name": "customer_insights", "description": "Customer segments (RFM), customers overdue to reorder, or top customers.",
     "input_schema": _obj({"kind": {"type": "string", "enum": ["segments", "winback", "top"]}})},
    {"name": "data_quality", "description": "Data health score, issues found in the uploaded file and what cleaning was applied.", "input_schema": _obj({})},
    {"name": "restock", "description": "Reorder suggestions from product demand forecasts and the stock sheet.", "input_schema": _obj({})},
    {"name": "run_sql", "description": "Last resort: a read-only DuckDB SELECT on table `orders` (columns: date, order_id, customer_id, product, category, region, channel, quantity, unit_price, revenue, cost, discount).",
     "input_schema": _obj({"query": {"type": "string"}}, ["query"])},
]
