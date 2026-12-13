"""Deterministic question router: maps plain-English questions to vetted tools. Works fully offline.

It is deliberately simple and inspectable. An LLM (optional) handles phrasing the router does not understand,
but it can only call the same tools.
"""
from __future__ import annotations

import re

from ..metrics import DIM_WORDS, METRICS
from ..periods import parse_periods
from .tools import pstr

_NUMW = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}
_NUMRX = r"\d+|" + "|".join(_NUMW)
_ASC = re.compile(r"\b(lowest|worst|least|bottom|fewest|smallest|weakest|minimum|slowest)\b")
_GRAINS = [("day", r"\b(day|days|daily)\b"), ("week", r"\b(week|weeks|weekly)\b"), ("month", r"\b(month|months|monthly)\b"),
           ("quarter", r"\b(quarter|quarters|quarterly)\b"), ("year", r"\b(year|years|yearly|annual|annually)\b")]
_PHRASES = sorted([(w, k) for k, m in METRICS.items() if k != "customers" for w in m.words], key=lambda x: -len(x[0]))


def detect_metric(ql: str) -> str | None:
    for w, k in _PHRASES:
        if re.search(rf"\b{re.escape(w)}\b", ql):
            return k
    if re.search(r"\b(how many|number of|count of)\s+(active\s+)?customers\b", ql):
        return "customers"
    return None


def detect_dim(ql: str) -> str | None:
    best, pos = None, 10 ** 9
    for d, words in DIM_WORDS.items():
        for w in words:
            m = re.search(rf"\b{w}\b", ql)
            if m and m.start() < pos:
                best, pos = d, m.start()
    return best


def detect_grain(ql: str) -> str | None:
    for g, rx in _GRAINS:
        if re.search(rx, ql):
            return g
    return None


def detect_n(ql: str, default=None):
    m = (re.search(rf"\b(?:top|best|bottom|worst|first|biggest|largest|highest|lowest)\s+({_NUMRX})\b", ql)
         or re.search(rf"\b({_NUMRX})\s+(?:best|top|worst|biggest|largest|highest|lowest|products|customers|regions|categories|channels|items|cities|states)\b", ql))
    if m:
        g = m.group(1)
        return int(g) if g.isdigit() else _NUMW[g]
    return default


_UP = re.compile(r"\b(increas|rais|rise|rose|grow|boost|hike|jump|improv|gain|higher|up|more|add)\w*")
_DOWN = re.compile(r"\b(decreas|reduc|cut|lower|drop|fall|fell|down|declin|shrink|slash|less|fewer|discount|lose|lost)\w*")


def parse_what_if(q: str) -> dict:
    """Read 'cut prices 10% and sales rise 15%' as price -10, volume +15.

    Each percentage is interpreted inside its own clause: the target is the nearest keyword *before* the number
    (falling back to the words right after it), and the direction is the nearest up/down cue before it.
    """
    ql, out = q.lower(), {}
    targets = {"price_change_pct": r"\bprices?\b|\bpricing\b", "cost_change_pct": r"\bcosts?\b|\bexpenses?\b|\bcogs\b",
               "volume_change_pct": r"\b(sales|volume|demand|orders|units|customers|traffic|sell\w*|sold)\b|\brevenue\b"}
    ms = list(re.finditer(r"(\d+(?:\.\d+)?)\s*(?:%|percent|per cent)", ql))
    prev_end = 0
    for i, m in enumerate(ms):
        val, pos = float(m.group(1)), m.start()
        before = ql[max(prev_end, pos - 70):pos]
        nxt = ms[i + 1].start() if i + 1 < len(ms) else len(ql)
        after = ql[m.end():min(nxt, m.end() + 30)]
        prev_end = m.end()
        ups = [x.end() for x in _UP.finditer(before)]
        downs = [x.end() for x in _DOWN.finditer(before)]
        neg = (max(downs) > max(ups, default=-1)) if downs else False
        if re.match(r"\s*(less|fewer|lower)\b", after):
            neg = True
        elif re.match(r"\s*(more|higher)\b", after):
            neg = False
        best, bpos = None, -1
        for key, rx in targets.items():
            for t in re.finditer(rx, before):
                if t.end() > bpos:
                    best, bpos = key, t.end()
        if best is None:
            for key, rx in targets.items():
                t = re.search(rx, after)
                if t and (best is None or t.start() < bpos):
                    best, bpos = key, t.start()
        if best and best not in out:
            out[best] = -val if neg else val
    m = re.search(r"elasticity\s*(?:of|=|is)?\s*(-?\d+(?:\.\d+)?)", ql)
    if m:
        out["elasticity"] = float(m.group(1))
    return out


def _filters(ql: str, ctx, exclude: str | None) -> dict:
    out = {}
    for dim in ("product", "category", "region", "channel"):
        if dim == exclude or not ctx.engine.has(dim):
            continue
        hits = [v for v in ctx.known_values(dim) if isinstance(v, str) and len(v) >= 3 and v.lower() != "unknown"
                and re.search(rf"\b{re.escape(v.lower())}\b", ql)]
        if hits:
            out[dim] = hits
    return out


def examples(ctx) -> list[str]:
    eng, lm = ctx.engine, ctx.last_month()
    ex = ["How is the business doing?", f"Why did revenue change in {lm.label}?", "What was my highest revenue month?",
          "Show the top 5 customers by revenue.", "Which products have high sales but low profit?",
          "What will revenue be over the next 30 days?", "What if I increase prices by 5%?", "Which products have declining sales?"]
    if eng.has("region"):
        ex.insert(4, "Which region generates the most revenue?")
    return ex


def route(question: str, ctx) -> list[tuple[str, dict]]:
    q = question.strip()
    ql = q.lower().rstrip("?.! ")
    as_of = ctx.engine.as_of
    m = re.match(r"^\s*sql\s*:\s*(.+)$", q, re.I | re.S)
    if m:
        return [("run_sql", {"query": m.group(1).strip()})]
    if re.match(r"^\s*(select|with)\s", q, re.I):
        return [("run_sql", {"query": q})]
    periods = parse_periods(q, as_of)
    notes = [p.note for p in periods if p.note]
    metric, dim, n, grain = detect_metric(ql), detect_dim(ql), detect_n(ql), detect_grain(ql)
    asc = bool(_ASC.search(ql))
    pa = pstr(periods[0]) if periods else None
    pb = pstr(periods[1]) if len(periods) > 1 else None

    def A(**kw):
        return {**{k: v for k, v in kw.items() if v is not None}, "_notes": notes}

    if re.search(r"\bwhat if\b|\bwhat happens if\b|\bsuppose\b|\bscenario\b|\bsimulate\b|\bif (i|we) (increase|raise|cut|reduce|decrease|lower|drop|hike)\b", ql):
        w = parse_what_if(q)
        if w:
            return [("what_if", A(**w, period=pa))]
    if re.search(r"\b(forecast|predict\w*|projection|projected|outlook|expect\w*)\b|\bwill (be|we|sales|revenue|my|the)\b|\bnext (week|month|quarter|\d+\s*(day|week|month))", ql):
        h = 30
        mm = re.search(r"next\s+(\d+)\s*(day|week|month)", ql)
        if mm:
            h = int(mm.group(1)) * {"day": 1, "week": 7, "month": 30}[mm.group(2)]
        elif re.search(r"next week", ql):
            h = 7
        elif re.search(r"next quarter", ql):
            h = 90
        fl = _filters(ql, ctx, None)
        return [("forecast", A(metric=metric if metric in ("revenue", "orders", "units", "profit") else "revenue", horizon_days=h,
                               product=(fl.get("product") or [None])[0]))]
    if re.search(r"\bwhy\b|what (caused|happened|drove|is driving|explains|is behind)|reason (for|behind)|root cause|\bexplain\b|\bdrivers?\b", ql):
        return [("explain_change", A(metric=metric if metric in ("revenue", "profit", "units", "orders") else "revenue", period=pa, baseline=pb))]
    if dim and re.search(r"\b(declin\w*|dropp?ing|falling|shrink\w*|going down|losing|worsening|slump\w*)\b", ql):
        return [("top_decliners", A(dimension=dim, direction="decline", top=n or 5))]
    if dim and re.search(r"\b(growing|rising|improving|gaining|fastest growing|trending up|on the rise)\b", ql):
        return [("top_decliners", A(dimension=dim, direction="growth", top=n or 5))]
    if re.search(r"(high|top|best|big)\w*\s+(sales|revenue|selling).*(low|thin|poor|bad|little|small)\w*\s+(profit|margin)|\b(low|thin|poor|worst)\s+margins?\b|least profitable|barely profitable|unprofitable|loss.making|not profitable|profitable but", ql):
        return [("profit_quadrant", A(dimension=dim if dim not in (None, "customer_id") else "product", period=pa))]
    if re.search(r"anomal|unusual|outlier|\bspikes?\b|suspicious|\bweird\b|stock.?out|out of stock|stopped selling|no sales|went quiet|sales gaps?", ql):
        return [("find_anomalies", A(period=pa))]
    if "customer" in ql and re.search(r"at risk|lapsed|win.?back|churn|overdue|stopped buying|inactive|lost customers|not (bought|ordered)|reorder", ql):
        return [("customer_insights", A(kind="winback"))]
    if re.search(r"\b(segments?|rfm|loyal|champions?|vip|cohorts?)\b", ql) and "customer" in ql:
        return [("customer_insights", A(kind="segments"))]
    if re.search(r"data quality|data health|health score|\bhealthy\b|missing (values|data)|duplicates?|\bdirty\b|cleaning|errors in (my )?data|data (issues|problems)|problems with (my )?data|is my data (ok|good|clean)", ql):
        return [("data_quality", A())]
    if re.search(r"\brestock|re-?order|stock levels?|inventory|running out|run out|days of cover|safety stock|how much (stock|to order)", ql):
        return [("restock", A())]
    if re.search(r"\b(compare|comparison|versus|vs\.?|difference between|against)\b|than (last|the previous|previous)|how did .+ change|\bchange in\b|\bgrowth\b|\bgrew\b", ql) and periods:
        by = dim if re.search(rf"\bby\s+({'|'.join(sum((list(v) for v in DIM_WORDS.values()), []))})\b", ql) else None
        return [("compare_periods", A(metric=metric or "revenue", period_a=pa, period_b=pb, by=by))]
    if not metric and not dim and re.search(r"\b(summary|overview|snapshot|kpis?|performance|dashboard|status)\b|how (is|are|am|did|was|were)\b|how'?s", ql):
        return [("kpi_summary", A(period=pa))]
    if grain and re.search(r"\b(highest|best|peak|lowest|worst|most|least|top|biggest|busiest|slowest|strongest|weakest)\b", ql) and not dim:
        return [("metric_breakdown", A(metric=metric or "revenue", by=grain, order="asc" if asc else "desc", top=n or 1, period=pa))]
    rank_words = r"\b(top|best|most|highest|lowest|worst|least|which|rank\w*|biggest|generat\w*|leading|bottom|largest|smallest|valuable|important)\b"
    by_dim = re.search(rf"\bby\s+({'|'.join(sum((list(v) for v in DIM_WORDS.values()), []))})\b", ql)
    if dim and (re.search(rank_words, ql) or by_dim):
        fl = _filters(ql, ctx, dim)
        return [("metric_breakdown", A(metric=metric or "revenue", by=dim, order="asc" if asc else "desc", top=n or (5 if dim == "customer_id" else 10),
                                       period=pa, filters=fl or None))]
    if re.search(r"\b(by|per|each)\s+(day|week|month|quarter|year)\b|\b(monthly|weekly|daily|quarterly|yearly)\b|\btrend\b|over time", ql):
        return [("metric_breakdown", A(metric=metric or "revenue", by=grain or "month", period=pa, filters=_filters(ql, ctx, None) or None))]
    if metric:
        return [("metric_breakdown", A(metric=metric, period=pa, filters=_filters(ql, ctx, None) or None))]
    if dim:
        return [("metric_breakdown", A(metric="revenue", by=dim, period=pa, top=10))]
    return []
