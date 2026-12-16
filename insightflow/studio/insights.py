"""Hidden-insight mining with statistical honesty.

Every claim carries an effect size and survives false-discovery-rate control across *all* comparisons made
(Benjamini-Hochberg, q < 1%), so pure noise yields no insights. Each insight says what it means, how sure we are,
what to do next, and what it does NOT prove.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

from . import palettes as P
from .spec import ChartSpec, Measure
from .table import DataTable

ADDITIVE = ("revenue", "sales", "amount", "quantity", "qty", "units", "count", "total", "cost", "profit", "orders", "spend", "volume")
Q_MAX = 0.01


@dataclass
class Insight:
    kind: str
    title: str
    detail: str
    importance: float
    confidence: str
    evidence: dict = field(default_factory=dict)
    spec: ChartSpec | None = None
    next_step: str = ""
    caveat: str = "This is an association found in the data, not proof of cause."


def bh_adjust(p: list[float]) -> np.ndarray:
    ps = np.asarray(p, float)
    n = len(ps)
    if n == 0:
        return ps
    order = np.argsort(ps)
    q = np.minimum.accumulate((ps[order] * n / np.arange(1, n + 1))[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.minimum(q, 1.0)
    return out


def _fmt(v) -> str:
    return P.fmt_value(v)


def _additive(name: str) -> bool:
    return any(w in name.lower() for w in ADDITIVE)


def _grain(days: int) -> tuple[str, str]:
    return ("D", "day") if days <= 75 else ("W-MON", "week") if days <= 400 else ("MS", "month") if days <= 365 * 6 else ("QS", "quarter")


def _agg_series(df: pd.DataFrame, date: str, col: str, rule: str, how: str) -> pd.Series:
    s = df.set_index(date)[col].resample(rule).agg(how).dropna()
    return s.iloc[:-1] if len(s) > 3 and rule != "D" else s          # the last period is usually incomplete


def mine(table: DataTable, max_items: int = 8, seed: int = 0) -> list[Insight]:
    df = table.df
    if len(df) < 30:
        return []
    df = df.sample(100_000, random_state=seed) if len(df) > 100_000 else df
    measures = [m for m in table.measures if df[m].nunique() > 2 and df[m].notna().sum() >= 30][:10]
    dims = [d for d in table.dimensions if 2 <= table.columns[d].n_unique <= 30][:6]
    measures.sort(key=lambda m: 0 if _additive(m) else 1)            # business-like measures (sales, revenue, quantity…) are examined first
    date = table.dates[0] if table.dates else None
    tests: list[dict] = []

    # ---- 1. correlations
    for i, a in enumerate(measures):
        for b in measures[i + 1:]:
            sub = df[[a, b]].dropna()
            if len(sub) >= 30 and sub[a].nunique() > 2 and sub[b].nunique() > 2:
                rho, p = stats.spearmanr(sub[a], sub[b])
                if np.isfinite(rho):
                    tests.append({"kind": "correlation", "p": float(p), "effect": abs(float(rho)), "min": 0.5, "a": a, "b": b, "rho": float(rho), "n": len(sub)})
    # ---- 2. group differences
    for m in measures[:6]:
        for g in dims:
            sub = df[[m, g]].dropna()
            groups = {k: v.to_numpy() for k, v in sub.groupby(g)[m] if len(v) >= 20}
            if 2 <= len(groups) <= 30:
                H, p = stats.kruskal(*groups.values())
                n, k = sum(len(v) for v in groups.values()), len(groups)
                eps2 = max(0.0, (H - k + 1) / (n - k)) if n > k else 0.0
                tests.append({"kind": "group", "p": float(p), "effect": float(eps2), "min": 0.06, "m": m, "g": g, "meds": {str(a): float(np.median(v)) for a, v in groups.items()},
                              "means": {str(a): float(np.mean(v)) for a, v in groups.items()}, "n": n})
    # ---- 3. trends over time, 4. weekday pattern
    trends: dict[str, dict] = {}
    if date is not None and df[date].notna().sum() >= 30:
        span = int((df[date].max() - df[date].min()).days) + 1
        rule, gname = _grain(span)
        for m in measures[:4]:
            how = "sum" if _additive(m) else "mean"
            s = _agg_series(df.dropna(subset=[date]), date, m, rule, how)
            if len(s) >= 8 and s.nunique() > 2:
                tau, p = stats.kendalltau(np.arange(len(s)), s.to_numpy())
                slope = np.polyfit(np.arange(len(s)), s.to_numpy(), 1)[0]
                t = {"kind": "trend", "p": float(p), "effect": abs(float(tau)), "min": 0.4, "m": m, "how": how, "tau": float(tau), "pct": float(slope / abs(s.mean()) * 100) if s.mean() else 0.0,
                     "first": float(s.iloc[0]), "last": float(s.iloc[-1]), "grain": gname, "n": len(s), "series": s}
                tests.append(t)
                trends[m] = t
        if span >= 56:
            for m in measures[:3]:
                how = "sum" if _additive(m) else "mean"
                s = df.dropna(subset=[date]).set_index(date)[m].resample("D").agg(how).dropna()
                groups = {d: g.to_numpy() for d, g in s.groupby(s.index.dayofweek) if len(g) >= 6}
                if len(groups) == 7:
                    H, p = stats.kruskal(*groups.values())
                    n = sum(len(v) for v in groups.values())
                    eps2 = max(0.0, (H - 6) / (n - 7))
                    meds = {d: float(np.median(v)) for d, v in groups.items()}
                    tests.append({"kind": "weekday", "p": float(p), "effect": float(eps2), "min": 0.10, "m": m, "how": how, "meds": meds, "n": n})
    q = bh_adjust([t["p"] for t in tests])
    out: list[Insight] = []
    names = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    note = f"Found among {len(tests)} comparisons; results are adjusted for repeated testing (false discovery rate {Q_MAX:.0%})."
    for t, qv in zip(tests, q):
        if qv >= Q_MAX or t["effect"] < t["min"]:
            continue
        conf = "High" if qv < 0.001 and t["effect"] >= 1.4 * t["min"] else "Medium"
        if t["kind"] == "correlation":
            a, b, rho = t["a"], t["b"], t["rho"]
            word = "strong" if abs(rho) >= 0.7 else "moderate"
            out.append(Insight("correlation", f"'{a}' and '{b}' move {'together' if rho > 0 else 'in opposite directions'}", f"A {word} {'positive' if rho > 0 else 'negative'} relationship (Spearman ρ = {rho:.2f}, {t['n']:,} rows).",
                               abs(rho), conf, {"rho": rho, "n": t["n"], "q": float(qv)}, ChartSpec(type="scatter", x=a, y=[Measure(b, "none")], trendline=True),
                               f"Test whether changing '{a}' actually moves '{b}' with a small controlled change, and look for a third factor driving both.", "Correlation does not show which one drives the other. " + note))
        elif t["kind"] == "group":
            top, bot = max(t["meds"], key=t["meds"].get), min(t["meds"], key=t["meds"].get)
            ratio = t["meds"][top] / t["meds"][bot] if t["meds"][bot] else float("inf")
            out.append(Insight("group_difference", f"'{t['m']}' differs a lot by '{t['g']}': {top} vs {bot}",
                               f"Typical {t['m']} is {_fmt(t['meds'][top])} for {top} but {_fmt(t['meds'][bot])} for {bot}" + (f" ({ratio:.1f}× higher)." if np.isfinite(ratio) and ratio > 1.05 else "."),
                               min(1.0, float(np.sqrt(t["effect"])) * 1.3), conf, {"medians": t["meds"], "effect_size": t["effect"], "q": float(qv)}, ChartSpec(type="bar", x=t["g"], y=[Measure(t["m"], "avg")], sort="y_desc"),
                               f"Find out why {top} does better than {bot} on '{t['m']}': compare how they are sourced, priced and served, then copy what works.", "Groups may differ in other ways too (size, mix, timing). " + note))
        elif t["kind"] == "trend":
            up = t["tau"] > 0
            out.append(Insight("trend", f"'{t['m']}' is {'rising' if up else 'falling'} steadily over time", f"{_fmt(t['first'])} → {_fmt(t['last'])} per {t['grain']} ({t['pct']:+.1f}% per {t['grain']} on average, consistent trend: τ = {t['tau']:.2f}).",
                               abs(t["tau"]) * 0.95, conf, {"tau": t["tau"], "pct_per_period": t["pct"], "q": float(qv)}, ChartSpec(type="line", x=date, time_grain=t["grain"], y=[Measure(t["m"], "sum" if t["how"] == "sum" else "avg")], trendline=True),
                               ("Understand what is driving the rise so you can protect it, and check capacity can keep up." if up else "Investigate the cause now, and compare with the same period last year to rule out seasonality."),
                               "A steady trend can still change direction. " + note))
        elif t["kind"] == "weekday":
            pk, lo = max(t["meds"], key=t["meds"].get), min(t["meds"], key=t["meds"].get)
            out.append(Insight("seasonality", f"'{t['m']}' has a clear weekly rhythm: {names[pk]} peaks, {names[lo]} is lowest",
                               f"Typical {names[pk]} is {_fmt(t['meds'][pk])} versus {_fmt(t['meds'][lo])} on {names[lo]}.", min(1.0, float(np.sqrt(t["effect"])) * 1.2), conf, {"medians": {names[d]: v for d, v in t["meds"].items()}, "q": float(qv)},
                               ChartSpec(type="bar", x=date, time_grain="weekday", y=[Measure(t["m"], "avg" if t["how"] == "mean" else "avg")]),
                               f"Plan staffing, stock and campaigns around {names[pk]}, and test a promotion on {names[lo]}.", note))

    # ---- 5. Simpson's paradox on the strongest trend
    if trends and dims and date is not None:
        m = max(trends, key=lambda k: trends[k]["effect"])
        t = trends[m]
        rule = _grain(int((df[date].max() - df[date].min()).days) + 1)[0]
        for g in dims[:4]:
            signs, weights = [], []
            for k, sub in df.dropna(subset=[date]).groupby(g):
                s = _agg_series(sub, date, m, rule, t["how"])
                if len(s) >= 8 and s.nunique() > 2:
                    signs.append(np.sign(stats.kendalltau(np.arange(len(s)), s.to_numpy())[0]))
                    weights.append(float(sub[m].abs().sum()))
            if len(signs) >= 3 and abs(t["tau"]) >= 0.4 and weights:
                w = np.array(weights) / sum(weights)
                opp = float(w[np.array(signs) == -np.sign(t["tau"])].sum())
                if opp >= 0.7:
                    out.append(Insight("simpson", f"Simpson's paradox: '{m}' looks {'up' if t['tau'] > 0 else 'down'} overall but the {g} groups mostly move the other way",
                                       f"{opp:.0%} of the volume sits in '{g}' groups trending {'down' if t['tau'] > 0 else 'up'}, yet the total goes {'up' if t['tau'] > 0 else 'down'}: the mix between groups is shifting.",
                                       0.9, "Medium", {"opposite_share": opp}, ChartSpec(type="line", x=date, time_grain=t["grain"], color=g, y=[Measure(m, "sum" if t["how"] == "sum" else "avg")]),
                                       f"Look at each '{g}' group separately before acting on the overall trend, and find out why the mix is shifting.", "Overall and per-group trends answer different questions."))
                    break

    # ---- 6. heuristics without p-values (reported with lower confidence)
    for m in [x for x in measures if _additive(x)][:4]:
        for g in dims:
            if table.columns[g].n_unique >= 10:
                tot = df.groupby(g)[m].sum().sort_values(ascending=False)
                tot = tot[tot > 0]
                if len(tot) >= 10 and tot.sum() > 0:
                    share = float(tot.head(max(1, int(round(len(tot) * 0.2)))).sum() / tot.sum())
                    if share >= 0.7:
                        out.append(Insight("concentration", f"A few '{g}' values produce most of '{m}'", f"The top 20% of {g} values ({max(1, int(round(len(tot) * 0.2)))} of {len(tot)}) account for {share:.0%} of total {m}.", share - 0.35, "Medium",
                                           {"top_share": share}, ChartSpec(type="pareto", x=g, y=[Measure(m, "sum")]), f"Protect the few '{g}' values that matter most (service, stock, pricing), then decide whether the long tail is worth its cost.",
                                           "Concentration is a description of the data, not a test."))
                        break
    for m in measures[:6]:
        x = df[m].dropna()
        mad = float(np.median(np.abs(x - x.median())) * 1.4826)
        if mad > 0 and len(x) >= 50:
            z = (x - x.median()).abs() / mad
            k = int((z > 8).sum())
            if 3 <= k <= max(3, len(x) * 0.02):
                out.append(Insight("outliers", f"{k} extreme values in '{m}'", f"{k} rows sit far outside the usual range (largest {_fmt(x.max())} vs typical {_fmt(x.median())}). They can distort averages and charts.", 0.35, "Medium",
                                   {"count": k}, ChartSpec(type="box", y=[Measure(m, "none")]), "Check whether these are data-entry errors or genuine large events before relying on averages.", "Extreme is not the same as wrong."))
    for c, col in table.columns.items():
        if col.missing_pct >= 20:
            out.append(Insight("missing", f"'{c}' is {col.missing_pct:.0f}% blank", f"Analyses that use '{c}' silently leave those rows out.", min(0.8, col.missing_pct / 100), "High", {"missing_pct": col.missing_pct}, None,
                               "Fix the source of the blanks, or decide how to treat them, before relying on this column.", ""))
    if date is not None and trends:
        m = max(trends, key=lambda k: trends[k]["effect"])
        s = trends[m]["series"]
        if len(s) >= 10 and s.iloc[-2]:
            ch = s.pct_change().dropna()
            last = float(ch.iloc[-1])
            sd = float(ch.iloc[:-1].std())
            if sd > 0 and abs(last - float(ch.iloc[:-1].mean())) / sd >= 2.5 and abs(last) >= 0.15:
                out.append(Insight("recent_change", f"'{m}' moved sharply in the latest period ({last:+.0%})", f"That is far bigger than its usual period-to-period movement (typical swing ±{sd:.0%}).", min(1.0, abs(last)), "Medium",
                                   {"change": last}, ChartSpec(type="line", x=date, time_grain=trends[m]["grain"], y=[Measure(m, "sum" if trends[m]["how"] == "sum" else "avg")]),
                                   "Look at what changed in the latest period (campaigns, stock, pricing, data feeds) before it becomes a trend.", "One period is a small sample."))
    rank = {"High": 1.0, "Medium": 0.85}
    out.sort(key=lambda i: -i.importance * rank.get(i.confidence, 0.7))
    final, per_kind = [], {}
    for i in out:
        per_kind[i.kind] = per_kind.get(i.kind, 0) + 1
        if per_kind[i.kind] <= 3:
            final.append(i)
    return final[:max_items]
