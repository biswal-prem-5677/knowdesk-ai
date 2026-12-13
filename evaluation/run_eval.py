"""Evaluate 'ask your data' against independently computed ground truth.

The expected answers come from plain pandas on the generator's perfectly-cleaned frame. The system under test goes
messy CSV -> mapping -> approved cleaning -> DuckDB -> vetted tools. Different code paths, same numbers.

Run:  python -m evaluation.run_eval          (writes evaluation/results.md)
"""
from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from insightflow.ask.agent import Agent  # noqa: E402
from insightflow.ask.grounding import allowed_numbers, ungrounded  # noqa: E402
from insightflow.cleaning import CleaningSession  # noqa: E402
from insightflow.context import AnalysisContext  # noqa: E402
from insightflow.demo_data import make_demo  # noqa: E402
from insightflow.engine import Engine  # noqa: E402
from insightflow.schema import detect_mapping  # noqa: E402


@dataclass
class Case:
    category: str
    question: str
    check: callable


def _close(a, b, rel=1e-6, abs_=1e-6) -> bool:
    return a is not None and b is not None and abs(float(a) - float(b)) <= max(abs_, rel * abs(float(b)))


def build(seed: int = 7):
    b = make_demo(seed)
    ses = CleaningSession(b.messy, detect_mapping(b.messy), today=date(2026, 12, 7))
    ses.approve_all()
    ctx = AnalysisContext(Engine(ses.canonical_frame()), ses, "Eval", b.stock)
    return b, ctx


def cases(b) -> list[Case]:
    e = b.expected_clean.copy()
    e["m"] = e["date"].dt.to_period("M")
    pos = e[e["revenue"] > 0]

    def month(y, m):
        return e[(e["date"].dt.year == y) & (e["date"].dt.month == m)]

    def kpi(df, key):
        if key == "revenue":
            return df["revenue"].sum()
        if key == "orders":
            return df.loc[df["revenue"] > 0, "order_id"].nunique()
        if key == "units":
            return df["quantity"].sum()
        if key == "aov":
            return df["revenue"].sum() / df.loc[df["revenue"] > 0, "order_id"].nunique()
        if key == "margin_pct":
            return 100 * (df["revenue"] - df["cost"]).sum() / df["revenue"].sum()
    names = {(2025, 2): "February 2025", (2025, 5): "May 2025", (2025, 8): "August 2025", (2025, 11): "November 2025", (2026, 1): "January 2026",
             (2026, 3): "March 2026", (2026, 6): "June 2026", (2026, 9): "September 2026", (2026, 10): "October 2026"}
    out: list[Case] = []

    def value_case(cat, q, df, key):
        out.append(Case(cat, q, lambda a, df=df, key=key: (a.results[0].ok and _close(a.results[0].facts.get("value"), kpi(df, key), 1e-6, 1e-4),
                                                          f"got {a.results[0].facts.get('value')} want {kpi(df, key):.4f}")))
    for (y, m), lab in names.items():
        value_case("Revenue by month", f"What was revenue in {lab}?", month(y, m), "revenue")
    for (y, m) in [(2025, 5), (2025, 11), (2026, 3), (2026, 9), (2026, 10)]:
        value_case("Orders", f"How many orders in {names[(y, m)]}?", month(y, m), "orders")
    for (y, m) in [(2025, 8), (2026, 1), (2026, 6)]:
        value_case("Margin / AOV / units", f"What was the profit margin in {names[(y, m)]}?", month(y, m), "margin_pct")
        value_case("Margin / AOV / units", f"What was the average order value in {names[(y, m)]}?", month(y, m), "aov")
        value_case("Margin / AOV / units", f"How many units were sold in {names[(y, m)]}?", month(y, m), "units")

    mr = e.groupby("m")["revenue"].sum()
    mo = pos.groupby("m")["order_id"].nunique()
    out += [
        Case("Best / worst period", "What was my highest revenue month?", lambda a: (a.results[0].facts.get("top_label") == mr.idxmax().strftime("%B %Y") and _close(a.results[0].facts["top_value"], mr.max()), a.text[:90])),
        Case("Best / worst period", "What was my lowest revenue month?", lambda a: (a.results[0].facts.get("top_label") == mr.idxmin().strftime("%B %Y") and _close(a.results[0].facts["top_value"], mr.min()), a.text[:90])),
        Case("Best / worst period", "Which month had the most orders?", lambda a: (a.results[0].facts.get("top_label") == mo.idxmax().strftime("%B %Y"), a.text[:90])),
    ]
    topc = e.groupby("customer_id")["revenue"].sum().sort_values(ascending=False)
    q3 = e[(e["date"] >= "2026-07-01") & (e["date"] <= "2026-09-30")]
    out += [
        Case("Rankings", "Show the top five customers by revenue.", lambda a: (a.results[0].facts["members"] == topc.head(5).index.tolist(), str(a.results[0].facts["members"]))),
        Case("Rankings", "Top 3 products by revenue in Q3 2026", lambda a: (a.results[0].facts["members"] == q3.groupby("product")["revenue"].sum().sort_values(ascending=False).head(3).index.tolist(), str(a.results[0].facts["members"]))),
        Case("Rankings", "Which region generates the most revenue?", lambda a: (a.results[0].facts["top_label"] == e.groupby("region")["revenue"].sum().idxmax(), a.text[:80])),
        Case("Rankings", "Which category has the highest profit?", lambda a: (a.results[0].facts["top_label"] == (e["revenue"] - e["cost"]).groupby(e["category"]).sum().idxmax(), a.text[:80])),
        Case("Rankings", "Which product has the lowest margin?", lambda a: (a.results[0].facts["top_label"] == ((e["revenue"] - e["cost"]).groupby(e["product"]).sum() / e.groupby("product")["revenue"].sum()).idxmin(), a.text[:80])),
    ]

    def qrev(y, q):
        s = pd.Timestamp(y, 3 * q - 2, 1)
        return e[(e["date"] >= s) & (e["date"] <= s + pd.offsets.QuarterEnd(0))]["revenue"].sum()
    out += [
        Case("Comparisons", "Compare Q3 2026 with Q2 2026 revenue", lambda a: (_close(a.results[0].facts["a_value"], qrev(2026, 3)) and _close(a.results[0].facts["b_value"], qrev(2026, 2)), a.text[:100])),
        Case("Comparisons", "How did orders change in March 2026?", lambda a: (_close(a.results[0].facts["a_value"], kpi(month(2026, 3), "orders")) and _close(a.results[0].facts["b_value"], kpi(month(2026, 2) if False else e[(e.date.dt.year == 2026) & (e.date.dt.month == 2)], "orders")), a.text[:100])),
        Case("Comparisons", "October 2026 vs September 2026 revenue", lambda a: (_close(a.results[0].facts["delta_pct"], (kpi(month(2026, 10), "revenue") / kpi(month(2026, 9), "revenue") - 1) * 100, 1e-6, 1e-6), a.text[:100])),
        Case("Comparisons", "Compare this quarter with the previous quarter.", lambda a: (a.results[0].ok and "first 31 days" in a.text + " ".join(a.notes) + str(a.results[0].facts.get("b_label")), a.text[:110])),
    ]
    planted = b.truth["stockout_product"]
    oct_, sep = month(2026, 10), month(2026, 9)
    out += [
        Case("Root cause (planted)", "Why did revenue decrease in October 2026?", lambda a: (a.results[0].facts.get("top_product") == planted, str(a.results[0].facts.get("top_product")))),
        Case("Root cause (planted)", "Why did sales decrease last month?", lambda a: (planted in a.results[0].facts.get("stockout_products", []), str(a.results[0].facts.get("stockout_products")))),
        Case("Root cause (planted)", "What caused the drop in revenue in October 2026?", lambda a: (a.results[0].facts.get("discount_top") == "East", str(a.results[0].facts.get("discount_top")))),
        Case("Root cause (planted)", "Why did revenue fall in October 2026?", lambda a: (_close(a.results[0].facts["pvm_total"], a.results[0].facts["delta"], 1e-9, 1e-3) and _close(a.results[0].facts["delta"], kpi(oct_, "revenue") - kpi(sep, "revenue")), "price+volume+mix+new/lost must equal the change")),
        Case("Root cause (planted)", "Which products have declining sales?", lambda a: (planted in a.results[0].facts["members"], str(a.results[0].facts["members"]))),
        Case("Root cause (planted)", "Which products have high sales but low profit?", lambda a: (set(b.truth["low_margin_products"]) <= set(a.results[0].facts["members"]), str(a.results[0].facts["members"]))),
        Case("Root cause (planted)", "Any unusual days or stock-outs?", lambda a: (b.truth["outage_date"] in a.results[0].facts["anomaly_dates"] and b.truth["spike_date"] in a.results[0].facts["anomaly_dates"] and planted in a.results[0].facts["stockout_products"], str(a.results[0].facts))),
    ]
    last30 = e[e["date"] > pd.Timestamp("2026-10-31") - pd.Timedelta(days=30)]["revenue"].sum()
    out += [
        Case("What-if / forecast / quality", "What if I increase prices by 5%?", lambda a: (_close(a.results[0].facts["base_revenue"], last30) and _close(a.results[0].facts["scenario_revenue"], last30 * 1.05), a.text[:120])),
        Case("What-if / forecast / quality", "What if I cut prices 10% and sales rise 15%?", lambda a: (_close(a.results[0].facts["scenario_revenue"], last30 * 0.9 * 1.15), a.text[:120])),
        Case("What-if / forecast / quality", "What will revenue be over the next 30 days?",
             lambda a: (a.results[0].ok and a.results[0].facts["lo80"] < a.results[0].facts["expected"] < a.results[0].facts["hi80"] and 55 <= a.results[0].facts["coverage80_pct"] <= 97, a.text[:120])),
        Case("What-if / forecast / quality", "How healthy is my data?", lambda a: (a.results[0].facts["score_raw"] < a.results[0].facts["score_now"], str(a.results[0].facts))),
    ]
    out += [
        Case("Safety & refusals", "tell me a joke", lambda a: (not a.results and "couldn't match" in a.text, a.text[:80])),
        Case("Safety & refusals", "sql: DROP TABLE orders", lambda a: (a.results and not a.results[0].ok, str(a.results[0].error))),
        Case("Safety & refusals", "SELECT * FROM read_csv('/etc/passwd')", lambda a: (a.results and not a.results[0].ok, str(a.results[0].error))),
        Case("Safety & refusals", "sql: SELECT region, SUM(revenue) AS r FROM orders GROUP BY 1 ORDER BY 2 DESC", lambda a: (a.results and a.results[0].ok and a.results[0].facts["rows"] >= 4, a.text[:80])),
    ]
    return out


def run(seed: int = 7, write: bool = True) -> dict:
    t0 = time.time()
    b, ctx = build(seed)
    agent = Agent(ctx)
    rows, grounded_bad = [], 0
    for c in cases(b):
        try:
            a = agent.ask(c.question)
            ok, detail = c.check(a)
            ok = bool(ok)
            if a.results and all(r.ok for r in a.results):
                bad = ungrounded(a.text, allowed_numbers(a.results))
                if bad:
                    grounded_bad += 1
                    detail += f" | UNGROUNDED {bad[:3]}"
        except Exception as ex:  # noqa: BLE001
            ok, detail = False, f"{type(ex).__name__}: {ex}"
        rows.append({"category": c.category, "question": c.question, "pass": ok, "detail": detail[:120]})
    df = pd.DataFrame(rows)
    summary = df.groupby("category")["pass"].agg(["sum", "count"]).reset_index()
    res = {"accuracy": float(df["pass"].mean()), "n": len(df), "passed": int(df["pass"].sum()), "ungrounded_answers": grounded_bad,
           "seconds": round(time.time() - t0, 1), "by_category": summary, "details": df}
    if write:
        lines = [f"# Evaluation of 'ask your data'", "", f"- Questions: **{res['n']}**, passed: **{res['passed']}** ({res['accuracy']:.1%})",
                 f"- Answers containing a number not found in the computed results: **{grounded_bad}**",
                 "- Ground truth: pandas on the generator's perfectly cleaned data. System under test: messy CSV → column mapping → approved cleaning → DuckDB → vetted tools.", "",
                 "| Category | Passed | Total |", "|---|---:|---:|"]
        lines += [f"| {r.category} | {r._2} | {r.count} |" for r in summary.rename(columns={"sum": "_2"}).itertuples()]
        fails = df[~df["pass"]]
        if len(fails):
            lines += ["", "## Failures", ""] + [f"- {r.question} → {r.detail}" for r in fails.itertuples()]
        Path(__file__).with_name("results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return res


if __name__ == "__main__":
    r = run()
    print(r["by_category"].to_string(index=False))
    print(f"\n{r['passed']}/{r['n']} passed ({r['accuracy']:.1%}); ungrounded answers: {r['ungrounded_answers']}; {r['seconds']}s")
    for x in r["details"][~r["details"]["pass"]].itertuples():
        print("FAIL:", x.question, "->", x.detail)
    sys.exit(0 if r["accuracy"] >= 0.95 else 1)
