"""Studio chat brain: plain English in, chart edits / data-fix proposals / insights / actions out. Offline and deterministic.

Anything that CHANGES DATA is only ever proposed (`pending_step`): the user confirms, and it is saved as a new version.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import pandas as pd

from . import compile as cp
from .advisor import Advice, advise
from .insights import Insight, mine
from .nlchart import ChartParser
from .prep import PrepError, _check_expr, describe as describe_step
from .spec import ChartSpec, validate
from .table import DataTable

HELP = ("I can: **chart** things ('revenue by region', 'monthly profit by category as a donut', 'revenue vs profit by product'), **edit the chart** ('top 5', 'only East', "
        "'by month', 'add a trend line', 'use colour-blind safe colours', 'title it …'), **suggest better charts** ('is there a better way?'), **find hidden insights** "
        "('what stands out?'), **fix data** ('remove duplicates', 'rename region to area', 'create column margin = revenue - cost', 'fill missing revenue with median'), "
        "**save to a dashboard** or **make a presentation**. Data fixes are always proposed first and saved as a new version you can undo.")
OPP = {"eq": "ne", "ne": "eq", "gt": "lte", "gte": "lt", "lt": "gte", "lte": "gt", "contains": "not_contains", "not_contains": "contains", "is_null": "not_null", "not_null": "is_null", "in": "not_in", "not_in": "in"}


@dataclass
class Reply:
    text: str
    spec: ChartSpec | None = None
    advice: list[Advice] = field(default_factory=list)
    pending_step: dict | None = None
    insights: list[Insight] = field(default_factory=list)
    actions: list[dict] = field(default_factory=list)
    table: pd.DataFrame | None = None


def describe_spec(spec: ChartSpec, res) -> str:
    y = ", ".join(res.y_labels).lower() or "rows"
    by = f" by {res.x_label}" if res.x_label else ""
    if res.grain:
        by += f" ({res.grain.replace('_', ' ')})"
    if spec.color:
        by += f", split by {spec.color}"
    extra = ([f"top {spec.top_n}"] if spec.top_n else []) + [f"{f.field} {f.op.replace('_', ' ')} {f.value}" for f in spec.filters]
    return f"{spec.type.replace('_', ' ').capitalize()} of {y}{by}" + (f" [{'; '.join(extra)}]" if extra else "") + "."


class Brain:
    def __init__(self, table: DataTable, sales_answer=None):
        self.t, self.parser, self.sales_answer = table, ChartParser(table), sales_answer
        self.last_advice: list[Advice] = []
        self._ins: list[Insight] | None = None

    # ------------------------------------------------------------------ data-fix proposals
    def _col(self, text: str):
        c = self.parser.find_cols(text.lower())
        return c[0][0] if c else None

    def _propose(self, step: dict, note: str = "") -> Reply:
        return Reply(f"I can do this: **{describe_step(step)}**.{note} It changes the data, so it is saved as a new version you can undo. Apply it?", pending_step=step)

    def parse_prep(self, text: str) -> Reply | None:
        t = text.strip().rstrip("?.!")
        low = t.lower()
        if re.search(r"\b(remove|drop|delete)\s+(all\s+|the\s+)?duplicate(s)?(\s+rows)?\b|\bdedup(e|licate)\b", low):
            return self._propose({"op": "dedupe"}, " Rows identical in every column are removed (the first copy is kept).")
        if re.search(r"\b(trim|strip|clean)\b.*\b(spaces|whitespace)\b", low):
            return self._propose({"op": "trim_text"})
        m = re.search(r"\brename\s+(?:the\s+)?(?:column\s+)?(.+?)\s+(?:to|as|into)\s+(.+)$", t, re.I)
        if m:
            old, new = self._col(m.group(1)), m.group(2).strip(" '\"")[:60]
            return self._propose({"op": "rename", "mapping": {old: new}}) if old and new else Reply("Which column should I rename? Your columns: " + ", ".join(self.t.names[:12]) + ".")
        m = re.search(r"\b(?:create|add|make|new|calculate)\s+(?:a\s+)?(?:new\s+)?column\s+(?:called\s+|named\s+)?([A-Za-z0-9_ ]+?)\s*(?:=|as|equals?|from)\s+(.+)$", t, re.I)
        if m:
            name, body = m.group(1).strip(), m.group(2).strip()
            blow = body.lower()
            for c, a, b in sorted(self.parser.find_cols(blow), key=lambda h: -h[1]):
                body = body[:a] + '"' + c.replace('"', '""') + '"' + body[b:]
            parts = re.split(r'("[^"]*")', body)
            ops = [(r"\bmultiplied by\b|\btimes\b|\bx\b", "*"), (r"\bdivided by\b|\bover\b", "/"), (r"\bplus\b", "+"), (r"\bminus\b", "-")]
            for i, seg in enumerate(parts):
                if not seg.startswith('"'):
                    for pat, rep in ops:
                        seg = re.sub(pat, rep, seg, flags=re.I)
                    parts[i] = seg
            expr = "".join(parts).strip()
            try:
                _check_expr(expr, self.t.names)
            except PrepError as e:
                return Reply(f"I could not build that formula: {e} Try for example: create column margin = revenue - cost")
            return self._propose({"op": "derive", "name": name, "expr": expr})
        m = re.search(r"\b(convert|change|cast|make|treat)\s+(.+?)\s+(?:to|as|into)\s+(?:a\s+|an\s+)?(number|numeric|numbers|date|dates|text|string|boolean)\b", low)
        if m and self._col(m.group(2)):
            return self._propose({"op": "cast", "column": self._col(m.group(2)), "to": {"numeric": "number", "numbers": "number", "dates": "date", "string": "text"}.get(m.group(3), m.group(3))})
        m = re.search(r"\bfill\b.*\b(missing|blank|empty|null|nan)\b", low)
        if m:
            c = self._col(low)
            if not c:
                return Reply("Which column should I fill? For example: 'fill missing revenue with the median'.")
            mm = re.search(r"\b(?:with|using|by)\s+(?:the\s+)?(mean|average|median|mode|most common|zero|0|unknown|.+)$", low)
            how = (mm.group(1) if mm else "").strip()
            method = {"average": "mean", "most common": "mode", "0": "zero"}.get(how, how)
            if method in ("mean", "median", "mode", "zero", "unknown"):
                return self._propose({"op": "fill_missing", "column": c, "method": method}, " Filling changes your data, so check it suits this column.")
            return self._propose({"op": "fill_missing", "column": c, "method": "value", "value": how}, " Filling changes your data.") if how else Reply("Fill with what? (mean, median, mode, zero, unknown or a value)")
        if re.search(r"\b(keep|only keep|filter|remove|drop|delete|exclude)\b.*\brows?\b", low):
            cols = self.parser.find_cols(low)
            inv = bool(re.search(r"\b(remove|drop|delete|exclude)\b", low))
            if cols:
                c = cols[0][0]
                tail = low[cols[0][2]:]
                f = None
                if re.match(r"\s*(?:is\s+)?(?:empty|blank|missing|null)", tail):
                    f = ("is_null", None)
                elif re.match(r"\s*is not (?:empty|blank|missing|null)", tail):
                    f = ("not_null", None)
                else:
                    nf = self.parser._numeric_filters(low, cols)
                    if nf:
                        f = (nf[0].op, nf[0].value)
                    else:
                        mc = re.match(r"\s*contains\s+(.+)$", tail)
                        me = re.match(r"\s*(?:is|=|equals?|==)\s+(.+)$", tail)
                        if mc:
                            f = ("contains", mc.group(1).strip(" '\""))
                        elif me:
                            f = ("eq", me.group(1).strip(" '\""))
                if f:
                    op = OPP[f[0]] if inv else f[0]
                    step = {"op": "filter", "column": c, "cmp": op}
                    if f[1] is not None:
                        step["value"] = f[1]
                    return self._propose(step)
            return Reply("Tell me the rule, for example: 'remove rows where revenue is empty' or 'keep only rows where region = East'.")
        m = re.search(r"\bsort\s+(?:the\s+)?(?:data|table|rows)\s+by\s+(.+)$", low)
        if m and self._col(m.group(1)):
            return self._propose({"op": "sort", "by": [self._col(m.group(1))], "desc": bool(re.search(r"desc|high", low))})
        m = re.search(r"\b(drop|delete|remove)\s+(?:the\s+)?columns?\s+(.+)$", low)
        if m:
            cols = [c for c, _, _ in self.parser.find_cols(m.group(2))]
            if cols:
                return self._propose({"op": "drop_columns", "columns": cols})
        return None

    # ------------------------------------------------------------------ chat
    def insights(self) -> list[Insight]:
        if self._ins is None:
            self._ins = mine(self.t)
        return self._ins

    def handle(self, text: str, current: ChartSpec | None) -> Reply:
        t = (text or "").strip()
        low = t.lower()
        if not t:
            return Reply("Ask me for a chart, an insight, or a data fix. Type 'help' for examples.")
        if re.fullmatch(r"(help|\?|what can you do.*|how (do|can) i.*)", low):
            return Reply(HELP)
        if re.fullmatch(r"undo( that| the last (change|chart))?", low):
            return Reply("Undid the last chart change.", actions=[{"type": "undo"}])
        if self.last_advice and re.search(r"\b(apply|do|use|yes|go ahead)\b.*\b(suggestion|advice|better|that|it)\b|^yes\b|^do it\b", low) and current is not None:
            a = self.last_advice[0]
            if a.patch:
                spec = current.copy(**a.patch)
                if not validate(spec, self.t):
                    self.last_advice = []
                    return self._chart_reply(spec, [f"Applied: {a.title}"])
        prep = self.parse_prep(t)
        if prep is not None:
            return prep
        if re.search(r"\b(add|save|pin|put|send)\b.*\b(dashboard|board)\b", low):
            return Reply("Added this chart to your dashboard." if current is not None else "Make a chart first, then I can add it to a dashboard.", actions=[{"type": "add_to_dashboard"}] if current is not None else [])
        if re.search(r"\b(make|create|build|generate|export|prepare|turn)\b.*\b(presentation|deck|slides?|powerpoint|pptx|ppt)\b", low):
            return Reply("Opening the presentation builder with your insights and charts.", actions=[{"type": "open", "page": "Present"}])
        m = re.fullmatch(r"(?:chart|show|plot)\s+insight\s+(\d+)", low)
        if m and self.insights() and 1 <= int(m.group(1)) <= len(self.insights()) and self.insights()[int(m.group(1)) - 1].spec is not None:
            return self._chart_reply(self.insights()[int(m.group(1)) - 1].spec, [self.insights()[int(m.group(1)) - 1].title])
        if re.search(r"\b(insights?|what stands out|anything interesting|interesting|patterns?|hidden|surprising|what should i (do|focus|look)|recommend\w*|next steps?|findings?|analy[sz]e (the |my )?data|explore (the |my )?data|tell me about (the |my )?data|overview)\b", low) and not self.parser.find_cols(low):
            ins = self.insights()
            if not ins:
                return Reply("I tested the relationships, group differences, trends and weekly patterns in this data and found nothing that holds up statistically. That is a real answer: the data looks like it has no strong hidden pattern at this level. Try a specific question, e.g. 'revenue by region'.")
            lines = [f"**{i + 1}. {x.title}** ({x.confidence} confidence). {x.detail} *Next step:* {x.next_step}" for i, x in enumerate(ins[:5])]
            return Reply("Here is what stands out. Each finding survives a statistical check across every comparison I made, so they are not coincidences of searching.\n\n" + "\n\n".join(lines) + "\n\nSay 'chart insight 1' to see it.", insights=ins[:5])
        if re.search(r"\b(better way|better chart|improve|suggest\w*|am i missing|anything missing|what else|is (this|that) (the )?(right|best) chart|how (can|could) i (show|present))\b", low) and current is not None:
            res = cp.run(current, self.t)
            self.last_advice = advise(current, res, self.t)
            if not self.last_advice:
                return Reply("This chart suits the question well: the type fits the data, it is readable, and nothing important looks missing.")
            return Reply("Here is how I would improve it:\n\n" + "\n\n".join(f"**{a.title}.** {a.why}" for a in self.last_advice[:3]) + "\n\nSay 'apply suggestion' to use the first one.", advice=self.last_advice[:3])
        if re.search(r"\b(columns?|fields|schema|what data|describe|profile|data dictionary)\b", low) and not re.search(r"\b(by|per|vs|over|chart|plot|graph)\b", low):
            return Reply(f"This dataset has {len(self.t.df):,} rows and {len(self.t.names)} columns.", table=self.t.describe())
        parsed = self.parser.parse(t, current)
        if parsed.spec is not None:
            return self._chart_reply(parsed.spec, parsed.changes)
        if self.sales_answer is not None:
            ans = self.sales_answer(t)
            if ans:
                return Reply(ans)
        return Reply(parsed.error or "I did not understand that. Type 'help' for examples.")

    def _chart_reply(self, spec: ChartSpec, changes: list[str]) -> Reply:
        problems = validate(spec, self.t)
        if problems:
            return Reply("I cannot draw that yet: " + " ".join(problems))
        try:
            res = cp.run(spec, self.t)
        except Exception as e:  # noqa: BLE001
            return Reply(f"That chart could not be computed ({type(e).__name__}). Try simplifying it.")
        self.last_advice = advise(spec, res, self.t)
        txt = describe_spec(spec, res) + (" " + "; ".join(changes) + "." if changes else "")
        if res.data.empty:
            txt += " No rows match, so the chart is empty. Try removing a filter."
        if self.last_advice:
            txt += f"\n\nA better way to show this: **{self.last_advice[0].title}**. {self.last_advice[0].why} Say 'apply suggestion' to use it."
        return Reply(txt, spec=spec, advice=self.last_advice[:3])
