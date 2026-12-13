"""Answer a question: route (offline) or let an LLM pick tools, then verify every number in the final text."""
from __future__ import annotations

import json
from dataclasses import dataclass, field

from ..config import LIMITS
from ..context import AnalysisContext
from .grounding import allowed_numbers, ungrounded
from .llm import LLMError, build_system_prompt
from .privacy import Masker, PrivacyPolicy, payload_for_llm
from .router import examples, route
from .tools import SPECS, ToolResult, Toolbox


@dataclass
class Answer:
    question: str
    text: str
    results: list[ToolResult] = field(default_factory=list)
    mode: str = "rules"
    notes: list[str] = field(default_factory=list)
    followups: list[str] = field(default_factory=list)
    grounded: bool | None = None
    ungrounded: list[str] = field(default_factory=list)
    trace: list[dict] = field(default_factory=list)
    payloads: list[str] = field(default_factory=list)   # exactly what was sent to the model


def compose(results: list[ToolResult]) -> str:
    return "\n\n".join((r.summary if r.ok else (r.error or "")) for r in results).strip()


class Agent:
    def __init__(self, ctx: AnalysisContext, provider=None, policy: PrivacyPolicy | None = None):
        self.ctx, self.provider, self.policy = ctx, provider, policy or PrivacyPolicy()
        self.tools = Toolbox(ctx)
        self.history: list[str] = []

    # ------------------------------------------------------------------ offline
    def _rules(self, question: str) -> Answer:
        calls = route(question, self.ctx)
        if not calls:
            return Answer(question, "I couldn't match that to an analysis I can run reliably. Try one of these, or connect an AI model in the sidebar for more flexible wording.",
                          followups=examples(self.ctx)[:5], mode="rules")
        results = [self.tools.call(n, a) for n, a in calls[:3]]
        notes = list(dict.fromkeys(n for r in results for n in r.notes))
        fol = list(dict.fromkeys(f for r in results if r.ok for f in r.followups))[:4]
        return Answer(question, compose(results), results, "rules", notes, fol, trace=[{"tool": n, "args": a} for n, a in calls])

    # ------------------------------------------------------------------ LLM
    def _llm(self, question: str) -> Answer:
        masker = Masker()
        system = build_system_prompt(self.ctx, self.history, self.policy.share_dimension_values)
        messages: list[dict] = [{"role": "user", "content": question}]
        results: list[ToolResult] = []
        trace, payloads = [], []
        for rnd in range(LIMITS.llm_max_tool_rounds):
            turn = self.provider.step(system, messages, SPECS)
            if not turn.tool_calls:
                final = turn.text
                break
            messages.append({"role": "assistant", "text": turn.text, "tool_calls": turn.tool_calls})
            outs = []
            for tc in turn.tool_calls:
                res = self.tools.call(tc.name, tc.args)
                results.append(res)
                payload = json.dumps(payload_for_llm(res, self.policy, masker), default=str)
                payloads.append(payload)
                trace.append({"round": rnd + 1, "tool": tc.name, "args": tc.args, "ok": res.ok})
                outs.append({"id": tc.id, "name": tc.name, "content": payload})
            messages.append({"role": "tool", "results": outs})
        else:
            final = ""
        final = masker.unmask(final or "")
        allowed = allowed_numbers(results)
        bad = ungrounded(final, allowed) if final else []
        if bad and results:
            messages.append({"role": "user", "content": "Your answer contained numbers that are not in the tool results: "
                             + ", ".join(bad[:6]) + ". Rewrite it using only numbers that appear in the tool results."})
            retry = self.provider.step(system, messages, SPECS)
            final2 = masker.unmask(retry.text or "")
            bad2 = ungrounded(final2, allowed) if final2 else []
            if not bad2 and final2:
                final, bad = final2, []
            else:
                bad = bad2 or bad
        notes = list(dict.fromkeys(n for r in results for n in r.notes))
        fol = list(dict.fromkeys(f for r in results if r.ok for f in r.followups))[:4]
        if not final or bad or (not results and any(ch.isdigit() for ch in final)):
            text = compose(results) if results else "I couldn't answer that from your data."
            note = "The AI's wording could not be verified against the computed results, so the computed summary is shown instead." if final else ""
            return Answer(question, text, results, "llm", notes + ([note] if note else []), fol, False, bad, trace, payloads)
        return Answer(question, final, results, "llm", notes, fol, True, [], trace, payloads)

    def ask(self, question: str) -> Answer:
        question = (question or "").strip()
        if not question:
            return Answer(question, "Ask a question about your sales data, for example: " + examples(self.ctx)[0], followups=examples(self.ctx)[:4])
        try:
            if self.provider is not None:
                ans = self._llm(question)
            else:
                ans = self._rules(question)
        except LLMError as e:
            ans = self._rules(question)
            ans.notes.insert(0, f"{e} Used the built-in analysis instead.")
        self.history.append(question)
        return ans
