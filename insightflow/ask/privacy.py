"""What leaves the machine when an external LLM is used: aggregated tool results only, with customer identifiers masked."""
from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..config import LIMITS

_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
_PHONE = re.compile(r"(?<!\d)(?:\+?\d[\s-]?){10,13}(?!\d)")


@dataclass
class PrivacyPolicy:
    mask_customers: bool = True
    share_dimension_values: bool = True     # product/region/category names help the model pick filters
    max_rows_per_tool: int = LIMITS.llm_max_rows_per_tool


class Masker:
    """Replace customer identifiers with stable tokens before text leaves the device, and restore them after."""

    def __init__(self, salt: str | None = None):
        self.salt = salt or os.urandom(8).hex()
        self.forward: dict[str, str] = {}
        self.reverse: dict[str, str] = {}

    def token(self, real: str) -> str:
        if real not in self.forward:
            t = "CUST-" + hashlib.sha256((self.salt + str(real)).encode()).hexdigest()[:6]
            self.forward[real] = t
            self.reverse[t] = str(real)
        return self.forward[real]

    def mask_text(self, text: str) -> str:
        text = _EMAIL.sub("[email]", _PHONE.sub("[phone]", text))
        for real in sorted(self.forward, key=len, reverse=True):
            text = text.replace(real, self.forward[real])
        return text

    def unmask(self, text: str) -> str:
        for tok in sorted(self.reverse, key=len, reverse=True):
            text = text.replace(tok, self.reverse[tok])
        return text


def _clean(v):
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating, float)):
        return None if not np.isfinite(v) else round(float(v), 4)
    if isinstance(v, (pd.Timestamp,)):
        return v.strftime("%Y-%m-%d")
    return v


def payload_for_llm(result, policy: PrivacyPolicy, masker: Masker) -> dict:
    """The exact structure sent to the model for one tool call. Never contains raw rows."""
    if not result.ok:
        return {"tool": result.name, "error": result.error}
    tbl = None
    if result.table is not None and len(result.table):
        t = result.table.head(policy.max_rows_per_tool).copy()
        if policy.mask_customers:
            for c in t.columns:
                if "customer" in str(c).lower():
                    t[c] = t[c].map(lambda v: masker.token(str(v)) if pd.notna(v) else v)
        tbl = [{k: _clean(v) for k, v in row.items()} for row in t.to_dict("records")]
    summary = masker.mask_text(result.summary) if policy.mask_customers else result.summary
    facts = json.loads(json.dumps(result.facts, default=lambda o: _clean(o) if not isinstance(o, (set, tuple)) else list(o)))
    if policy.mask_customers and "members" in facts and result.args.get("by") == "customer_id":
        facts["members"] = [masker.token(str(m)) for m in facts["members"]]
        facts.pop("top_label", None)
    return {"tool": result.name, "summary": summary, "table": tbl, "facts": facts, "notes": result.notes,
            "caveats": result.caveats[:4], "rows_total": None if result.table is None else int(len(result.table))}
