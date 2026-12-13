"""Central limits and settings. Everything user-facing that could be abused is capped here."""
from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Limits:
    max_upload_mb: int = 50
    max_rows: int = 2_000_000
    sql_timeout_s: float = 8.0
    sql_max_rows: int = 1000
    sql_max_chars: int = 4000
    llm_max_rows_per_tool: int = 50
    llm_max_tool_rounds: int = 6


LIMITS = Limits()

# LLM settings are optional: the app works fully offline without them.
DEFAULT_ANTHROPIC_MODEL = os.getenv("INSIGHTFLOW_ANTHROPIC_MODEL", "claude-sonnet-5-5")
DEFAULT_OPENAI_COMPAT_URL = os.getenv("INSIGHTFLOW_OPENAI_BASE_URL", "http://localhost:11434/v1")
DEFAULT_OPENAI_COMPAT_MODEL = os.getenv("INSIGHTFLOW_OPENAI_MODEL", "llama3.1")
