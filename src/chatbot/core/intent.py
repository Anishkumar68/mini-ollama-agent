"""Zero-latency intent classifier for greeting/small-talk shortcuts."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

IntentType = Literal["greeting", "task"]

_PURE_GREETING_RE = re.compile(
    r"^(?:"
    r"hi+|hello+|hey+|heya|hiya|yo|sup|howdy|greetings|"
    r"good\s+(?:morning|afternoon|evening|night|day)|"
    r"how\s+are\s+you(?:\s+doing)?|how(?:'s|\s+is)\s+it\s+going|"
    r"what(?:'s|\s+is)\s+up|whats\s+up|"
    r"thanks?(?:\s+you)?|thank\s+you(?:\s+so\s+much)?|thx|ty|"
    r"bye+|goodbye|see\s+ya|see\s+you(?:\s+later)?|ok(?:ay)?|cool|nice|great"
    r")[\s!.,?~]*$",
    re.IGNORECASE,
)

_TASK_HINT_RE = re.compile(
    r"\b(?:read|write|edit|list|search|find|run|exec|debug|fix|explain|create|delete|"
    r"build|test|check|show|open|fetch|http|file|code|error|bug|mcp|rag|doc|docs)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class IntentResult:
    intent: IntentType
    skip_rag: bool
    skip_tools: bool


def classify_intent(user_text: str) -> IntentResult:
    """Classifies user prompt in <0.1ms to skip RAG & tool schemas on pure greetings."""
    cleaned = user_text.strip()
    if not cleaned:
        return IntentResult(intent="greeting", skip_rag=True, skip_tools=True)

    if _PURE_GREETING_RE.match(cleaned) and not _TASK_HINT_RE.search(cleaned):
        return IntentResult(intent="greeting", skip_rag=True, skip_tools=True)

    return IntentResult(intent="task", skip_rag=False, skip_tools=False)
