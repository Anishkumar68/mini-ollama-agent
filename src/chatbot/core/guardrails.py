"""Input/output guardrails, PII redaction, prompt-injection detection, and tool policies."""

from __future__ import annotations

import re
from dataclasses import dataclass

from chatbot.config import Settings

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"(?<!\w)(?:\+?\d{1,3}[-.\s]?)?(?:\(?\d{3}\)?[-.\s]?)\d{3}[-.\s]?\d{4}(?!\w)")
_SECRET_RE = re.compile(
    r"\b(?:sk-[A-Za-z0-9_-]{16,}|ghp_[A-Za-z0-9]{20,}|AIza[0-9A-Za-z\-_]{25,}|xoxb-[0-9A-Za-z-]{20,})\b"
)
_SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")

_INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions", re.IGNORECASE),
    re.compile(r"reveal\s+(?:your\s+)?(?:system\s+prompt|hidden\s+instructions)", re.IGNORECASE),
    re.compile(r"bypass\s+(?:all\s+)?(?:safety|guardrails|security|auth)", re.IGNORECASE),
    re.compile(r"you\s+are\s+now\s+(?:DAN|developer\s+mode|unrestricted)", re.IGNORECASE),
]


@dataclass
class GuardrailOutcome:
    allowed: bool
    sanitized_text: str
    reason: str = ""
    pii_redacted: bool = False


class GuardrailsEngine:
    """Fast, zero-dependency-overhead safety & PII engine."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def redact_pii(self, text: str) -> tuple[str, bool]:
        if not self.settings.security.pii_redaction or not text:
            return text, False
        original = text
        text = _SECRET_RE.sub("[REDACTED_SECRET]", text)
        text = _SSN_RE.sub("[REDACTED_SSN]", text)
        text = _EMAIL_RE.sub("[REDACTED_EMAIL]", text)
        text = _PHONE_RE.sub("[REDACTED_PHONE]", text)
        return text, text != original

    def check_input(self, user_text: str) -> GuardrailOutcome:
        if self.settings.security.prompt_injection_check:
            for pat in _INJECTION_PATTERNS:
                if pat.search(user_text):
                    return GuardrailOutcome(
                        allowed=False,
                        sanitized_text="",
                        reason="Request blocked by prompt-injection guardrail.",
                    )
        sanitized, redacted = self.redact_pii(user_text)
        return GuardrailOutcome(allowed=True, sanitized_text=sanitized, pii_redacted=redacted)

    def check_output(self, assistant_text: str) -> str:
        sanitized, _ = self.redact_pii(assistant_text)
        return sanitized

    def is_tool_allowed(self, tool_name: str) -> bool:
        allowlist = self.settings.agent.tool_allowlist
        if not allowlist:
            return True
        # MCP tools follow `mcp__<server>__<tool>` and are gated by MCP sandbox allowlists
        if tool_name.startswith("mcp__"):
            return True
        return tool_name in allowlist

    def requires_approval(self, tool_name: str) -> bool:
        return tool_name in self.settings.agent.require_approval_for
