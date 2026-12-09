"""Unified async LLM & Embedding provider protocols and incremental stream parsers."""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass
class ToolCallRequest:
    id: str
    name: str
    arguments: dict[str, Any] | str


@dataclass
class StreamChunk:
    delta_text: str = ""
    delta_thinking: str = ""
    tool_calls: list[ToolCallRequest] = field(default_factory=list)
    done: bool = False
    prompt_tokens: int = 0
    completion_tokens: int = 0


@dataclass
class LLMResponse:
    text: str
    thinking: str = ""
    tool_calls: list[ToolCallRequest] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    model: str = ""


class ThinkStreamParser:
    """Incrementally splits `<think>...</think>` blocks from streamed tokens."""

    OPEN_TAG = "<think>"
    CLOSE_TAG = "</think>"

    def __init__(self) -> None:
        self._buf = ""
        self._in_think = False

    def feed(self, token: str) -> tuple[str, str]:
        """Returns `(visible_text_delta, thinking_delta)` for an incoming token."""
        if not token:
            return "", ""
        self._buf += token
        out_text: list[str] = []
        out_think: list[str] = []

        while self._buf:
            if not self._in_think:
                idx = self._buf.find(self.OPEN_TAG)
                if idx != -1:
                    if idx > 0:
                        out_text.append(self._buf[:idx])
                    self._buf = self._buf[idx + len(self.OPEN_TAG) :]
                    self._in_think = True
                else:
                    # Hold back potential partial `<think>` suffix
                    keep = self._partial_suffix_len(self._buf, self.OPEN_TAG)
                    emit_end = len(self._buf) - keep
                    if emit_end > 0:
                        out_text.append(self._buf[:emit_end])
                        self._buf = self._buf[emit_end:]
                    break
            else:
                idx = self._buf.find(self.CLOSE_TAG)
                if idx != -1:
                    if idx > 0:
                        out_think.append(self._buf[:idx])
                    self._buf = self._buf[idx + len(self.CLOSE_TAG) :]
                    self._in_think = False
                else:
                    keep = self._partial_suffix_len(self._buf, self.CLOSE_TAG)
                    emit_end = len(self._buf) - keep
                    if emit_end > 0:
                        out_think.append(self._buf[:emit_end])
                        self._buf = self._buf[emit_end:]
                    break

        return "".join(out_text), "".join(out_think)

    def flush(self) -> tuple[str, str]:
        if not self._buf:
            return "", ""
        rem = self._buf
        self._buf = ""
        return ("", rem) if self._in_think else (rem, "")

    @staticmethod
    def _partial_suffix_len(buf: str, tag: str) -> int:
        max_check = min(len(buf), len(tag) - 1)
        for length in range(max_check, 0, -1):
            if buf.endswith(tag[:length]):
                return length
        return 0


class LLMProvider(Protocol):
    name: str

    def stream_chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        model: str | None = None,
        temperature: float = 0.2,
        max_tokens: int = 1024,
    ) -> AsyncIterator[StreamChunk]: ...

    async def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        model: str | None = None,
        temperature: float = 0.2,
        max_tokens: int = 1024,
    ) -> LLMResponse: ...

    async def list_models(self) -> list[str]: ...
    async def close(self) -> None: ...


class EmbeddingProvider(Protocol):
    async def embed(self, texts: list[str]) -> list[list[float]]: ...
    async def close(self) -> None: ...
