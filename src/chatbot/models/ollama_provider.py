"""Direct async HTTP/2-pooled Ollama LLM provider with streaming & <think> extraction."""

from __future__ import annotations

import json
import uuid
from collections.abc import AsyncIterator
from typing import Any

import httpx

from chatbot.models.base import LLMResponse, StreamChunk, ThinkStreamParser, ToolCallRequest


class OllamaProvider:
    name = "ollama"

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        default_model: str = "llama3.2:latest",
        timeout_sec: float = 60.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.default_model = default_model
        self.client = httpx.AsyncClient(
            base_url=self.base_url,
            timeout=httpx.Timeout(timeout_sec, connect=10.0),
            limits=httpx.Limits(max_connections=50, max_keepalive_connections=20),
        )

    @staticmethod
    def _format_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        formatted: list[dict[str, Any]] = []
        for m in messages:
            entry: dict[str, Any] = {"role": m["role"], "content": m.get("content") or ""}
            if m.get("tool_calls"):
                entry["tool_calls"] = m["tool_calls"]
            if m.get("tool_name"):
                entry["tool_name"] = m["tool_name"]
            formatted.append(entry)
        return formatted

    async def stream_chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        model: str | None = None,
        temperature: float = 0.2,
        max_tokens: int = 1024,
    ) -> AsyncIterator[StreamChunk]:
        payload: dict[str, Any] = {
            "model": model or self.default_model,
            "messages": self._format_messages(messages),
            "stream": True,
            "options": {"temperature": temperature, "num_predict": max_tokens},
        }
        if tools:
            payload["tools"] = tools

        parser = ThinkStreamParser()
        collected_calls: list[ToolCallRequest] = []

        async with self.client.stream("POST", "/api/chat", json=payload) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line:
                    continue
                data = json.loads(line)
                msg = data.get("message") or {}

                # Ollama native thinking field (for models supporting `thinking`)
                raw_think = msg.get("thinking") or ""
                raw_content = msg.get("content") or ""

                vis_delta, tag_think_delta = parser.feed(raw_content)
                combined_think = raw_think + tag_think_delta

                for tc in msg.get("tool_calls") or []:
                    fn = tc.get("function") or {}
                    collected_calls.append(
                        ToolCallRequest(
                            id=tc.get("id") or f"call_{uuid.uuid4().hex[:10]}",
                            name=str(fn.get("name") or ""),
                            arguments=fn.get("arguments") or {},
                        )
                    )

                is_done = bool(data.get("done", False))
                if is_done:
                    rem_text, rem_think = parser.flush()
                    vis_delta += rem_text
                    combined_think += rem_think

                if vis_delta or combined_think or is_done:
                    yield StreamChunk(
                        delta_text=vis_delta,
                        delta_thinking=combined_think,
                        tool_calls=collected_calls if is_done else [],
                        done=is_done,
                        prompt_tokens=int(data.get("prompt_eval_count") or 0),
                        completion_tokens=int(data.get("eval_count") or 0),
                    )

    async def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        model: str | None = None,
        temperature: float = 0.2,
        max_tokens: int = 1024,
    ) -> LLMResponse:
        text_parts: list[str] = []
        think_parts: list[str] = []
        tool_calls: list[ToolCallRequest] = []
        p_tok = 0
        c_tok = 0
        chosen = model or self.default_model

        async for chunk in self.stream_chat(messages, tools, chosen, temperature, max_tokens):
            if chunk.delta_text:
                text_parts.append(chunk.delta_text)
            if chunk.delta_thinking:
                think_parts.append(chunk.delta_thinking)
            if chunk.tool_calls:
                tool_calls.extend(chunk.tool_calls)
            if chunk.done:
                p_tok = chunk.prompt_tokens
                c_tok = chunk.completion_tokens

        return LLMResponse(
            text="".join(text_parts),
            thinking="".join(think_parts),
            tool_calls=tool_calls,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            model=chosen,
        )

    async def list_models(self) -> list[str]:
        try:
            resp = await self.client.get("/api/tags", timeout=3.0)
            resp.raise_for_status()
            data = resp.json()
            return [m["name"] for m in data.get("models", []) if "name" in m]
        except Exception:
            return []

    async def close(self) -> None:
        await self.client.aclose()
