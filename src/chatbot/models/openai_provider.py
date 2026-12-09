"""Direct async OpenAI & OpenAI-compatible (vLLM, Groq, OpenRouter) provider."""

from __future__ import annotations

import json
import uuid
from collections.abc import AsyncIterator
from typing import Any

from openai import AsyncOpenAI

from chatbot.models.base import LLMResponse, StreamChunk, ThinkStreamParser, ToolCallRequest


class OpenAIProvider:
    name = "openai"

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.openai.com/v1",
        default_model: str = "gpt-4o-mini",
        timeout_sec: float = 60.0,
        provider_name: str = "openai",
    ) -> None:
        self.name = provider_name
        self.default_model = default_model
        self.client = AsyncOpenAI(api_key=api_key, base_url=base_url, timeout=timeout_sec)

    @staticmethod
    def _format_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        formatted: list[dict[str, Any]] = []
        for idx, m in enumerate(messages):
            role = m["role"]
            if role == "tool":
                formatted.append(
                    {
                        "role": "tool",
                        "tool_call_id": m.get("tool_call_id") or f"call_{idx}",
                        "content": m.get("content") or "",
                    }
                )
            elif role == "assistant" and m.get("tool_calls"):
                calls = []
                for j, tc in enumerate(m["tool_calls"]):
                    fn = tc.get("function", tc)
                    args = fn.get("arguments", {})
                    if not isinstance(args, str):
                        args = json.dumps(args)
                    calls.append(
                        {
                            "id": tc.get("id") or f"call_{idx}_{j}",
                            "type": "function",
                            "function": {"name": fn["name"], "arguments": args},
                        }
                    )
                formatted.append(
                    {"role": "assistant", "content": m.get("content") or "", "tool_calls": calls}
                )
            else:
                formatted.append({"role": role, "content": m.get("content") or ""})
        return formatted

    async def stream_chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        model: str | None = None,
        temperature: float = 0.2,
        max_tokens: int = 1024,
    ) -> AsyncIterator[StreamChunk]:
        chosen = model or self.default_model
        kwargs: dict[str, Any] = {
            "model": chosen,
            "messages": self._format_messages(messages),
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
        }
        if self.name == "openai":
            kwargs["stream_options"] = {"include_usage": True}
        if tools:
            kwargs["tools"] = tools

        parser = ThinkStreamParser()
        tc_buffers: dict[int, dict[str, str]] = {}
        p_tok = 0
        c_tok = 0

        stream = await self.client.chat.completions.create(**kwargs)
        async for event in stream:
            if getattr(event, "usage", None):
                p_tok = int(event.usage.prompt_tokens or 0)
                c_tok = int(event.usage.completion_tokens or 0)

            if not event.choices:
                continue
            choice = event.choices[0]
            delta = choice.delta

            vis_delta = ""
            think_delta = ""
            if delta and delta.content:
                vis_delta, think_delta = parser.feed(delta.content)

            if delta and delta.tool_calls:
                for tc in delta.tool_calls:
                    buf = tc_buffers.setdefault(
                        tc.index,
                        {"id": tc.id or f"call_{uuid.uuid4().hex[:8]}", "name": "", "args": ""},
                    )
                    if tc.id:
                        buf["id"] = tc.id
                    if tc.function and tc.function.name:
                        buf["name"] += tc.function.name
                    if tc.function and tc.function.arguments:
                        buf["args"] += tc.function.arguments

            if vis_delta or think_delta:
                yield StreamChunk(delta_text=vis_delta, delta_thinking=think_delta)

        rem_text, rem_think = parser.flush()
        final_calls = [
            ToolCallRequest(id=b["id"], name=b["name"], arguments=b["args"] or "{}")
            for _, b in sorted(tc_buffers.items())
            if b["name"]
        ]
        yield StreamChunk(
            delta_text=rem_text,
            delta_thinking=rem_think,
            tool_calls=final_calls,
            done=True,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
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
        calls: list[ToolCallRequest] = []
        p_tok = 0
        c_tok = 0
        chosen = model or self.default_model

        async for chunk in self.stream_chat(messages, tools, chosen, temperature, max_tokens):
            if chunk.delta_text:
                text_parts.append(chunk.delta_text)
            if chunk.delta_thinking:
                think_parts.append(chunk.delta_thinking)
            if chunk.tool_calls:
                calls.extend(chunk.tool_calls)
            if chunk.done:
                p_tok = chunk.prompt_tokens
                c_tok = chunk.completion_tokens

        return LLMResponse(
            text="".join(text_parts),
            thinking="".join(think_parts),
            tool_calls=calls,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            model=chosen,
        )

    async def test_connection(self) -> tuple[bool, list[str], str | None]:
        """Tests endpoint reachability with a fast 3s timeout and discovers models."""
        try:
            resp = await self.client.models.list(timeout=3.0)
            ids = [m.id for m in resp.data if getattr(m, "id", None)]
            return True, (ids or [self.default_model]), None
        except Exception as exc:
            return False, [self.default_model], str(exc)

    async def list_models(self) -> list[str]:
        _, models, _ = await self.test_connection()
        return models

    async def close(self) -> None:
        await self.client.close()
