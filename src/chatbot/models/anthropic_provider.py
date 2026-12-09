"""Direct async Anthropic Claude provider."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

from anthropic import AsyncAnthropic

from chatbot.models.base import LLMResponse, StreamChunk, ToolCallRequest


class AnthropicProvider:
    name = "anthropic"

    def __init__(
        self,
        api_key: str,
        default_model: str = "claude-3-5-sonnet-latest",
        timeout_sec: float = 60.0,
    ) -> None:
        self.default_model = default_model
        self.client = AsyncAnthropic(api_key=api_key, timeout=timeout_sec)

    @staticmethod
    def _split_system_and_messages(
        messages: list[dict[str, Any]],
    ) -> tuple[str, list[dict[str, Any]]]:
        sys_parts: list[str] = []
        convo: list[dict[str, Any]] = []
        for m in messages:
            if m["role"] == "system":
                if m.get("content"):
                    sys_parts.append(str(m["content"]))
            elif m["role"] == "tool":
                convo.append(
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": m.get("tool_call_id") or "tool_0",
                                "content": str(m.get("content") or ""),
                            }
                        ],
                    }
                )
            else:
                convo.append({"role": m["role"], "content": str(m.get("content") or "")})
        return "\n\n".join(sys_parts), convo

    @staticmethod
    def _convert_tools(tools: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
        if not tools:
            return []
        converted = []
        for t in tools:
            fn = t.get("function", {})
            converted.append(
                {
                    "name": fn["name"],
                    "description": fn.get("description", ""),
                    "input_schema": fn.get("parameters", {"type": "object", "properties": {}}),
                }
            )
        return converted

    async def stream_chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        model: str | None = None,
        temperature: float = 0.2,
        max_tokens: int = 1024,
    ) -> AsyncIterator[StreamChunk]:
        chosen = model or self.default_model
        system_prompt, convo = self._split_system_and_messages(messages)
        kwargs: dict[str, Any] = {
            "model": chosen,
            "messages": convo,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if system_prompt:
            kwargs["system"] = system_prompt
        anth_tools = self._convert_tools(tools)
        if anth_tools:
            kwargs["tools"] = anth_tools

        async with self.client.messages.stream(**kwargs) as stream:
            async for text_delta in stream.text_stream:
                yield StreamChunk(delta_text=text_delta)

            final_msg = await stream.get_final_message()
            calls: list[ToolCallRequest] = []
            for block in final_msg.content:
                if block.type == "tool_use":
                    calls.append(
                        ToolCallRequest(
                            id=block.id,
                            name=block.name,
                            arguments=dict(block.input or {}),
                        )
                    )
            usage = final_msg.usage
            yield StreamChunk(
                tool_calls=calls,
                done=True,
                prompt_tokens=int(getattr(usage, "input_tokens", 0) or 0),
                completion_tokens=int(getattr(usage, "output_tokens", 0) or 0),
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
        calls: list[ToolCallRequest] = []
        p_tok = 0
        c_tok = 0
        chosen = model or self.default_model

        async for chunk in self.stream_chat(messages, tools, chosen, temperature, max_tokens):
            if chunk.delta_text:
                text_parts.append(chunk.delta_text)
            if chunk.tool_calls:
                calls.extend(chunk.tool_calls)
            if chunk.done:
                p_tok = chunk.prompt_tokens
                c_tok = chunk.completion_tokens

        return LLMResponse(
            text="".join(text_parts),
            tool_calls=calls,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            model=chosen,
        )

    async def list_models(self) -> list[str]:
        return [self.default_model]

    async def close(self) -> None:
        await self.client.close()
