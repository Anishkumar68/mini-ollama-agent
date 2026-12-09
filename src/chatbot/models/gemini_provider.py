"""Direct async Google Gemini provider (`google-genai`)."""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator
from typing import Any

from google import genai
from google.genai import types

from chatbot.models.base import LLMResponse, StreamChunk, ToolCallRequest


class GeminiProvider:
    name = "gemini"

    def __init__(
        self,
        api_key: str,
        default_model: str = "gemini-2.5-flash",
    ) -> None:
        self.default_model = default_model
        self.client = genai.Client(api_key=api_key)

    @staticmethod
    def _build_contents(
        messages: list[dict[str, Any]],
    ) -> tuple[str | None, list[types.Content]]:
        system_parts: list[str] = []
        contents: list[types.Content] = []
        for m in messages:
            role = m["role"]
            text_val = str(m.get("content") or "")
            if role == "system":
                if text_val:
                    system_parts.append(text_val)
            elif role == "assistant":
                contents.append(types.Content(role="model", parts=[types.Part.from_text(text=text_val)]))
            else:
                contents.append(types.Content(role="user", parts=[types.Part.from_text(text=text_val)]))
        return ("\n\n".join(system_parts) if system_parts else None), contents

    @staticmethod
    def _convert_tools(tools: list[dict[str, Any]] | None) -> list[Any] | None:
        if not tools:
            return None
        decls = []
        for t in tools:
            fn = t.get("function", {})
            decls.append(
                types.FunctionDeclaration(
                    name=fn["name"],
                    description=fn.get("description", ""),
                    parameters_json_schema=fn.get("parameters", {"type": "object", "properties": {}}),
                )
            )
        return [types.Tool(function_declarations=decls)]

    async def stream_chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        model: str | None = None,
        temperature: float = 0.2,
        max_tokens: int = 1024,
    ) -> AsyncIterator[StreamChunk]:
        chosen = model or self.default_model
        sys_inst, contents = self._build_contents(messages)
        cfg = types.GenerateContentConfig(
            temperature=temperature,
            max_output_tokens=max_tokens,
            system_instruction=sys_inst,
            tools=self._convert_tools(tools),
        )

        calls: list[ToolCallRequest] = []
        p_tok = 0
        c_tok = 0

        async for chunk in await self.client.aio.models.generate_content_stream(
            model=chosen, contents=contents, config=cfg
        ):
            usage = getattr(chunk, "usage_metadata", None)
            if usage is not None:
                p_tok = int(usage.prompt_token_count or 0)
                c_tok = int(usage.candidates_token_count or 0)

            if chunk.text:
                yield StreamChunk(delta_text=chunk.text)

            fcs = getattr(chunk, "function_calls", None)
            if fcs:
                for fc in fcs:
                    calls.append(
                        ToolCallRequest(
                            id=f"call_{uuid.uuid4().hex[:8]}",
                            name=str(fc.name),
                            arguments=dict(fc.args or {}),
                        )
                    )

        yield StreamChunk(
            tool_calls=calls,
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
        return None
