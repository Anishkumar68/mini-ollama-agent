"""Proxy-safe SSE event formatting with keepalive heartbeats."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from typing import Any

from chatbot.core.agent import AgentEvent

SSE_HEADERS = {
    "Cache-Control": "no-cache, no-transform",
    "Connection": "keep-alive",
    "X-Accel-Buffering": "no",
}


def format_sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


async def stream_agent_sse(
    events: AsyncIterator[AgentEvent],
    heartbeat_sec: int = 15,
) -> AsyncIterator[str]:
    """Wraps an AgentEvent async stream with periodic SSE heartbeat comments."""
    queue: asyncio.Queue[AgentEvent | None] = asyncio.Queue()

    async def _pump() -> None:
        try:
            async for ev in events:
                await queue.put(ev)
        finally:
            await queue.put(None)

    pump_task = asyncio.create_task(_pump())
    try:
        while True:
            try:
                item = await asyncio.wait_for(queue.get(), timeout=max(1, heartbeat_sec))
            except TimeoutError:
                yield ": heartbeat\n\n"
                continue

            if item is None:
                break

            payload: dict[str, Any] = {"type": item.type}
            if item.content:
                payload["content"] = item.content
            if item.tool_name:
                payload["tool_name"] = item.tool_name
            if item.tool_args:
                payload["tool_args"] = item.tool_args
            if item.is_error:
                payload["is_error"] = True
            if item.meta:
                payload["meta"] = item.meta
            yield format_sse(item.type, payload)
    finally:
        if not pump_task.done():
            pump_task.cancel()
