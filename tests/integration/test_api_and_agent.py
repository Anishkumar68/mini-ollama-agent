"""Integration tests for FastAPI SSE/REST endpoints, parallel tools, auth & compaction."""

from __future__ import annotations

import json
from pathlib import Path

from httpx import ASGITransport, AsyncClient

from chatbot.integrations.api_server import create_app
from chatbot.models.base import StreamChunk, ToolCallRequest


async def test_health_ui_and_metrics(test_container) -> None:
    container, _ = test_container
    app = create_app(settings=container.settings, prebuilt_container=container)

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        ui = await client.get("/")
        assert ui.status_code == 200
        assert "GenAI Chatbot" in ui.text

        live = await client.get("/health/live")
        assert live.status_code == 200
        assert live.json()["status"] == "alive"

        ready = await client.get("/health/ready")
        assert ready.status_code == 200
        assert ready.json()["status"] == "ready"

        metrics = await client.get("/metrics")
        assert metrics.status_code == 200
        assert "chatbot_" in metrics.text or "process_" in metrics.text


async def test_parallel_tools_and_sse_streaming(test_container) -> None:
    container, mock_llm = test_container
    ws: Path = container.tools.fs.workspace
    (ws / "a.txt").write_text("alpha", encoding="utf-8")
    (ws / "b.txt").write_text("beta", encoding="utf-8")

    # Turn 1: LLM issues 2 parallel read_file tool calls; Turn 2: final answer
    mock_llm.script = [
        [
            StreamChunk(
                delta_thinking="reading both files in parallel",
                tool_calls=[
                    ToolCallRequest(id="c1", name="read_file", arguments={"filename": "a.txt"}),
                    ToolCallRequest(id="c2", name="read_file", arguments={"filename": "b.txt"}),
                ],
                done=True,
                prompt_tokens=20,
                completion_tokens=10,
            )
        ],
        [
            StreamChunk(delta_text="Files contain alpha and beta."),
            StreamChunk(done=True, prompt_tokens=30, completion_tokens=8),
        ],
    ]

    app = create_app(settings=container.settings, prebuilt_container=container)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        async with client.stream(
            "POST",
            "/v1/chat/stream",
            json={"session_id": "s1", "message": "Read a.txt and b.txt"},
        ) as resp:
            assert resp.status_code == 200
            assert resp.headers.get("x-accel-buffering") == "no"
            raw = (await resp.aread()).decode()

        assert "event: tool_call" in raw
        assert "event: tool_result" in raw
        assert "Files contain alpha and beta." in raw
        assert "event: done" in raw

        msgs = await client.get("/v1/sessions/s1/messages")
        assert msgs.status_code == 200
        assert len(msgs.json()["messages"]) >= 4


async def test_facts_crud_and_tenant_isolation(test_container) -> None:
    container, _ = test_container
    container.settings.security.auth_enabled = True
    container.settings.env.chatbot_api_keys = "key-a:tenant_a:member,key-b:tenant_b:member"
    app = create_app(settings=container.settings, prebuilt_container=container)

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        unauth = await client.get("/v1/facts")
        assert unauth.status_code == 401

        r1 = await client.post(
            "/v1/facts",
            headers={"X-API-Key": "key-a"},
            json={"key": "plan", "value": "enterprise"},
        )
        assert r1.status_code == 200

        facts_a = await client.get("/v1/facts", headers={"X-API-Key": "key-a"})
        facts_b = await client.get("/v1/facts", headers={"X-API-Key": "key-b"})
        assert facts_a.json()["facts"] == {"plan": "enterprise"}
        assert facts_b.json()["facts"] == {}


async def test_memory_compaction_strips_thinking(test_container) -> None:
    container, _ = test_container
    container.settings.memory.max_history_turns = 4
    container.settings.memory.compact_keep_last = 2

    await container.memory.get_session("default", "u1", "compact-s1")
    for i in range(6):
        await container.memory.add_turn(
            "default", "compact-s1", "assistant", f"<think>secret thought {i}</think>Answer {i}"
        )

    compacted = await container.memory.maybe_compact("default", "u1", "compact-s1")
    assert compacted is True
    sess = await container.memory.get_session("default", "u1", "compact-s1")
    assert sess.summary != ""
    assert "secret thought" not in sess.summary
    remaining = await container.repos.memory.get_messages("default", "compact-s1")
    assert len(remaining) == 2
    assert all("secret thought" not in m.content for m in remaining)
    assert json.dumps(remaining[0].content)  # serializable


async def test_greeting_skips_rag_and_emits_stage_timings(test_container) -> None:
    container, _ = test_container
    container.settings.rag.enabled = True

    class _SpyRetriever:
        def __init__(self) -> None:
            self.called = 0

        async def retrieve_with_timing(self, tenant_id: str, query: str):
            self.called += 1
            return [], None

    spy = _SpyRetriever()
    container.agent.retriever = spy

    app = create_app(settings=container.settings, prebuilt_container=container)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post("/v1/chat", json={"session_id": "greet-1", "message": "hello!"})
        assert resp.status_code == 200
        data = resp.json()
        assert spy.called == 0
        assert data["meta"]["intent"] == "greeting"
        timings = data["meta"]["stage_timings"]
        for key in (
            "guardrails_ms",
            "intent_ms",
            "embed_ms",
            "retrieve_ms",
            "prompt_build_ms",
            "llm_ttft_ms",
            "llm_total_ms",
            "tools_ms",
            "total_ms",
        ):
            assert key in timings


async def test_custom_provider_registration_and_listing(test_container) -> None:
    container, _ = test_container
    app = create_app(settings=container.settings, prebuilt_container=container)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        reg = await client.post(
            "/v1/providers/custom",
            json={
                "name": "llamacpp",
                "base_url": "http://localhost:8080",
                "model": "qwen2.5-3b",
            },
        )
        assert reg.status_code == 200
        assert reg.json()["base_url"] == "http://localhost:8080/v1"

        provs = await client.get("/v1/providers")
        assert provs.status_code == 200
        names = [p["name"] for p in provs.json()["providers"]]
        assert "llamacpp" in names
