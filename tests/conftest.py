"""Shared pytest fixtures: isolated temp workspace, SQLite/in-memory repos, and mock LLM."""

from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest

from chatbot.app_container import AppContainer
from chatbot.config import Settings
from chatbot.core.agent import AgentOrchestrator
from chatbot.core.guardrails import GuardrailsEngine
from chatbot.core.memory import MemoryService
from chatbot.core.router import ModelRouter
from chatbot.mcp.client import MCPClientManager
from chatbot.models.base import LLMResponse, StreamChunk, ThinkStreamParser, ToolCallRequest
from chatbot.models.registry import ProviderRegistry
from chatbot.repositories.audit import DatabaseAuditRepository
from chatbot.repositories.factory import RepositoryBundle
from chatbot.repositories.redis_cache import InMemoryCacheRepository
from chatbot.repositories.sqlalchemy_memory import SQLiteMemoryRepository
from chatbot.tools.registry import ToolRegistry
from chatbot.utils.lifecycle import LifecycleManager


class MockLLMProvider:
    """Deterministic scripted LLM provider for unit & integration tests."""

    name = "mock"

    def __init__(self, script: list[list[StreamChunk]] | None = None) -> None:
        self.script = script or []
        self.calls: list[dict[str, Any]] = []
        self._turn = 0

    async def stream_chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        model: str | None = None,
        temperature: float = 0.2,
        max_tokens: int = 1024,
    ) -> AsyncIterator[StreamChunk]:
        self.calls.append({"messages": messages, "tools": tools, "model": model})
        if self._turn < len(self.script):
            chunks = self.script[self._turn]
            self._turn += 1
            for ch in chunks:
                yield ch
            return

        parser = ThinkStreamParser()
        t, th = parser.feed("<think>checking</think>Hello from mock!")
        yield StreamChunk(delta_text=t, delta_thinking=th)
        yield StreamChunk(done=True, prompt_tokens=10, completion_tokens=5)

    async def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        model: str | None = None,
        temperature: float = 0.2,
        max_tokens: int = 1024,
    ) -> LLMResponse:
        return LLMResponse(text="- Summary bullet", model=model or "mock-model")

    async def list_models(self) -> list[str]:
        return ["mock-model"]

    async def close(self) -> None:
        return None


@pytest.fixture
async def test_container(tmp_path: Path):
    db_file = tmp_path / "test.db"
    ws = tmp_path / "workspace"
    ws.mkdir()

    settings = Settings(base_dir=tmp_path)
    settings.app.workspace = str(ws)
    settings.storage.memory_backend = "sqlite"
    settings.storage.cache_backend = "memory"
    settings.storage.sqlite_path = str(db_file)

    mem_repo = SQLiteMemoryRepository(f"sqlite+aiosqlite:///{db_file}")
    await mem_repo.init()
    cache_repo = InMemoryCacheRepository()
    audit_repo = DatabaseAuditRepository(mem_repo.session_factory, enabled=True)
    repos = RepositoryBundle(memory=mem_repo, cache=cache_repo, vector=None, audit=audit_repo)

    providers = ProviderRegistry(settings)
    mock_provider = MockLLMProvider()
    providers.providers["ollama"] = mock_provider  # type: ignore[assignment]

    mcp = MCPClientManager(settings.mcp)
    memory = MemoryService(mem_repo, settings, providers=providers)
    guardrails = GuardrailsEngine(settings)
    router = ModelRouter(settings, providers)
    tools = ToolRegistry(workspace=ws, memory=memory, mcp_manager=mcp)
    agent = AgentOrchestrator(
        settings=settings,
        router=router,
        memory=memory,
        cache=cache_repo,
        audit=audit_repo,
        guardrails=guardrails,
        tool_registry=tools,
    )
    lifecycle = LifecycleManager()
    lifecycle.register_probe("memory_db", mem_repo.ping)
    lifecycle.register_probe("cache", cache_repo.ping)
    lifecycle.register_shutdown("tools", tools.close)
    lifecycle.register_shutdown("cache", cache_repo.close)
    lifecycle.register_shutdown("memory_db", mem_repo.close)

    container = AppContainer(
        settings=settings,
        repos=repos,
        providers=providers,
        mcp=mcp,
        tools=tools,
        memory=memory,
        router=router,
        guardrails=guardrails,
        agent=agent,
        lifecycle=lifecycle,
    )
    yield container, mock_provider
    await container.close()


__all__ = ["MockLLMProvider", "ToolCallRequest"]
