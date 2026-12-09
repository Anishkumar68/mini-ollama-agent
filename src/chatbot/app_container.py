"""Application dependency container wiring repositories, LLM providers, MCP, RAG, and agent."""

from __future__ import annotations

from dataclasses import dataclass

from chatbot.config import Settings, get_settings
from chatbot.core.agent import AgentOrchestrator
from chatbot.core.guardrails import GuardrailsEngine
from chatbot.core.memory import MemoryService
from chatbot.core.router import ModelRouter
from chatbot.mcp.client import MCPClientManager
from chatbot.models.embeddings import build_embedding_provider
from chatbot.models.registry import ProviderRegistry
from chatbot.pipelines.retriever import HybridRetriever
from chatbot.repositories import RepositoryBundle, build_repositories
from chatbot.tools.registry import ToolRegistry
from chatbot.utils.lifecycle import LifecycleManager
from chatbot.utils.logging import configure_logging


@dataclass
class AppContainer:
    settings: Settings
    repos: RepositoryBundle
    providers: ProviderRegistry
    mcp: MCPClientManager
    tools: ToolRegistry
    memory: MemoryService
    router: ModelRouter
    guardrails: GuardrailsEngine
    agent: AgentOrchestrator
    lifecycle: LifecycleManager
    embedder: object | None = None
    retriever: HybridRetriever | None = None

    async def close(self) -> None:
        await self.lifecycle.shutdown()


async def create_container(
    settings: Settings | None = None,
    connect_mcp: bool = True,
) -> AppContainer:
    cfg = settings or get_settings()
    configure_logging(cfg.observability.log_level, cfg.observability.log_format)

    lifecycle = LifecycleManager()
    repos = await build_repositories(cfg)
    providers = ProviderRegistry(cfg)
    mcp = MCPClientManager(cfg.mcp)
    if connect_mcp:
        await mcp.connect_configured()

    embedder = None
    retriever = None
    if cfg.rag.enabled and repos.vector is not None:
        embedder = build_embedding_provider(cfg)
        retriever = HybridRetriever(
            embedder=embedder,
            vector_repo=repos.vector,
            cache=repos.cache,
            settings=cfg,
        )

    memory = MemoryService(repos.memory, cfg, providers=providers)
    guardrails = GuardrailsEngine(cfg)
    router = ModelRouter(cfg, providers)
    tools = ToolRegistry(
        workspace=cfg.workspace_path,
        memory=memory,
        retriever=retriever,
        mcp_manager=mcp,
    )
    agent = AgentOrchestrator(
        settings=cfg,
        router=router,
        memory=memory,
        cache=repos.cache,
        audit=repos.audit,
        guardrails=guardrails,
        tool_registry=tools,
        retriever=retriever,
    )

    # Register health probes and graceful shutdown hooks
    lifecycle.register_probe("memory_db", repos.memory.ping)
    lifecycle.register_probe("cache", repos.cache.ping)
    if repos.vector is not None:
        lifecycle.register_probe("vector_db", repos.vector.ping)

    lifecycle.register_shutdown("mcp", mcp.close)
    lifecycle.register_shutdown("tools", tools.close)
    lifecycle.register_shutdown("providers", providers.close)
    if embedder is not None and hasattr(embedder, "close"):
        lifecycle.register_shutdown("embedder", embedder.close)
    if repos.vector is not None:
        lifecycle.register_shutdown("vector_db", repos.vector.close)
    lifecycle.register_shutdown("cache", repos.cache.close)
    lifecycle.register_shutdown("memory_db", repos.memory.close)

    return AppContainer(
        settings=cfg,
        repos=repos,
        providers=providers,
        mcp=mcp,
        tools=tools,
        memory=memory,
        router=router,
        guardrails=guardrails,
        agent=agent,
        lifecycle=lifecycle,
        embedder=embedder,
        retriever=retriever,
    )
