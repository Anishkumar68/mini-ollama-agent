"""Tenant-isolated memory & knowledge search tools."""

from __future__ import annotations

from typing import Any

from chatbot.core.memory import MemoryService


class MemoryTools:
    def __init__(self, memory: MemoryService, retriever: Any | None = None) -> None:
        self.memory = memory
        self.retriever = retriever

    async def remember_fact(
        self, key: str, fact: str, tenant_id: str = "default", user_id: str = "local-user"
    ) -> str:
        if not key.strip() or not fact.strip():
            return "Error: Both 'key' and 'fact' are required."
        await self.memory.set_fact(tenant_id, user_id, key.strip(), fact.strip(), source="agent")
        return f"✓ Saved '{key.strip()}' to persistent memory."

    async def recall_facts(
        self, query: str = "", tenant_id: str = "default", user_id: str = "local-user"
    ) -> str:
        if query.strip():
            matches = await self.memory.search_facts(tenant_id, user_id, query.strip())
            if not matches:
                return f"No saved facts matching '{query}'."
            return "\n".join(f"• {m.key}: {m.value}" for m in matches)

        facts = await self.memory.get_facts(tenant_id, user_id)
        if not facts:
            return "No saved facts found."
        return "\n".join(f"• {k}: {v}" for k, v in facts.items())

    async def search_knowledge(
        self, query: str, top_k: int = 5, tenant_id: str = "default"
    ) -> str:
        if not self.retriever:
            return "Knowledge RAG retriever is not enabled."
        if not query.strip():
            return "Error: Query is required."
        hits = await self.retriever.retrieve(tenant_id, query.strip(), top_k=top_k)
        if not hits:
            return f"No knowledge base matches for '{query}'."
        return "\n\n".join(
            f"[{h.source_id} | score={h.score:.3f}]\n{h.content}" for h in hits
        )
