"""Repository protocols and shared domain models for memory, cache, vectors, and audit."""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass
class MessageRecord:
    role: str
    content: str
    tool_name: str | None = None
    tool_calls: list[dict[str, Any]] | None = None
    token_estimate: int = 0
    id: int | None = None
    created_at: dt.datetime | None = None


@dataclass
class SessionRecord:
    id: str
    tenant_id: str
    user_id: str
    title: str = "New Conversation"
    summary: str = ""
    model: str = ""
    meta: dict[str, Any] = field(default_factory=dict)
    message_count: int = 0
    updated_at: dt.datetime | None = None


@dataclass
class FactRecord:
    key: str
    value: str
    source: str = "user"
    updated_at: dt.datetime | None = None


@dataclass
class DocumentChunk:
    id: str
    source_id: str
    content: str
    embedding: list[float]
    chunk_index: int = 0
    content_hash: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class SearchHit:
    id: str
    source_id: str
    content: str
    score: float
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class AuditRecord:
    tenant_id: str
    user_id: str
    trace_id: str
    event_type: str
    resource: str = ""
    status: str = "ok"
    cost_usd: float = 0.0
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class RateLimitResult:
    allowed: bool
    remaining: int
    reset_sec: int


@dataclass
class UsageSnapshot:
    tokens_used: int = 0
    cost_usd: float = 0.0


class MemoryRepository(Protocol):
    async def init(self) -> None: ...
    async def close(self) -> None: ...
    async def ping(self) -> bool: ...

    async def get_or_create_session(
        self, tenant_id: str, user_id: str, session_id: str, model: str = ""
    ) -> SessionRecord: ...

    async def list_sessions(
        self, tenant_id: str, user_id: str | None = None, limit: int = 50
    ) -> list[SessionRecord]: ...

    async def delete_session(self, tenant_id: str, session_id: str) -> bool: ...

    async def append_message(
        self, tenant_id: str, session_id: str, message: MessageRecord
    ) -> MessageRecord: ...

    async def get_messages(
        self, tenant_id: str, session_id: str, limit: int = 100
    ) -> list[MessageRecord]: ...

    async def update_summary(
        self,
        tenant_id: str,
        session_id: str,
        summary: str,
        trim_oldest_count: int = 0,
    ) -> None: ...

    async def clear_session_messages(self, tenant_id: str, session_id: str) -> None: ...

    async def set_fact(
        self, tenant_id: str, user_id: str, key: str, value: str, source: str = "user"
    ) -> None: ...

    async def delete_fact(self, tenant_id: str, user_id: str, key: str) -> bool: ...

    async def get_facts(self, tenant_id: str, user_id: str) -> dict[str, str]: ...

    async def search_facts(
        self, tenant_id: str, user_id: str, query: str, limit: int = 10
    ) -> list[FactRecord]: ...


class CacheRepository(Protocol):
    async def ping(self) -> bool: ...
    async def close(self) -> None: ...
    async def get(self, key: str) -> str | None: ...
    async def set(self, key: str, value: str, ttl_sec: int) -> None: ...
    async def delete(self, key: str) -> None: ...

    async def check_rate_limit(
        self, key: str, max_requests: int, window_sec: int = 60
    ) -> RateLimitResult: ...

    async def increment_usage(
        self, key: str, tokens: int, cost_usd: float, ttl_sec: int = 86_400
    ) -> UsageSnapshot: ...

    async def get_usage(self, key: str) -> UsageSnapshot: ...


class VectorRepository(Protocol):
    async def init(self, vector_dim: int) -> None: ...
    async def ping(self) -> bool: ...
    async def close(self) -> None: ...

    async def upsert(self, tenant_id: str, chunks: list[DocumentChunk]) -> int: ...

    async def search(
        self,
        tenant_id: str,
        query_text: str,
        query_vector: list[float],
        top_k: int = 5,
    ) -> list[SearchHit]: ...

    async def delete_by_source(self, tenant_id: str, source_id: str) -> None: ...


class AuditRepository(Protocol):
    async def record(self, event: AuditRecord) -> None: ...
