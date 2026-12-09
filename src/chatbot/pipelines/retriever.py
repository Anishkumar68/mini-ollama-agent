"""Production hybrid RAG retriever backed by Qdrant / pgvector + Redis embedding cache."""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass

from chatbot.config import Settings
from chatbot.models.base import EmbeddingProvider
from chatbot.repositories.base import CacheRepository, SearchHit, VectorRepository


@dataclass
class RetrievalTiming:
    embed_ms: float = 0.0
    retrieve_ms: float = 0.0
    cache_hit: bool = False


class HybridRetriever:
    """Queries Qdrant (dense+sparse RRF) or Postgres (pgvector+tsvector RRF) with cached query vectors."""

    def __init__(
        self,
        embedder: EmbeddingProvider,
        vector_repo: VectorRepository,
        cache: CacheRepository,
        settings: Settings,
    ) -> None:
        self.embedder = embedder
        self.vector_repo = vector_repo
        self.cache = cache
        self.settings = settings

    async def _embed_query_cached(self, query: str) -> tuple[list[float], bool]:
        cache_key = "qvec:" + hashlib.sha256(
            f"{self.settings.rag.embedding_model}:{query}".encode()
        ).hexdigest()
        if self.settings.cache.enabled:
            cached = await self.cache.get(cache_key)
            if cached:
                return list(map(float, json.loads(cached))), True

        vecs = await self.embedder.embed([query])
        vec = vecs[0] if vecs else []
        if vec and self.settings.cache.enabled:
            await self.cache.set(
                cache_key, json.dumps(vec), ttl_sec=self.settings.cache.embedding_ttl_sec
            )
        return vec, False

    async def retrieve_with_timing(
        self, tenant_id: str, query: str, top_k: int | None = None
    ) -> tuple[list[SearchHit], RetrievalTiming]:
        k = top_k or self.settings.rag.top_k
        t_emb0 = time.perf_counter()
        qvec, cache_hit = await self._embed_query_cached(query)
        embed_ms = (time.perf_counter() - t_emb0) * 1000.0
        if not qvec:
            return [], RetrievalTiming(embed_ms=round(embed_ms, 2), cache_hit=cache_hit)

        t_ret0 = time.perf_counter()
        hits = await self.vector_repo.search(
            tenant_id=tenant_id,
            query_text=query,
            query_vector=qvec,
            top_k=k,
        )
        retrieve_ms = (time.perf_counter() - t_ret0) * 1000.0
        return hits, RetrievalTiming(
            embed_ms=round(embed_ms, 2),
            retrieve_ms=round(retrieve_ms, 2),
            cache_hit=cache_hit,
        )

    async def retrieve(
        self, tenant_id: str, query: str, top_k: int | None = None
    ) -> list[SearchHit]:
        hits, _ = await self.retrieve_with_timing(tenant_id, query, top_k=top_k)
        return hits
