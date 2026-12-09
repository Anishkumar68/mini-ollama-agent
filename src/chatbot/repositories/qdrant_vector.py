"""Production Qdrant hybrid (dense + sparse keyword) vector repository."""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from typing import Any

from qdrant_client import AsyncQdrantClient, models

from chatbot.repositories.base import DocumentChunk, SearchHit


def _sparse_text_vector(text_val: str) -> models.SparseVector:
    """Deterministic hashed term-frequency sparse vector for Qdrant hybrid search (no in-memory BM25)."""
    tokens = re.findall(r"[a-z0-9_]{2,}", text_val.lower())
    if not tokens:
        return models.SparseVector(indices=[], values=[])
    counts = Counter(tokens)
    hashed: dict[int, float] = {}
    for tok, cnt in counts.items():
        idx = int.from_bytes(hashlib.blake2b(tok.encode("utf-8"), digest_size=4).digest(), "big")
        hashed[idx] = hashed.get(idx, 0.0) + float(cnt)
    sorted_items = sorted(hashed.items())
    return models.SparseVector(
        indices=[i for i, _ in sorted_items],
        values=[v for _, v in sorted_items],
    )


class QdrantVectorRepository:
    """Multi-tenant Qdrant vector repository using native dense + sparse RRF hybrid search."""

    def __init__(
        self,
        url: str,
        collection_name: str = "chatbot_knowledge",
        api_key: str | None = None,
    ) -> None:
        self.url = url
        self.collection_name = collection_name
        self.client = AsyncQdrantClient(url=url, api_key=api_key, timeout=10)

    async def init(self, vector_dim: int) -> None:
        exists = await self.client.collection_exists(self.collection_name)
        if not exists:
            await self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config={
                    "dense": models.VectorParams(size=vector_dim, distance=models.Distance.COSINE)
                },
                sparse_vectors_config={
                    "sparse": models.SparseVectorParams(
                        modifier=models.Modifier.IDF,
                    )
                },
            )
            await self.client.create_payload_index(
                collection_name=self.collection_name,
                field_name="tenant_id",
                field_schema=models.PayloadSchemaType.KEYWORD,
            )
            await self.client.create_payload_index(
                collection_name=self.collection_name,
                field_name="source_id",
                field_schema=models.PayloadSchemaType.KEYWORD,
            )

    async def ping(self) -> bool:
        try:
            await self.client.get_collections()
            return True
        except Exception:
            return False

    async def close(self) -> None:
        await self.client.close()

    async def upsert(self, tenant_id: str, chunks: list[DocumentChunk]) -> int:
        if not chunks:
            return 0
        points: list[models.PointStruct] = []
        for ch in chunks:
            point_uuid = hashlib.md5(f"{tenant_id}:{ch.id}".encode()).hexdigest()
            points.append(
                models.PointStruct(
                    id=point_uuid,
                    vector={
                        "dense": ch.embedding,
                        "sparse": _sparse_text_vector(ch.content),
                    },
                    payload={
                        "tenant_id": tenant_id,
                        "chunk_id": ch.id,
                        "source_id": ch.source_id,
                        "chunk_index": ch.chunk_index,
                        "content_hash": ch.content_hash,
                        "content": ch.content,
                        "metadata": ch.metadata,
                    },
                )
            )
        await self.client.upsert(collection_name=self.collection_name, points=points, wait=True)
        return len(points)

    async def search(
        self,
        tenant_id: str,
        query_text: str,
        query_vector: list[float],
        top_k: int = 5,
    ) -> list[SearchHit]:
        tenant_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="tenant_id",
                    match=models.MatchValue(value=tenant_id),
                )
            ]
        )
        sparse_q = _sparse_text_vector(query_text)

        if sparse_q.indices:
            res = await self.client.query_points(
                collection_name=self.collection_name,
                prefetch=[
                    models.Prefetch(query=query_vector, using="dense", limit=top_k * 3, filter=tenant_filter),
                    models.Prefetch(query=sparse_q, using="sparse", limit=top_k * 3, filter=tenant_filter),
                ],
                query=models.FusionQuery(fusion=models.Fusion.RRF),
                limit=top_k,
                with_payload=True,
            )
        else:
            res = await self.client.query_points(
                collection_name=self.collection_name,
                query=query_vector,
                using="dense",
                query_filter=tenant_filter,
                limit=top_k,
                with_payload=True,
            )

        hits: list[SearchHit] = []
        for pt in res.points:
            payload: dict[str, Any] = pt.payload or {}
            hits.append(
                SearchHit(
                    id=str(payload.get("chunk_id", pt.id)),
                    source_id=str(payload.get("source_id", "")),
                    content=str(payload.get("content", "")),
                    score=float(pt.score or 0.0),
                    metadata=dict(payload.get("metadata") or {}),
                )
            )
        return hits

    async def delete_by_source(self, tenant_id: str, source_id: str) -> None:
        await self.client.delete(
            collection_name=self.collection_name,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="tenant_id", match=models.MatchValue(value=tenant_id)
                        ),
                        models.FieldCondition(
                            key="source_id", match=models.MatchValue(value=source_id)
                        ),
                    ]
                )
            ),
            wait=True,
        )
