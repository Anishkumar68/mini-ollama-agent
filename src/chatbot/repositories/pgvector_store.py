"""PostgreSQL pgvector + tsvector Full-Text hybrid vector repository (no in-memory BM25)."""

from __future__ import annotations

import json
from typing import Any

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

from chatbot.repositories.base import DocumentChunk, SearchHit


class PgVectorRepository:
    """Tenant-isolated PostgreSQL pgvector + native tsvector RRF hybrid search."""

    def __init__(self, database_url: str, table_name: str = "rag_chunks") -> None:
        self.database_url = database_url
        self.table_name = table_name
        self.engine: AsyncEngine = create_async_engine(
            database_url, pool_size=10, max_overflow=10, pool_pre_ping=True
        )

    async def init(self, vector_dim: int) -> None:
        async with self.engine.begin() as conn:
            await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
            await conn.execute(
                text(
                    f"""
                    CREATE TABLE IF NOT EXISTS {self.table_name} (
                        id TEXT PRIMARY KEY,
                        tenant_id VARCHAR(64) NOT NULL,
                        source_id TEXT NOT NULL,
                        chunk_index INTEGER NOT NULL DEFAULT 0,
                        content_hash VARCHAR(64) NOT NULL DEFAULT '',
                        content TEXT NOT NULL,
                        metadata JSONB NOT NULL DEFAULT '{{}}'::jsonb,
                        embedding vector({int(vector_dim)}) NOT NULL,
                        fts tsvector GENERATED ALWAYS AS (to_tsvector('english', content)) STORED
                    )
                    """
                )
            )
            await conn.execute(
                text(
                    f"CREATE INDEX IF NOT EXISTS ix_{self.table_name}_tenant ON {self.table_name} (tenant_id, source_id)"
                )
            )
            await conn.execute(
                text(
                    f"CREATE INDEX IF NOT EXISTS ix_{self.table_name}_fts ON {self.table_name} USING GIN (fts)"
                )
            )
            await conn.execute(
                text(
                    f"CREATE INDEX IF NOT EXISTS ix_{self.table_name}_vec ON {self.table_name} USING hnsw (embedding vector_cosine_ops)"
                )
            )

    async def ping(self) -> bool:
        try:
            async with self.engine.connect() as conn:
                await conn.execute(text("SELECT 1"))
            return True
        except Exception:
            return False

    async def close(self) -> None:
        await self.engine.dispose()

    async def upsert(self, tenant_id: str, chunks: list[DocumentChunk]) -> int:
        if not chunks:
            return 0
        async with self.engine.begin() as conn:
            for ch in chunks:
                vec_str = "[" + ",".join(f"{x:.8f}" for x in ch.embedding) + "]"
                await conn.execute(
                    text(
                        f"""
                        INSERT INTO {self.table_name}
                            (id, tenant_id, source_id, chunk_index, content_hash, content, metadata, embedding)
                        VALUES
                            (:id, :tenant_id, :source_id, :chunk_index, :content_hash, :content, CAST(:metadata AS jsonb), CAST(:embedding AS vector))
                        ON CONFLICT (id) DO UPDATE SET
                            content = EXCLUDED.content,
                            content_hash = EXCLUDED.content_hash,
                            metadata = EXCLUDED.metadata,
                            embedding = EXCLUDED.embedding
                        """
                    ),
                    {
                        "id": f"{tenant_id}:{ch.id}",
                        "tenant_id": tenant_id,
                        "source_id": ch.source_id,
                        "chunk_index": ch.chunk_index,
                        "content_hash": ch.content_hash,
                        "content": ch.content,
                        "metadata": json.dumps(ch.metadata),
                        "embedding": vec_str,
                    },
                )
        return len(chunks)

    async def search(
        self,
        tenant_id: str,
        query_text: str,
        query_vector: list[float],
        top_k: int = 5,
    ) -> list[SearchHit]:
        vec_str = "[" + ",".join(f"{x:.8f}" for x in query_vector) + "]"
        sql = text(
            f"""
            WITH dense AS (
                SELECT id, source_id, content, metadata,
                       ROW_NUMBER() OVER (ORDER BY embedding <=> CAST(:qvec AS vector)) AS rank_d
                FROM {self.table_name}
                WHERE tenant_id = :tenant_id
                ORDER BY embedding <=> CAST(:qvec AS vector)
                LIMIT :cand_limit
            ),
            sparse AS (
                SELECT id, source_id, content, metadata,
                       ROW_NUMBER() OVER (ORDER BY ts_rank_cd(fts, plainto_tsquery('english', :qtext)) DESC) AS rank_s
                FROM {self.table_name}
                WHERE tenant_id = :tenant_id
                  AND fts @@ plainto_tsquery('english', :qtext)
                LIMIT :cand_limit
            )
            SELECT COALESCE(d.id, s.id) AS id,
                   COALESCE(d.source_id, s.source_id) AS source_id,
                   COALESCE(d.content, s.content) AS content,
                   COALESCE(d.metadata, s.metadata) AS metadata,
                   (COALESCE(1.0 / (60 + d.rank_d), 0.0) + COALESCE(1.0 / (60 + s.rank_s), 0.0)) AS rrf_score
            FROM dense d
            FULL OUTER JOIN sparse s ON d.id = s.id
            ORDER BY rrf_score DESC
            LIMIT :top_k
            """
        )
        async with self.engine.connect() as conn:
            rows = (
                await conn.execute(
                    sql,
                    {
                        "tenant_id": tenant_id,
                        "qvec": vec_str,
                        "qtext": query_text,
                        "cand_limit": top_k * 4,
                        "top_k": top_k,
                    },
                )
            ).mappings()

            hits: list[SearchHit] = []
            for row in rows:
                meta: Any = row["metadata"]
                if isinstance(meta, str):
                    meta = json.loads(meta)
                hits.append(
                    SearchHit(
                        id=str(row["id"]),
                        source_id=str(row["source_id"]),
                        content=str(row["content"]),
                        score=float(row["rrf_score"]),
                        metadata=dict(meta or {}),
                    )
                )
            return hits

    async def delete_by_source(self, tenant_id: str, source_id: str) -> None:
        async with self.engine.begin() as conn:
            await conn.execute(
                text(
                    f"DELETE FROM {self.table_name} WHERE tenant_id = :tenant_id AND source_id = :source_id"
                ),
                {"tenant_id": tenant_id, "source_id": source_id},
            )
