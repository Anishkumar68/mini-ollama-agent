"""Incremental document ingestion pipeline into Qdrant / pgvector."""

from __future__ import annotations

from pathlib import Path

from chatbot.config import Settings
from chatbot.models.base import EmbeddingProvider
from chatbot.pipelines.chunker import chunk_text
from chatbot.repositories.base import DocumentChunk, VectorRepository

_SUPPORTED_EXTS = {".md", ".txt", ".py", ".yaml", ".yml", ".json", ".csv", ".rst"}


async def ingest_directory(
    directory: Path,
    tenant_id: str,
    embedder: EmbeddingProvider,
    vector_repo: VectorRepository,
    settings: Settings,
) -> dict[str, int]:
    """Ingests all supported text/doc files under `directory` into the vector repository."""
    if not directory.exists():
        return {"files": 0, "chunks": 0}

    files_count = 0
    chunks_count = 0

    for path in sorted(directory.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in _SUPPORTED_EXTS:
            continue
        rel = str(path.relative_to(directory))
        raw_text = path.read_text(encoding="utf-8", errors="replace")
        pieces = chunk_text(
            raw_text,
            chunk_size_chars=settings.rag.chunk_size_chars,
            overlap_chars=settings.rag.chunk_overlap_chars,
        )
        if not pieces:
            continue

        embeddings = await embedder.embed([p.content for p in pieces])
        doc_chunks = [
            DocumentChunk(
                id=f"{rel}#{p.chunk_index}",
                source_id=rel,
                content=p.content,
                embedding=vec,
                chunk_index=p.chunk_index,
                content_hash=p.content_hash,
                metadata={"filename": rel, "ext": path.suffix.lower()},
            )
            for p, vec in zip(pieces, embeddings, strict=True)
        ]
        await vector_repo.delete_by_source(tenant_id, rel)
        await vector_repo.upsert(tenant_id, doc_chunks)
        files_count += 1
        chunks_count += len(doc_chunks)

    return {"files": files_count, "chunks": chunks_count}
