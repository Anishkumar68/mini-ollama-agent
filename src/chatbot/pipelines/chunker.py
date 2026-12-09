"""Structure-aware text chunker with content hashing."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass


@dataclass
class TextChunk:
    chunk_index: int
    content: str
    content_hash: str


def chunk_text(
    text: str,
    chunk_size_chars: int = 1200,
    overlap_chars: int = 180,
) -> list[TextChunk]:
    """Splits text into overlapping chunks preferring paragraph/line boundaries."""
    clean = text.strip()
    if not clean:
        return []

    chunks: list[TextChunk] = []
    start = 0
    idx = 0
    n = len(clean)

    while start < n:
        end = min(n, start + chunk_size_chars)
        if end < n:
            # Snap backward to paragraph or newline boundary if reasonably close
            nl = clean.rfind("\n\n", start + chunk_size_chars // 2, end)
            if nl == -1:
                nl = clean.rfind("\n", start + chunk_size_chars // 2, end)
            if nl != -1:
                end = nl + 1

        piece = clean[start:end].strip()
        if piece:
            digest = hashlib.sha256(piece.encode("utf-8")).hexdigest()[:16]
            chunks.append(TextChunk(chunk_index=idx, content=piece, content_hash=digest))
            idx += 1

        if end >= n:
            break
        start = max(end - overlap_chars, start + 1)

    return chunks
