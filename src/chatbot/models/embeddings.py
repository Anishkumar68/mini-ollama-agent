"""Batched async embedding providers (TEI, OpenAI, Ollama, and isolated ONNX fastembed)."""

from __future__ import annotations

import asyncio
from typing import Any

import httpx
from openai import AsyncOpenAI

from chatbot.config import Settings


class OllamaEmbeddingProvider:
    def __init__(self, base_url: str, model: str = "nomic-embed-text") -> None:
        self.model = model
        self.client = httpx.AsyncClient(
            base_url=base_url.rstrip("/"),
            timeout=30.0,
            limits=httpx.Limits(max_connections=20, max_keepalive_connections=10),
        )

    async def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        resp = await self.client.post("/api/embed", json={"model": self.model, "input": texts})
        resp.raise_for_status()
        data = resp.json()
        return [list(map(float, vec)) for vec in data.get("embeddings", [])]

    async def close(self) -> None:
        await self.client.aclose()


class OpenAIEmbeddingProvider:
    def __init__(self, api_key: str, base_url: str, model: str = "text-embedding-3-small") -> None:
        self.model = model
        self.client = AsyncOpenAI(api_key=api_key, base_url=base_url, timeout=30.0)

    async def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        resp = await self.client.embeddings.create(model=self.model, input=texts)
        return [list(map(float, item.embedding)) for item in resp.data]

    async def close(self) -> None:
        await self.client.close()


class TEIEmbeddingProvider:
    """Dedicated HuggingFace Text Embeddings Inference (TEI) HTTP service client."""

    def __init__(self, base_url: str, api_key: str | None = None) -> None:
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self.client = httpx.AsyncClient(
            base_url=base_url.rstrip("/"),
            headers=headers,
            timeout=30.0,
            limits=httpx.Limits(max_connections=30, max_keepalive_connections=15),
        )

    async def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        resp = await self.client.post("/embed", json={"inputs": texts})
        resp.raise_for_status()
        return [list(map(float, v)) for v in resp.json()]

    async def close(self) -> None:
        await self.client.aclose()


class FastEmbedProvider:
    """Isolated ONNX fastembed provider run off the event loop via thread executor."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5") -> None:
        from fastembed import TextEmbedding  # optional extra

        self._embedder: Any = TextEmbedding(model_name=model_name)

    async def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []

        def _run() -> list[list[float]]:
            return [vec.tolist() for vec in self._embedder.embed(texts)]

        return await asyncio.to_thread(_run)

    async def close(self) -> None:
        return None


def build_embedding_provider(settings: Settings) -> Any:
    """Builds the configured embedding service."""
    provider = settings.rag.embedding_provider
    if provider == "openai":
        key = settings.env.openai_api_key.get_secret_value() if settings.env.openai_api_key else ""
        return OpenAIEmbeddingProvider(
            api_key=key,
            base_url=settings.env.openai_base_url,
            model=settings.rag.embedding_model,
        )
    if provider == "tei":
        url = settings.env.embedding_api_url or "http://localhost:8080"
        tei_key = (
            settings.env.embedding_api_key.get_secret_value()
            if settings.env.embedding_api_key
            else None
        )
        return TEIEmbeddingProvider(base_url=url, api_key=tei_key)
    if provider == "fastembed":
        return FastEmbedProvider(model_name=settings.rag.embedding_model)
    return OllamaEmbeddingProvider(
        base_url=settings.env.ollama_base_url,
        model=settings.rag.embedding_model,
    )
