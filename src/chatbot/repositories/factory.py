"""Repository factory wiring production backends with explicit dev-only local fallback."""

from __future__ import annotations

from dataclasses import dataclass

from chatbot.config import Settings
from chatbot.repositories.audit import DatabaseAuditRepository
from chatbot.repositories.base import CacheRepository, MemoryRepository, VectorRepository
from chatbot.repositories.pgvector_store import PgVectorRepository
from chatbot.repositories.qdrant_vector import QdrantVectorRepository
from chatbot.repositories.redis_cache import InMemoryCacheRepository, RedisCacheRepository
from chatbot.repositories.sqlalchemy_memory import (
    PostgresMemoryRepository,
    SQLAlchemyMemoryRepository,
    SQLiteMemoryRepository,
)
from chatbot.utils.logging import get_logger

log = get_logger(__name__)


@dataclass
class RepositoryBundle:
    memory: MemoryRepository
    cache: CacheRepository
    vector: VectorRepository | None
    audit: DatabaseAuditRepository


async def build_repositories(settings: Settings) -> RepositoryBundle:
    """Initializes configured production backends; fails fast in production."""
    allow_dev_fallback = (
        not settings.is_production and settings.storage.auto_fallback_local_in_dev
    )

    # 1. Memory / Session Repository
    mem_repo: SQLAlchemyMemoryRepository
    if settings.storage.memory_backend == "postgres":
        candidate = PostgresMemoryRepository(settings.env.database_url)
        if await candidate.ping():
            await candidate.init()
            mem_repo = candidate
            log.info("repository.memory_ready", backend="postgres")
        elif allow_dev_fallback:
            await candidate.close()
            sqlite_url = f"sqlite+aiosqlite:///{settings.storage.sqlite_path}"
            mem_repo = SQLiteMemoryRepository(sqlite_url)
            await mem_repo.init()
            log.warning(
                "repository.memory_dev_fallback",
                backend="sqlite",
                reason="postgres_unreachable",
            )
        else:
            await candidate.close()
            raise RuntimeError("PostgreSQL is unreachable and fallback is disabled in production.")
    else:
        sqlite_url = f"sqlite+aiosqlite:///{settings.storage.sqlite_path}"
        mem_repo = SQLiteMemoryRepository(sqlite_url)
        await mem_repo.init()
        log.info("repository.memory_ready", backend="sqlite")

    # 2. Cache & Rate-Limit Repository
    cache_repo: CacheRepository
    if settings.storage.cache_backend == "redis":
        redis_candidate = RedisCacheRepository(settings.env.redis_url)
        if await redis_candidate.ping():
            cache_repo = redis_candidate
            log.info("repository.cache_ready", backend="redis")
        elif allow_dev_fallback:
            await redis_candidate.close()
            cache_repo = InMemoryCacheRepository()
            log.warning(
                "repository.cache_dev_fallback",
                backend="memory",
                reason="redis_unreachable",
            )
        else:
            await redis_candidate.close()
            raise RuntimeError("Redis is unreachable and fallback is disabled in production.")
    else:
        cache_repo = InMemoryCacheRepository()
        log.info("repository.cache_ready", backend="memory")

    # 3. Vector Repository (Production only: Qdrant or pgvector — no in-memory BM25)
    vector_repo: VectorRepository | None = None
    if settings.rag.enabled:
        if settings.storage.vector_backend == "pgvector":
            pg_vec = PgVectorRepository(settings.env.database_url)
            if await pg_vec.ping():
                await pg_vec.init(settings.rag.embedding_dim)
                vector_repo = pg_vec
                log.info("repository.vector_ready", backend="pgvector")
            elif not allow_dev_fallback:
                raise RuntimeError("pgvector backend is unreachable.")
        else:
            q_key = (
                settings.env.qdrant_api_key.get_secret_value()
                if settings.env.qdrant_api_key
                else None
            )
            q_vec = QdrantVectorRepository(
                url=settings.env.qdrant_url,
                collection_name=settings.rag.collection_name,
                api_key=q_key,
            )
            if await q_vec.ping():
                await q_vec.init(settings.rag.embedding_dim)
                vector_repo = q_vec
                log.info("repository.vector_ready", backend="qdrant")
            elif allow_dev_fallback:
                await q_vec.close()
                log.warning("repository.vector_unavailable_in_dev", backend="qdrant")
            else:
                await q_vec.close()
                raise RuntimeError("Qdrant is unreachable and fallback is disabled in production.")

    audit_repo = DatabaseAuditRepository(
        mem_repo.session_factory, enabled=settings.observability.audit_log_enabled
    )
    return RepositoryBundle(
        memory=mem_repo,
        cache=cache_repo,
        vector=vector_repo,
        audit=audit_repo,
    )
