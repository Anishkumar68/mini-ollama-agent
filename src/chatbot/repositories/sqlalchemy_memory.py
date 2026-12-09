"""Async SQLAlchemy Memory & Session Repository (PostgreSQL primary, SQLite dev fallback)."""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Any

from sqlalchemy import delete, event, func, select, text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from chatbot.repositories.base import FactRecord, MessageRecord, SessionRecord
from chatbot.repositories.orm import Base, ChatMessageORM, ChatSessionORM, MemoryFactORM


def estimate_tokens(text_val: str) -> int:
    """Fast heuristic token estimator (~4 chars per token)."""
    return max(1, (len(text_val) + 3) // 4) if text_val else 0


class SQLAlchemyMemoryRepository:
    """Multi-tenant async session, message, and long-term fact repository."""

    def __init__(self, database_url: str, echo: bool = False) -> None:
        self.database_url = database_url
        self.is_sqlite = database_url.startswith("sqlite")

        engine_kwargs: dict[str, Any] = {"echo": echo, "pool_pre_ping": True}
        if not self.is_sqlite:
            engine_kwargs.update({"pool_size": 10, "max_overflow": 20, "pool_recycle": 1800})
        else:
            # Ensure parent directory exists for SQLite file
            if ":///" in database_url and ":memory:" not in database_url:
                db_path = Path(database_url.split(":///", 1)[1])
                db_path.parent.mkdir(parents=True, exist_ok=True)

        self.engine: AsyncEngine = create_async_engine(database_url, **engine_kwargs)

        if self.is_sqlite:
            @event.listens_for(self.engine.sync_engine, "connect")
            def _set_sqlite_pragma(dbapi_conn: Any, _: Any) -> None:
                cursor = dbapi_conn.cursor()
                cursor.execute("PRAGMA journal_mode=WAL")
                cursor.execute("PRAGMA foreign_keys=ON")
                cursor.execute("PRAGMA synchronous=NORMAL")
                cursor.close()

        self.session_factory = async_sessionmaker(
            self.engine, expire_on_commit=False, class_=AsyncSession
        )

    async def init(self) -> None:
        async with self.engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)

    async def close(self) -> None:
        await self.engine.dispose()

    async def ping(self) -> bool:
        try:
            async with self.engine.connect() as conn:
                await conn.execute(text("SELECT 1"))
            return True
        except Exception:
            return False

    async def get_or_create_session(
        self, tenant_id: str, user_id: str, session_id: str, model: str = ""
    ) -> SessionRecord:
        async with self.session_factory() as db:
            row = await db.get(ChatSessionORM, session_id)
            if row is not None:
                if row.tenant_id != tenant_id:
                    raise PermissionError("Session belongs to a different tenant.")
                count_res = await db.execute(
                    select(func.count(ChatMessageORM.id)).where(
                        ChatMessageORM.session_id == session_id
                    )
                )
                msg_count = int(count_res.scalar() or 0)
                return SessionRecord(
                    id=row.id,
                    tenant_id=row.tenant_id,
                    user_id=row.user_id,
                    title=row.title,
                    summary=row.summary,
                    model=row.model,
                    meta=dict(row.meta or {}),
                    message_count=msg_count,
                    updated_at=row.updated_at,
                )

            now = dt.datetime.now(dt.UTC)
            row = ChatSessionORM(
                id=session_id,
                tenant_id=tenant_id,
                user_id=user_id,
                title="New Conversation",
                summary="",
                model=model,
                meta={},
                created_at=now,
                updated_at=now,
            )
            db.add(row)
            await db.commit()
            return SessionRecord(
                id=row.id,
                tenant_id=row.tenant_id,
                user_id=row.user_id,
                title=row.title,
                summary=row.summary,
                model=row.model,
                meta={},
                message_count=0,
                updated_at=row.updated_at,
            )

    async def list_sessions(
        self, tenant_id: str, user_id: str | None = None, limit: int = 50
    ) -> list[SessionRecord]:
        async with self.session_factory() as db:
            stmt = (
                select(
                    ChatSessionORM,
                    func.count(ChatMessageORM.id).label("msg_count"),
                )
                .outerjoin(ChatMessageORM, ChatSessionORM.id == ChatMessageORM.session_id)
                .where(ChatSessionORM.tenant_id == tenant_id)
            )
            if user_id:
                stmt = stmt.where(ChatSessionORM.user_id == user_id)
            stmt = (
                stmt.group_by(ChatSessionORM.id)
                .order_by(ChatSessionORM.updated_at.desc())
                .limit(limit)
            )
            rows = (await db.execute(stmt)).all()
            return [
                SessionRecord(
                    id=sess.id,
                    tenant_id=sess.tenant_id,
                    user_id=sess.user_id,
                    title=sess.title,
                    summary=sess.summary,
                    model=sess.model,
                    meta=dict(sess.meta or {}),
                    message_count=int(cnt or 0),
                    updated_at=sess.updated_at,
                )
                for sess, cnt in rows
            ]

    async def delete_session(self, tenant_id: str, session_id: str) -> bool:
        async with self.session_factory() as db:
            res = await db.execute(
                delete(ChatSessionORM).where(
                    ChatSessionORM.id == session_id,
                    ChatSessionORM.tenant_id == tenant_id,
                )
            )
            await db.commit()
            return (res.rowcount or 0) > 0  # type: ignore[attr-defined]

    async def append_message(
        self, tenant_id: str, session_id: str, message: MessageRecord
    ) -> MessageRecord:
        async with self.session_factory() as db:
            sess = await db.get(ChatSessionORM, session_id)
            if sess is None or sess.tenant_id != tenant_id:
                raise KeyError(f"Session '{session_id}' not found for tenant '{tenant_id}'.")

            tok = message.token_estimate or estimate_tokens(message.content)
            now = dt.datetime.now(dt.UTC)
            orm_msg = ChatMessageORM(
                session_id=session_id,
                tenant_id=tenant_id,
                role=message.role,
                content=message.content,
                tool_name=message.tool_name,
                tool_calls=message.tool_calls,
                token_estimate=tok,
                created_at=now,
            )
            db.add(orm_msg)
            sess.updated_at = now
            if sess.title == "New Conversation" and message.role == "user" and message.content.strip():
                sess.title = message.content.strip()[:80]
            await db.commit()
            await db.refresh(orm_msg)

            return MessageRecord(
                id=orm_msg.id,
                role=orm_msg.role,
                content=orm_msg.content,
                tool_name=orm_msg.tool_name,
                tool_calls=orm_msg.tool_calls,
                token_estimate=orm_msg.token_estimate,
                created_at=orm_msg.created_at,
            )

    async def get_messages(
        self, tenant_id: str, session_id: str, limit: int = 100
    ) -> list[MessageRecord]:
        async with self.session_factory() as db:
            stmt = (
                select(ChatMessageORM)
                .where(
                    ChatMessageORM.session_id == session_id,
                    ChatMessageORM.tenant_id == tenant_id,
                )
                .order_by(ChatMessageORM.id.desc())
                .limit(limit)
            )
            rows = list((await db.execute(stmt)).scalars().all())
            rows.reverse()
            return [
                MessageRecord(
                    id=r.id,
                    role=r.role,
                    content=r.content,
                    tool_name=r.tool_name,
                    tool_calls=r.tool_calls,
                    token_estimate=r.token_estimate,
                    created_at=r.created_at,
                )
                for r in rows
            ]

    async def update_summary(
        self,
        tenant_id: str,
        session_id: str,
        summary: str,
        trim_oldest_count: int = 0,
    ) -> None:
        async with self.session_factory() as db:
            sess = await db.get(ChatSessionORM, session_id)
            if sess is None or sess.tenant_id != tenant_id:
                return
            sess.summary = summary
            sess.updated_at = dt.datetime.now(dt.UTC)

            if trim_oldest_count > 0:
                oldest_ids_stmt = (
                    select(ChatMessageORM.id)
                    .where(
                        ChatMessageORM.session_id == session_id,
                        ChatMessageORM.tenant_id == tenant_id,
                    )
                    .order_by(ChatMessageORM.id.asc())
                    .limit(trim_oldest_count)
                )
                ids = list((await db.execute(oldest_ids_stmt)).scalars().all())
                if ids:
                    await db.execute(delete(ChatMessageORM).where(ChatMessageORM.id.in_(ids)))
            await db.commit()

    async def clear_session_messages(self, tenant_id: str, session_id: str) -> None:
        async with self.session_factory() as db:
            sess = await db.get(ChatSessionORM, session_id)
            if sess is None or sess.tenant_id != tenant_id:
                return
            sess.summary = ""
            sess.updated_at = dt.datetime.now(dt.UTC)
            await db.execute(
                delete(ChatMessageORM).where(
                    ChatMessageORM.session_id == session_id,
                    ChatMessageORM.tenant_id == tenant_id,
                )
            )
            await db.commit()

    async def set_fact(
        self, tenant_id: str, user_id: str, key: str, value: str, source: str = "user"
    ) -> None:
        clean_key = key.strip()
        clean_val = value.strip()
        async with self.session_factory() as db:
            stmt = select(MemoryFactORM).where(
                MemoryFactORM.tenant_id == tenant_id,
                MemoryFactORM.user_id == user_id,
                MemoryFactORM.fact_key == clean_key,
            )
            existing = (await db.execute(stmt)).scalar_one_or_none()
            now = dt.datetime.now(dt.UTC)
            if existing is not None:
                existing.fact_value = clean_val
                existing.source = source
                existing.updated_at = now
            else:
                db.add(
                    MemoryFactORM(
                        tenant_id=tenant_id,
                        user_id=user_id,
                        fact_key=clean_key,
                        fact_value=clean_val,
                        source=source,
                        updated_at=now,
                    )
                )
            await db.commit()

    async def delete_fact(self, tenant_id: str, user_id: str, key: str) -> bool:
        async with self.session_factory() as db:
            res = await db.execute(
                delete(MemoryFactORM).where(
                    MemoryFactORM.tenant_id == tenant_id,
                    MemoryFactORM.user_id == user_id,
                    MemoryFactORM.fact_key == key.strip(),
                )
            )
            await db.commit()
            return (res.rowcount or 0) > 0  # type: ignore[attr-defined]

    async def get_facts(self, tenant_id: str, user_id: str) -> dict[str, str]:
        async with self.session_factory() as db:
            stmt = (
                select(MemoryFactORM)
                .where(
                    MemoryFactORM.tenant_id == tenant_id,
                    MemoryFactORM.user_id == user_id,
                )
                .order_by(MemoryFactORM.updated_at.desc())
            )
            rows = (await db.execute(stmt)).scalars().all()
            return {r.fact_key: r.fact_value for r in rows}

    async def search_facts(
        self, tenant_id: str, user_id: str, query: str, limit: int = 10
    ) -> list[FactRecord]:
        async with self.session_factory() as db:
            pattern = f"%{query.strip()}%"
            stmt = (
                select(MemoryFactORM)
                .where(
                    MemoryFactORM.tenant_id == tenant_id,
                    MemoryFactORM.user_id == user_id,
                    (MemoryFactORM.fact_key.ilike(pattern))
                    | (MemoryFactORM.fact_value.ilike(pattern)),
                )
                .order_by(MemoryFactORM.updated_at.desc())
                .limit(limit)
            )
            rows = (await db.execute(stmt)).scalars().all()
            return [
                FactRecord(
                    key=r.fact_key,
                    value=r.fact_value,
                    source=r.source,
                    updated_at=r.updated_at,
                )
                for r in rows
            ]


class PostgresMemoryRepository(SQLAlchemyMemoryRepository):
    """Production PostgreSQL async memory repository."""


class SQLiteMemoryRepository(SQLAlchemyMemoryRepository):
    """Single-node SQLite WAL fallback repository for local dev/testing."""
