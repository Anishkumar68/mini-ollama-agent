"""Immutable audit trail repository writing to DB + structured logs."""

from __future__ import annotations

import datetime as dt

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from chatbot.repositories.base import AuditRecord
from chatbot.repositories.orm import AuditLogORM
from chatbot.utils.logging import get_logger

log = get_logger("audit")


class DatabaseAuditRepository:
    """Persists security, tool, MCP, and billing audit events."""

    def __init__(self, session_factory: async_sessionmaker[AsyncSession], enabled: bool = True) -> None:
        self.session_factory = session_factory
        self.enabled = enabled

    async def record(self, event: AuditRecord) -> None:
        if not self.enabled:
            return
        log.info(
            "audit_event",
            event_type=event.event_type,
            resource=event.resource,
            status=event.status,
            cost_usd=event.cost_usd,
            tenant_id=event.tenant_id,
            user_id=event.user_id,
        )
        try:
            async with self.session_factory() as db:
                db.add(
                    AuditLogORM(
                        tenant_id=event.tenant_id,
                        user_id=event.user_id,
                        trace_id=event.trace_id,
                        event_type=event.event_type,
                        resource=event.resource,
                        status=event.status,
                        cost_usd=event.cost_usd,
                        details=event.details,
                        created_at=dt.datetime.now(dt.UTC),
                    )
                )
                await db.commit()
        except Exception as exc:
            log.warning("audit_persist_failed", error=str(exc))
