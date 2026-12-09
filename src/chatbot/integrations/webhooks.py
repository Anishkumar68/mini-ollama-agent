"""HMAC-signed generic CRM / Order / Custom Webhook adapter."""

from __future__ import annotations

import hashlib
import hmac
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

router = APIRouter(prefix="/v1/integrations/webhooks", tags=["integrations"])


class WebhookMessage(BaseModel):
    tenant_id: str = "default"
    user_id: str = "webhook-user"
    session_id: str = "webhook-default"
    message: str


@router.post("/inbound")
async def inbound_webhook(payload: WebhookMessage, request: Request) -> dict[str, Any]:
    container = request.app.state.container
    secret = container.settings.env.webhook_signing_secret
    if secret:
        raw = await request.body()
        sig = request.headers.get("X-Webhook-Signature", "")
        expected = "sha256=" + hmac.new(
            secret.get_secret_value().encode(), raw, hashlib.sha256
        ).hexdigest()
        if not hmac.compare_digest(expected, sig):
            raise HTTPException(status_code=401, detail="Invalid webhook signature.")

    from chatbot.core.security import AuthContext

    auth = AuthContext(
        tenant_id=payload.tenant_id, user_id=payload.user_id, auth_method="webhook"
    )
    parts: list[str] = []
    meta: dict[str, Any] = {}
    async for ev in container.agent.run_stream(
        auth=auth, session_id=payload.session_id, user_prompt=payload.message
    ):
        if ev.type == "text_delta":
            parts.append(ev.content)
        elif ev.type == "done":
            meta = ev.meta

    return {"reply": "".join(parts), "meta": meta}
