"""Verified Slack Events API webhook adapter."""

from __future__ import annotations

import hashlib
import hmac
import time
from typing import Any

from fastapi import APIRouter, HTTPException, Request

router = APIRouter(prefix="/v1/integrations/slack", tags=["integrations"])


def verify_slack_signature(
    signing_secret: str, timestamp: str, body: bytes, signature: str
) -> bool:
    if not timestamp or not signature:
        return False
    try:
        if abs(time.time() - int(timestamp)) > 300:
            return False
    except ValueError:
        return False
    basestring = f"v0:{timestamp}:".encode() + body
    expected = "v0=" + hmac.new(signing_secret.encode(), basestring, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, signature)


@router.post("/events")
async def slack_events(request: Request) -> dict[str, Any]:
    container = request.app.state.container
    if not container.settings.integrations.slack.enabled:
        raise HTTPException(status_code=404, detail="Slack integration disabled.")

    secret = container.settings.env.slack_signing_secret
    raw_body = await request.body()
    if secret:
        ts = request.headers.get("X-Slack-Request-Timestamp", "")
        sig = request.headers.get("X-Slack-Signature", "")
        if not verify_slack_signature(secret.get_secret_value(), ts, raw_body, sig):
            raise HTTPException(status_code=401, detail="Invalid Slack signature.")

    payload = await request.json()
    if payload.get("type") == "url_verification":
        return {"challenge": payload.get("challenge", "")}

    event = payload.get("event") or {}
    text = (event.get("text") or "").strip()
    if not text or event.get("bot_id"):
        return {"ok": True}

    from chatbot.core.security import AuthContext

    team_id = str(payload.get("team_id", "slack"))
    channel = str(event.get("channel", "general"))
    user = str(event.get("user", "slack-user"))
    auth = AuthContext(tenant_id=f"slack:{team_id}", user_id=user, auth_method="slack")

    reply_parts: list[str] = []
    async for ev in container.agent.run_stream(
        auth=auth, session_id=f"slack:{team_id}:{channel}", user_prompt=text
    ):
        if ev.type == "text_delta":
            reply_parts.append(ev.content)

    return {"ok": True, "reply": "".join(reply_parts)}
