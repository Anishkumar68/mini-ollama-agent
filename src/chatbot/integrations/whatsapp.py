"""WhatsApp / Twilio webhook adapter with signature verification."""

from __future__ import annotations

import base64
import hashlib
import hmac
from typing import Any

from fastapi import APIRouter, HTTPException, Request

router = APIRouter(prefix="/v1/integrations/whatsapp", tags=["integrations"])


def verify_twilio_signature(auth_token: str, url: str, params: dict[str, str], sig: str) -> bool:
    if not sig:
        return False
    data = url + "".join(f"{k}{params[k]}" for k in sorted(params.keys()))
    digest = hmac.new(auth_token.encode(), data.encode(), hashlib.sha1).digest()
    expected = base64.b64encode(digest).decode()
    return hmac.compare_digest(expected, sig)


@router.post("/webhook")
async def whatsapp_webhook(request: Request) -> dict[str, Any]:
    container = request.app.state.container
    if not container.settings.integrations.whatsapp.enabled:
        raise HTTPException(status_code=404, detail="WhatsApp integration disabled.")

    form = dict(await request.form())
    token = container.settings.env.twilio_auth_token
    if token:
        sig = request.headers.get("X-Twilio-Signature", "")
        str_form = {k: str(v) for k, v in form.items()}
        if not verify_twilio_signature(token.get_secret_value(), str(request.url), str_form, sig):
            raise HTTPException(status_code=401, detail="Invalid Twilio signature.")

    body = str(form.get("Body", "")).strip()
    sender = str(form.get("From", "whatsapp-user"))
    if not body:
        return {"ok": True}

    from chatbot.core.security import AuthContext

    auth = AuthContext(tenant_id="whatsapp", user_id=sender, auth_method="whatsapp")
    reply_parts: list[str] = []
    async for ev in container.agent.run_stream(
        auth=auth, session_id=f"wa:{sender}", user_prompt=body
    ):
        if ev.type == "text_delta":
            reply_parts.append(ev.content)

    return {"ok": True, "reply": "".join(reply_parts)}
