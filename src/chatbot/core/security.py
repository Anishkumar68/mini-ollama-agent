"""Authentication, tenant isolation, and JWT/API-key security helpers."""

from __future__ import annotations

from dataclasses import dataclass

import jwt

from chatbot.config import Settings


@dataclass(frozen=True)
class AuthContext:
    tenant_id: str
    user_id: str
    role: str = "member"
    auth_method: str = "anonymous"


class AuthError(PermissionError):
    """Raised when authentication or tenant authorization fails."""


def authenticate_headers(
    authorization: str | None,
    api_key: str | None,
    settings: Settings,
    requested_tenant: str | None = None,
    requested_user: str | None = None,
) -> AuthContext:
    """Authenticates incoming requests using Bearer JWT or X-API-Key."""
    if not settings.security.auth_enabled:
        return AuthContext(
            tenant_id=(requested_tenant or "default").strip() or "default",
            user_id=(requested_user or "local-user").strip() or "local-user",
            role="admin",
            auth_method="dev-bypass",
        )

    # 1. API Key auth
    if api_key:
        key_map = settings.parse_api_keys()
        if api_key in key_map:
            tenant_id, role = key_map[api_key]
            return AuthContext(
                tenant_id=tenant_id,
                user_id=requested_user or f"apikey:{tenant_id}",
                role=role,
                auth_method="api_key",
            )
        raise AuthError("Invalid API key.")

    # 2. Bearer JWT auth
    if authorization and authorization.lower().startswith("bearer "):
        token = authorization[7:].strip()
        try:
            payload = jwt.decode(
                token,
                settings.env.chatbot_jwt_secret.get_secret_value(),
                algorithms=["HS256"],
            )
            return AuthContext(
                tenant_id=str(payload.get("tenant_id", "default")),
                user_id=str(payload.get("sub", "user")),
                role=str(payload.get("role", "member")),
                auth_method="jwt",
            )
        except jwt.PyJWTError as exc:
            raise AuthError(f"Invalid Bearer token: {exc}") from exc

    raise AuthError("Authentication required: provide Authorization Bearer token or X-API-Key.")
