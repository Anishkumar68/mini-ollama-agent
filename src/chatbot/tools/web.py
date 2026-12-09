"""SSRF-protected async HTTP web fetch tool with pooled client."""

from __future__ import annotations

import ipaddress
import re
import socket
from urllib.parse import urlparse

import httpx


def _is_forbidden_ip(ip_str: str) -> bool:
    ip = ipaddress.ip_address(ip_str)
    return (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    )


def validate_public_url(url: str) -> str:
    parsed = urlparse(url.strip())
    if parsed.scheme not in ("http", "https"):
        raise ValueError("Only http:// and https:// URLs are allowed.")
    host = parsed.hostname
    if not host:
        raise ValueError("URL missing hostname.")
    if host.lower() in ("localhost", "metadata.google.internal"):
        raise PermissionError("Blocked internal/metadata host.")

    # Resolve DNS and block private/loopback/link-local/metadata IPs
    infos = socket.getaddrinfo(host, None)
    for info in infos:
        addr = str(info[4][0])
        if _is_forbidden_ip(addr):
            raise PermissionError(f"SSRF protection blocked non-public address ({addr}).")
    return url.strip()


class WebFetchTool:
    def __init__(self, max_chars: int = 6000) -> None:
        self.max_chars = max_chars
        self.client = httpx.AsyncClient(
            timeout=httpx.Timeout(15.0, connect=5.0),
            follow_redirects=False,
            headers={"User-Agent": "GenAIChatbot/0.2 (+https://github.com)"},
        )

    async def web_fetch(self, url: str) -> str:
        try:
            safe_url = validate_public_url(url)
            resp = await self.client.get(safe_url)
            resp.raise_for_status()
            ctype = resp.headers.get("content-type", "")
            body = resp.text
            if "html" in ctype.lower():
                body = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", body, flags=re.DOTALL | re.I)
                body = re.sub(r"<[^>]+>", " ", body)
                body = re.sub(r"\s+", " ", body).strip()
            return body[: self.max_chars]
        except Exception as exc:
            return f"Error fetching URL: {exc}"

    async def close(self) -> None:
        await self.client.aclose()
