"""MCP sandboxing: tool allowlists, payload truncation, timeouts, and concurrency caps."""

from __future__ import annotations

import asyncio

from chatbot.config import MCPConfig, MCPServerConfig


class MCPSandbox:
    """Enforces resource and security boundaries on external MCP servers."""

    def __init__(self, config: MCPConfig) -> None:
        self.config = config
        self.semaphore = asyncio.Semaphore(max(1, config.max_concurrent_calls))

    def is_tool_allowed(self, server_cfg: MCPServerConfig, tool_name: str) -> bool:
        if server_cfg.allowed_tools is None:
            return True
        return tool_name in server_cfg.allowed_tools

    def effective_timeout(self, server_cfg: MCPServerConfig) -> float:
        return server_cfg.timeout_sec or self.config.default_timeout_sec

    def clamp_payload(self, text: str) -> str:
        raw = text.encode("utf-8", errors="replace")
        if len(raw) <= self.config.max_payload_bytes:
            return text
        truncated = raw[: self.config.max_payload_bytes].decode("utf-8", errors="ignore")
        return truncated + "\n...[MCP payload truncated by security cap]"
