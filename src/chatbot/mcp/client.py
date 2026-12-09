"""Async MCP Client Manager supporting stdio and streamable-http transports."""

from __future__ import annotations

import asyncio
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamable_http_client

from chatbot.config import MCPConfig, MCPServerConfig
from chatbot.mcp.sandbox import MCPSandbox
from chatbot.utils.logging import get_logger

log = get_logger(__name__)


@dataclass
class MCPServerConnection:
    name: str
    config: MCPServerConfig
    session: ClientSession
    stack: AsyncExitStack
    tools: list[dict[str, Any]] = field(default_factory=list)
    status: str = "connected"


class MCPClientManager:
    """Manages lifecycle, discovery, and sandboxed execution for configured MCP servers."""

    def __init__(self, config: MCPConfig) -> None:
        self.config = config
        self.sandbox = MCPSandbox(config)
        self.connections: dict[str, MCPServerConnection] = {}
        self._tool_lookup: dict[str, tuple[str, str]] = {}  # namespaced -> (server, raw_tool)

    async def connect_configured(self) -> None:
        if not self.config.enabled:
            return
        for name, srv_cfg in self.config.servers.items():
            if not srv_cfg.enabled:
                continue
            try:
                await self.connect_server(name, srv_cfg)
            except Exception as exc:
                log.warning("mcp.connect_failed", server=name, error=str(exc))

    async def connect_server(self, name: str, srv_cfg: MCPServerConfig) -> MCPServerConnection:
        if name in self.connections:
            await self.disconnect_server(name)

        stack = AsyncExitStack()
        try:
            if srv_cfg.transport == "stdio":
                if not srv_cfg.command:
                    raise ValueError(f"MCP server '{name}' missing stdio command.")
                params = StdioServerParameters(
                    command=srv_cfg.command,
                    args=srv_cfg.args,
                    env=srv_cfg.env or None,
                )
                read_stream, write_stream = await stack.enter_async_context(stdio_client(params))
            elif srv_cfg.transport == "streamable_http":
                if not srv_cfg.url:
                    raise ValueError(f"MCP server '{name}' missing URL.")
                read_stream, write_stream = await stack.enter_async_context(
                    streamable_http_client(srv_cfg.url)
                )
            else:
                raise ValueError(f"Unsupported MCP transport: {srv_cfg.transport}")

            session = await stack.enter_async_context(ClientSession(read_stream, write_stream))
            await asyncio.wait_for(
                session.initialize(), timeout=self.sandbox.effective_timeout(srv_cfg)
            )

            tools_resp = await asyncio.wait_for(
                session.list_tools(), timeout=self.sandbox.effective_timeout(srv_cfg)
            )

            schemas: list[dict[str, Any]] = []
            for t in getattr(tools_resp, "tools", []) or []:
                raw_name = str(t.name)
                if not self.sandbox.is_tool_allowed(srv_cfg, raw_name):
                    continue
                namespaced = f"mcp__{name}__{raw_name}"
                self._tool_lookup[namespaced] = (name, raw_name)
                input_schema = getattr(t, "inputSchema", None) or {
                    "type": "object",
                    "properties": {},
                }
                schemas.append(
                    {
                        "type": "function",
                        "function": {
                            "name": namespaced,
                            "description": f"[MCP:{name}] {getattr(t, 'description', '') or raw_name}",
                            "parameters": input_schema,
                        },
                    }
                )

            conn = MCPServerConnection(
                name=name,
                config=srv_cfg,
                session=session,
                stack=stack,
                tools=schemas,
                status="connected",
            )
            self.connections[name] = conn
            log.info("mcp.connected", server=name, tools=len(schemas), transport=srv_cfg.transport)
            return conn
        except Exception:
            await stack.aclose()
            raise

    async def disconnect_server(self, name: str) -> None:
        conn = self.connections.pop(name, None)
        if not conn:
            return
        for k in [k for k, (srv, _) in self._tool_lookup.items() if srv == name]:
            self._tool_lookup.pop(k, None)
        await conn.stack.aclose()
        log.info("mcp.disconnected", server=name)

    def connected_servers(self) -> list[str]:
        return list(self.connections.keys())

    def get_tool_schemas(self) -> list[dict[str, Any]]:
        all_tools: list[dict[str, Any]] = []
        for conn in self.connections.values():
            all_tools.extend(conn.tools)
        return all_tools

    def status_summary(self) -> list[dict[str, Any]]:
        return [
            {
                "name": conn.name,
                "transport": conn.config.transport,
                "status": conn.status,
                "tools": [t["function"]["name"] for t in conn.tools],
            }
            for conn in self.connections.values()
        ]

    async def call_namespaced_tool(self, namespaced_name: str, arguments: dict[str, Any]) -> str:
        target = self._tool_lookup.get(namespaced_name)
        if not target:
            return f"Error: MCP tool '{namespaced_name}' is not connected."

        server_name, raw_tool = target
        conn = self.connections.get(server_name)
        if not conn:
            return f"Error: MCP server '{server_name}' is disconnected."

        timeout = self.sandbox.effective_timeout(conn.config)
        try:
            async with self.sandbox.semaphore:
                res = await asyncio.wait_for(
                    conn.session.call_tool(raw_tool, arguments=arguments),
                    timeout=timeout,
                )
            parts: list[str] = []
            for item in getattr(res, "content", []) or []:
                if hasattr(item, "text") and item.text:
                    parts.append(str(item.text))
                else:
                    parts.append(str(item))
            output = "\n".join(parts) if parts else "(empty MCP response)"
            if getattr(res, "isError", False):
                output = f"Error: {output}"
            return self.sandbox.clamp_payload(output)
        except TimeoutError:
            return f"Error: MCP tool '{namespaced_name}' timed out after {timeout}s."
        except Exception as exc:
            return f"Error calling MCP tool '{namespaced_name}': {exc}"

    async def close(self) -> None:
        for name in list(self.connections.keys()):
            await self.disconnect_server(name)
