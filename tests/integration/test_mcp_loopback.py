"""Real stdio loopback integration test for MCPClientManager + MCPServer."""

from __future__ import annotations

import sys
from pathlib import Path

from chatbot.config import MCPConfig, MCPServerConfig
from chatbot.mcp.client import MCPClientManager


async def test_mcp_stdio_loopback_discovery_and_execution(tmp_path: Path) -> None:
    server_script = tmp_path / "echo_mcp.py"
    server_script.write_text(
        """
from mcp.server.mcpserver import MCPServer

srv = MCPServer(name="echo-test")

@srv.tool()
async def add_numbers(a: int, b: int) -> str:
    return f"sum={a + b}"

@srv.tool()
async def blocked_tool() -> str:
    return "should not be exposed"

if __name__ == "__main__":
    srv.run(transport="stdio")
""".strip(),
        encoding="utf-8",
    )

    cfg = MCPConfig(
        enabled=True,
        default_timeout_sec=10.0,
        max_payload_bytes=1024,
        servers={
            "echo": MCPServerConfig(
                transport="stdio",
                command=sys.executable,
                args=[str(server_script)],
                allowed_tools=["add_numbers"],
                enabled=True,
            )
        },
    )

    manager = MCPClientManager(cfg)
    try:
        await manager.connect_configured()
        assert manager.connected_servers() == ["echo"]

        schemas = manager.get_tool_schemas()
        names = [s["function"]["name"] for s in schemas]
        assert names == ["mcp__echo__add_numbers"]

        result = await manager.call_namespaced_tool("mcp__echo__add_numbers", {"a": 7, "b": 5})
        assert "sum=12" in result
    finally:
        await manager.close()
