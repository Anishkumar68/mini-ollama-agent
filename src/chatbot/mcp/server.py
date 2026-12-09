"""Optional MCP Server exposing workspace & memory tools over MCP 2.x."""

from __future__ import annotations

from pathlib import Path

from mcp.server.mcpserver import MCPServer

from chatbot.config import Settings
from chatbot.tools.filesystem import WorkspaceFilesystemTools


def build_mcp_server(settings: Settings) -> MCPServer:
    """Builds an MCPServer instance exposing sandboxed workspace tools."""
    mcp_srv = MCPServer(name=settings.app.name)
    fs = WorkspaceFilesystemTools(Path(settings.workspace_path))

    @mcp_srv.tool()
    async def list_workspace_files(directory: str = ".") -> str:
        """List files and folders inside the workspace directory."""
        return await fs.list_files(directory=directory)

    @mcp_srv.tool()
    async def read_workspace_file(filename: str, start_line: int = 1, max_lines: int = 150) -> str:
        """Read a workspace file with line numbers."""
        return await fs.read_file(filename=filename, start_line=start_line, max_lines=max_lines)

    @mcp_srv.tool()
    async def search_workspace_code(query: str, directory: str = ".") -> str:
        """Search text across workspace files."""
        return await fs.search_code(query=query, directory=directory)

    return mcp_srv
