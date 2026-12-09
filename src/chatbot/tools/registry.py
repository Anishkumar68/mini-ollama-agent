"""Unified native + MCP tool registry with tenant context and parallel dispatch."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from chatbot.core.guardrails import GuardrailsEngine
from chatbot.core.memory import MemoryService
from chatbot.tools.filesystem import WorkspaceFilesystemTools
from chatbot.tools.memory_tools import MemoryTools
from chatbot.tools.normalizer import normalize_tool_args
from chatbot.tools.shell import ShellTool
from chatbot.tools.web import WebFetchTool


class ToolRegistry:
    """Combines native tools and sandboxed MCP tools under a single OpenAI-compatible schema API."""

    def __init__(
        self,
        workspace: Path,
        memory: MemoryService,
        retriever: Any | None = None,
        mcp_manager: Any | None = None,
    ) -> None:
        self.fs = WorkspaceFilesystemTools(workspace)
        self.shell = ShellTool(workspace)
        self.web = WebFetchTool()
        self.mem_tools = MemoryTools(memory, retriever=retriever)
        self.mcp_manager = mcp_manager

    def set_workspace(self, workspace: Path) -> None:
        self.fs.set_workspace(workspace)
        self.shell.set_workspace(workspace)

    def normalize_args(self, name: str, raw_args: Any) -> dict[str, Any]:
        return normalize_tool_args(name, raw_args)

    def get_mcp_server_names(self) -> list[str]:
        if not self.mcp_manager:
            return []
        return self.mcp_manager.connected_servers()

    def get_native_schemas(self) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": "list_files",
                    "description": "List files and folders inside the workspace directory.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "directory": {"type": "string", "description": "Subdirectory path (default '.')."}
                        },
                        "required": [],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "description": "Read file contents with line numbers and paging.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "filename": {"type": "string", "description": "File path to read."},
                            "start_line": {"type": "integer", "description": "1-based start line."},
                            "max_lines": {"type": "integer", "description": "Max lines to read."},
                        },
                        "required": ["filename"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "search_code",
                    "description": "Search for a text pattern across workspace files.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string", "description": "Text to search for."},
                            "directory": {"type": "string", "description": "Directory scope (default '.')."},
                        },
                        "required": ["query"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "write_file",
                    "description": "Create or overwrite a file inside the workspace.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "filename": {"type": "string"},
                            "content": {"type": "string"},
                            "overwrite": {"type": "boolean"},
                        },
                        "required": ["filename", "content"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "edit_file",
                    "description": "Replace an exact unique text block in a workspace file.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "filename": {"type": "string"},
                            "old_str": {"type": "string"},
                            "new_str": {"type": "string"},
                        },
                        "required": ["filename", "old_str", "new_str"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "run_command",
                    "description": "Execute a non-interactive shell command in the workspace.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "command": {"type": "string"},
                            "timeout": {"type": "integer"},
                        },
                        "required": ["command"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "web_fetch",
                    "description": "Fetch public HTTP/HTTPS webpage text safely (SSRF-protected).",
                    "parameters": {
                        "type": "object",
                        "properties": {"url": {"type": "string"}},
                        "required": ["url"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "remember_fact",
                    "description": "Save a persistent fact or user preference to memory.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "key": {"type": "string"},
                            "fact": {"type": "string"},
                        },
                        "required": ["key", "fact"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "recall_facts",
                    "description": "Recall saved persistent facts from memory.",
                    "parameters": {
                        "type": "object",
                        "properties": {"query": {"type": "string"}},
                        "required": [],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "search_knowledge",
                    "description": "Search indexed RAG knowledge base documents.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string"},
                            "top_k": {"type": "integer"},
                        },
                        "required": ["query"],
                    },
                },
            },
        ]

    def get_all_schemas(self) -> list[dict[str, Any]]:
        schemas = self.get_native_schemas()
        if self.mcp_manager:
            schemas.extend(self.mcp_manager.get_tool_schemas())
        return schemas

    def get_allowed_schemas(self, guardrails: GuardrailsEngine) -> list[dict[str, Any]]:
        return [
            s
            for s in self.get_all_schemas()
            if guardrails.is_tool_allowed(s["function"]["name"])
        ]

    async def execute(
        self,
        name: str,
        args: dict[str, Any],
        tenant_id: str = "default",
        user_id: str = "local-user",
    ) -> tuple[str, bool]:
        if name.startswith("mcp__") and self.mcp_manager:
            res = await self.mcp_manager.call_namespaced_tool(name, args)
            return res, res.startswith("Error:")

        try:
            if name == "list_files":
                res = await self.fs.list_files(**args)
            elif name == "read_file":
                res = await self.fs.read_file(**args)
            elif name == "search_code":
                res = await self.fs.search_code(**args)
            elif name == "write_file":
                res = await self.fs.write_file(**args)
            elif name == "edit_file":
                res = await self.fs.edit_file(**args)
            elif name == "run_command":
                res = await self.shell.run_command(**args)
            elif name == "web_fetch":
                res = await self.web.web_fetch(**args)
            elif name == "remember_fact":
                res = await self.mem_tools.remember_fact(
                    **args, tenant_id=tenant_id, user_id=user_id
                )
            elif name == "recall_facts":
                res = await self.mem_tools.recall_facts(
                    **args, tenant_id=tenant_id, user_id=user_id
                )
            elif name == "search_knowledge":
                res = await self.mem_tools.search_knowledge(**args, tenant_id=tenant_id)
            else:
                return f"Error: Tool '{name}' is not recognized.", True
            return res, res.startswith("Error:")
        except Exception as exc:
            return f"Error executing '{name}': {exc}", True

    async def close(self) -> None:
        await self.web.close()
