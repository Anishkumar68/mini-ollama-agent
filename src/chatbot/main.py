"""Unified CLI/API/MCP/Ingest entrypoint (`chatbot` command)."""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

import uvicorn

from chatbot.app_container import create_container
from chatbot.config import get_settings
from chatbot.integrations.api_server import create_app
from chatbot.mcp.server import build_mcp_server
from chatbot.pipelines.ingest import ingest_directory
from chatbot.ui.cli import start_cli


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="chatbot", description="GenAI Chatbot Production CLI")
    sub = parser.add_subparsers(dest="command")

    sub.add_parser("cli", help="Launch interactive streaming Rich CLI (default)")

    api_p = sub.add_parser("api", help="Run FastAPI SSE/WebSocket server + zero-build Web UI")
    api_p.add_argument("--host", default=None)
    api_p.add_argument("--port", type=int, default=None)
    api_p.add_argument("--reload", action="store_true")

    mcp_p = sub.add_parser("mcp-server", help="Expose workspace tools as an MCP server")
    mcp_p.add_argument("--transport", choices=["stdio", "streamable-http"], default="stdio")

    ing_p = sub.add_parser("ingest", help="Ingest documents from data/knowledge into vector store")
    ing_p.add_argument("--tenant", default="default")
    ing_p.add_argument("--dir", default=None)

    sub.add_parser("import-legacy", help="Import legacy memory.json notes into active DB")

    args = parser.parse_args(argv)
    settings = get_settings()
    cmd = args.command or "cli"

    if cmd == "cli":
        start_cli(settings)
    elif cmd == "api":
        host = args.host or settings.integrations.api.host
        port = args.port or settings.integrations.api.port
        if args.reload:
            uvicorn.run(
                "chatbot.integrations.api_server:create_app",
                factory=True,
                host=host,
                port=port,
                reload=True,
                reload_dirs=[str(settings.base_dir / "src")],
                reload_includes=["*.py", "*.html", "*.j2"],
                timeout_graceful_shutdown=settings.integrations.api.graceful_shutdown_sec,
                log_level=settings.observability.log_level.lower(),
            )
        else:
            app = create_app(settings=settings)
            uvicorn.run(
                app,
                host=host,
                port=port,
                timeout_graceful_shutdown=settings.integrations.api.graceful_shutdown_sec,
                log_level=settings.observability.log_level.lower(),
            )

        # chatbot mcp-server ( need to go chatbot.yaml)
    elif cmd == "mcp-server":
        srv = build_mcp_server(settings)
        srv.run(transport=args.transport)
    elif cmd == "ingest":
        async def _ingest() -> None:
            container = await create_container(settings=settings, connect_mcp=False)
            try:
                if not (container.embedder and container.repos.vector):
                    print("RAG is disabled in chatbot.yaml (`rag.enabled: true` required).", file=sys.stderr)
                    sys.exit(1)
                kdir = Path(args.dir) if args.dir else settings.base_dir / "data" / "knowledge"
                res = await ingest_directory(
                    kdir, args.tenant, container.embedder, container.repos.vector, settings  # type: ignore[arg-type]
                )
                print(f"Ingested {res['files']} files ({res['chunks']} chunks).")
            finally:
                await container.close()

        asyncio.run(_ingest())
    elif cmd == "import-legacy":
        async def _imp() -> None:
            container = await create_container(settings=settings, connect_mcp=False)
            try:
                count = await container.memory.import_legacy_memory_json(
                    settings.base_dir / "memory.json"
                )
                print(f"Imported {count} legacy facts.")
            finally:
                await container.close()

        asyncio.run(_imp())


if __name__ == "__main__":
    main()
