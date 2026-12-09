"""Upgraded Rich + prompt_toolkit streaming CLI preserving all slash commands."""

from __future__ import annotations

import asyncio
import sys
import uuid
from pathlib import Path

from prompt_toolkit import PromptSession
from prompt_toolkit.history import InMemoryHistory
from rich.console import Console
from rich.live import Live
from rich.markdown import Markdown
from rich.panel import Panel
from rich.rule import Rule
from rich.table import Table

from chatbot.app_container import AppContainer, create_container
from chatbot.config import Settings
from chatbot.core.security import AuthContext

console = Console(force_terminal=sys.stdout.isatty())


class StreamingCLI:
    def __init__(self, container: AppContainer) -> None:
        self.container = container
        self.auth = AuthContext(tenant_id="default", user_id="local-user", role="admin")
        self.session_id = f"cli-{uuid.uuid4().hex[:8]}"
        self.current_model: str | None = None
        self.use_rag: bool = container.settings.rag.enabled
        self.debug: bool = False
        self.prompt_session: PromptSession[str] = PromptSession(history=InMemoryHistory())

    def show_banner(self) -> None:
        cfg = self.container.settings
        mcp_count = len(self.container.mcp.connected_servers())
        model_label = self.current_model or f"{cfg.llm.default_provider}:{cfg.llm.default_model}"
        console.print()
        console.print(
            f"[bold cyan]⚡ {cfg.app.name.upper()}[/bold cyan]  "
            f"[dim]|[/dim]  Model: [bold green]{model_label}[/bold green]  "
            f"[dim]|[/dim]  MCP: [yellow]{mcp_count}[/yellow]  "
            f"[dim]|[/dim]  Session: [cyan]{self.session_id}[/cyan]"
        )
        console.print(
            f"[dim]Workspace: {cfg.workspace_path}  |  Type [bold]/help[/bold] for commands[/dim]"
        )
        console.print(Rule(style="cyan"))

    def show_help(self) -> None:
        table = Table(title="[bold cyan]Commands[/bold cyan]", border_style="cyan")
        table.add_column("Command", style="bold yellow")
        table.add_column("Description", style="white")
        rows = [
            ("/help", "Show commands"),
            ("/clear", "Clear current session messages"),
            ("/compact", "Force rolling summary compaction"),
            ("/history", "View current session messages"),
            ("/memory", "View persistent memory facts"),
            ("/remember <k>: <v>", "Save persistent fact"),
            ("/forget <k>", "Delete persistent fact"),
            ("/sessions", "List saved sessions"),
            ("/load <session_id>", "Switch to an existing session"),
            ("/model [provider:model]", "Show or switch active model"),
            ("/workspace [path]", "Show or switch workspace directory"),
            ("/tools", "List native & MCP tools"),
            ("/mcp", "Show connected MCP servers"),
            ("/rag [on|off]", "Toggle RAG knowledge grounding"),
            ("/import-legacy", "Import legacy memory.json facts"),
            ("/debug", "Toggle thinking & debug metadata"),
            ("/exit", "Gracefully shut down and exit"),
        ]
        for cmd, desc in rows:
            table.add_row(cmd, desc)
        console.print(table)

    async def handle_command(self, line: str) -> bool:
        parts = line.strip().split(maxsplit=1)
        cmd = parts[0].lower()
        arg = parts[1].strip() if len(parts) > 1 else ""

        if cmd in ("/exit", "exit", "/quit", "quit"):
            return True
        if cmd == "/help":
            self.show_help()
        elif cmd == "/clear":
            await self.container.repos.memory.clear_session_messages(
                self.auth.tenant_id, self.session_id
            )
            console.print("[green]✔ Session history cleared.[/green]")
        elif cmd == "/compact":
            ok = await self.container.memory.force_compact(
                self.auth.tenant_id, self.auth.user_id, self.session_id
            )
            msg = "✔ Compacted history." if ok else "Nothing to compact yet."
            console.print(f"[cyan]{msg}[/cyan]")
        elif cmd == "/history":
            msgs = await self.container.repos.memory.get_messages(
                self.auth.tenant_id, self.session_id, limit=50
            )
            for m in msgs:
                console.print(f"[bold]{m.role}:[/bold] {m.content[:140]}")
        elif cmd == "/memory":
            facts = await self.container.memory.get_facts(self.auth.tenant_id, self.auth.user_id)
            if not facts:
                console.print("[dim]No persistent facts stored.[/dim]")
            else:
                for k, v in facts.items():
                    console.print(f"• [bold yellow]{k}[/bold yellow]: {v}")
        elif cmd == "/remember":
            if ":" not in arg:
                console.print("[red]Usage: /remember <key>: <value>[/red]")
            else:
                k, v = arg.split(":", 1)
                await self.container.memory.set_fact(self.auth.tenant_id, self.auth.user_id, k, v)
                console.print(f"[green]✔ Saved '{k.strip()}'.[/green]")
        elif cmd == "/forget":
            if not arg:
                console.print("[red]Usage: /forget <key>[/red]")
            elif await self.container.memory.delete_fact(self.auth.tenant_id, self.auth.user_id, arg):
                console.print(f"[green]✔ Deleted '{arg}'.[/green]")
            else:
                console.print(f"[yellow]Fact '{arg}' not found.[/yellow]")
        elif cmd == "/sessions":
            sessions = await self.container.repos.memory.list_sessions(
                self.auth.tenant_id, self.auth.user_id
            )
            for s in sessions:
                console.print(f"• [cyan]{s.id}[/cyan] ({s.message_count} msgs) — {s.title}")
        elif cmd == "/load":
            if not arg:
                console.print("[red]Usage: /load <session_id>[/red]")
            else:
                self.session_id = arg
                console.print(f"[green]✔ Switched to session '{arg}'.[/green]")
        elif cmd == "/model":
            if not arg:
                console.print(f"[cyan]Active model:[/cyan] {self.current_model or self.container.settings.llm.default_model}")
            else:
                self.current_model = arg
                console.print(f"[green]✔ Model set to {arg}[/green]")
        elif cmd == "/workspace":
            if not arg:
                console.print(f"[cyan]Workspace:[/cyan] {self.container.tools.fs.workspace}")
            else:
                ws = Path(arg).resolve()
                ws.mkdir(parents=True, exist_ok=True)
                self.container.tools.set_workspace(ws)
                console.print(f"[green]✔ Workspace updated: {ws}[/green]")
        elif cmd == "/tools":
            for schema in self.container.tools.get_allowed_schemas(self.container.guardrails):
                fn = schema["function"]
                console.print(f"• [bold yellow]{fn['name']}[/bold yellow]: {fn.get('description', '')}")
        elif cmd == "/mcp":
            srvs = self.container.mcp.status_summary()
            if not srvs:
                console.print("[dim]No MCP servers connected.[/dim]")
            else:
                for srv in srvs:
                    console.print(f"• [cyan]{srv['name']}[/cyan] ({srv['transport']}): {len(srv['tools'])} tools")
        elif cmd == "/rag":
            if arg.lower() in ("on", "true"):
                self.use_rag = True
            elif arg.lower() in ("off", "false"):
                self.use_rag = False
            else:
                self.use_rag = not self.use_rag
            console.print(f"[cyan]RAG retrieval: {'on' if self.use_rag else 'off'}[/cyan]")
        elif cmd == "/import-legacy":
            legacy_file = self.container.settings.base_dir / "memory.json"
            count = await self.container.memory.import_legacy_memory_json(
                legacy_file, tenant_id=self.auth.tenant_id, user_id=self.auth.user_id
            )
            console.print(f"[green]✔ Imported {count} legacy facts from memory.json.[/green]")
        elif cmd == "/debug":
            self.debug = not self.debug
            console.print(f"[cyan]Debug mode: {'on' if self.debug else 'off'}[/cyan]")
        else:
            console.print(f"[red]Unknown command: {cmd}[/red]")
        return False

    async def handle_prompt(self, user_text: str) -> None:
        think_buf: list[str] = []
        text_buf: list[str] = []
        live: Live | None = None

        try:
            async for ev in self.container.agent.run_stream(
                auth=self.auth,
                session_id=self.session_id,
                user_prompt=user_text,
                model=self.current_model,
                use_rag=self.use_rag,
            ):
                if ev.type == "thinking_delta":
                    think_buf.append(ev.content)
                elif ev.type == "text_delta":
                    if think_buf and self.debug:
                        console.print(
                            Panel(
                                "".join(think_buf).strip(),
                                title="[bold yellow]💭 Thinking[/bold yellow]",
                                border_style="yellow",
                            )
                        )
                        think_buf.clear()
                    text_buf.append(ev.content)
                    if live is None and sys.stdout.isatty():
                        live = Live(
                            Markdown("".join(text_buf)),
                            console=console,
                            refresh_per_second=12,
                        )
                        live.start()
                    elif live is not None:
                        live.update(Markdown("".join(text_buf)))
                elif ev.type == "tool_call":
                    if live is not None:
                        live.stop()
                        live = None
                    console.print(f"[cyan]⚙ Calling Tool:[/cyan] [bold]{ev.tool_name}[/bold]({ev.tool_args})")
                elif ev.type == "tool_result":
                    badge = "[red]✖[/red]" if ev.is_error else "[green]✔[/green]"
                    preview = ev.content[:220].replace("\n", " ")
                    console.print(f"{badge} [dim]{ev.tool_name}: {preview}[/dim]")
                elif ev.type == "error":
                    if live is not None:
                        live.stop()
                        live = None
                    console.print(f"[bold red]Error:[/bold red] {ev.content}")
                elif ev.type == "done":
                    if live is not None:
                        live.stop()
                        live = None
                    elif text_buf and not sys.stdout.isatty():
                        console.print("".join(text_buf))
                    if self.debug and ev.meta:
                        console.print(f"[dim]{ev.meta}[/dim]")
        finally:
            if live is not None:
                live.stop()

    async def run(self) -> None:
        self.show_banner()
        while True:
            try:
                user_input = (await self.prompt_session.prompt_async("❯ ")).strip()
                if not user_input:
                    continue
                if user_input.startswith("/") or user_input.lower() in ("exit", "quit"):
                    should_exit = await self.handle_command(user_input)
                    if should_exit:
                        break
                    continue
                await self.handle_prompt(user_input)
            except (EOFError, KeyboardInterrupt):
                console.print("\n[dim]Use /exit to quit cleanly.[/dim]")
                break


async def run_cli(settings: Settings | None = None) -> None:
    container = await create_container(settings=settings)
    try:
        cli = StreamingCLI(container)
        await cli.run()
    finally:
        await container.close()
        console.print("[green]Goodbye![/green]")


def start_cli(settings: Settings | None = None) -> None:
    asyncio.run(run_cli(settings))
