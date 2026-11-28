"""
UI module for Mini Ollama Agent.
Provides an elegant, modern terminal interface inspired by Antigravity CLI, Codex, and Claude Code.
"""

import sys
import time
from typing import Any, Dict, List, Optional
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
from rich.markdown import Markdown
from rich.rule import Rule
from rich.syntax import Syntax

console = Console(force_terminal=True if sys.stdout.isatty() else None)

class AgentUI:
    def __init__(self, debug: bool = False):
        self.console = console
        self.debug = debug

    def flush(self):
        sys.stdout.flush()

    def show_banner(self, model: str, workspace: str, notes_count: int, msg_count: int):
        """Displays the startup header banner."""
        table = Table.grid(padding=(0, 2))
        table.add_column(style="bold cyan", justify="right")
        table.add_column(style="white")
        table.add_column(style="bold cyan", justify="right")
        table.add_column(style="white")

        table.add_row("⚡ Model:", f"[bold green]{model}[/bold green]", "📁 Workspace:", f"[dim]{workspace}[/dim]")
        table.add_row("🧠 Memory:", f"[yellow]{notes_count} persistent notes[/yellow]", "💬 Context:", f"[blue]{msg_count} turns[/blue]")

        panel = Panel(
            table,
            title="[bold cyan]⚡ MINI OLLAMA AGENT[/bold cyan]",
            subtitle="[dim]Type [bold white]/help[/bold white] for slash commands • [bold white]exit[/bold white] to quit[/dim]",
            border_style="cyan",
            padding=(1, 2)
        )
        self.console.print()
        self.console.print(panel)
        self.console.print()
        self.flush()

    def show_thinking(self, thought_text: str, elapsed_sec: Optional[float] = None):
        """Displays a dedicated reasoning/thinking box showing what the AI is thinking."""
        if not thought_text.strip():
            return

        time_badge = f" [dim][{elapsed_sec:.1f}s][/dim]" if elapsed_sec is not None else ""
        title = f"[bold yellow]💭 What is the Agent thinking?[/bold yellow]{time_badge}"

        # Format thoughts with soft indent
        content = Text()
        for line in thought_text.strip().splitlines():
            line = line.strip()
            if not line:
                continue
            if line.startswith("-") or line.startswith("*") or line.startswith("•"):
                content.append(f"  {line}\n", style="italic yellow")
            else:
                content.append(f"  • {line}\n", style="italic dim white")

        panel = Panel(
            content,
            title=title,
            border_style="yellow",
            padding=(0, 1),
        )
        self.console.print(panel)
        self.flush()

    def show_tool_call(self, tool_name: str, arguments: Dict[str, Any]):
        """Displays an incoming tool action with styled parameters."""
        args_str = ", ".join(f"[bold]{k}[/bold]=[dim]{repr(v)}[/dim]" for k, v in arguments.items())
        if len(args_str) > 100:
            args_str = args_str[:97] + "..."
        self.console.print(
            f" [bold cyan]⚙ Action:[/bold cyan] [bold yellow]{tool_name}[/bold yellow]({args_str})"
        )
        self.flush()

    def show_tool_result(self, tool_name: str, result: str, is_error: bool = False):
        """Displays the result of a tool execution with status badges."""
        if is_error:
            self.console.print(f" [bold red]✖ Observation [[/bold red][yellow]{tool_name}[/yellow][bold red]]:[/bold red] {result}")
            self.flush()
            return

        lines = result.strip().splitlines()
        preview = lines[0] if lines else "Done"
        if len(preview) > 80:
            preview = preview[:77] + "..."
        if len(lines) > 1:
            preview += f" [dim](+{len(lines)-1} more lines)[/dim]"

        self.console.print(
            f" [bold green]✔ Observation [[/bold green][yellow]{tool_name}[/yellow][bold green]]:[/bold green] [dim]{preview}[/dim]"
        )

        if self.debug and len(lines) > 1:
            self.console.print(Panel(result[:800], title=f"[dim]{tool_name} Raw Output[/dim]", border_style="dim"))
        self.flush()

    def show_assistant_message(self, content: str):
        """Renders the assistant's final response formatted with Markdown."""
        self.console.print()
        rule = Rule(title="[bold cyan]Agent[/bold cyan]", style="cyan", align="left")
        self.console.print(rule)
        md = Markdown(content)
        self.console.print(md)
        self.console.print()
        self.flush()

    def show_error(self, message: str):
        """Displays an error message."""
        self.console.print(f"\n[bold red]✖ Error:[/bold red] {message}\n")
        self.flush()

    def show_info(self, message: str):
        """Displays an info message."""
        self.console.print(f"[bold blue]ℹ Info:[/bold blue] {message}")
        self.flush()

    def show_success(self, message: str):
        """Displays a success message."""
        self.console.print(f"[bold green]✔ Success:[/bold green] {message}")
        self.flush()

    def show_help(self):
        """Displays help table with commands and usage."""
        table = Table(title="[bold cyan]Available Commands[/bold cyan]", border_style="cyan")
        table.add_column("Command", style="bold yellow")
        table.add_column("Description", style="white")

        table.add_row("/help", "Show this help screen")
        table.add_row("/clear", "Clear current conversation turns (keeps persistent memory)")
        table.add_row("/compact", "Compress older messages into a summary context")
        table.add_row("/history", "View conversation stats and recent message history")
        table.add_row("/memory", "View all long-term persistent notes and facts")
        table.add_row("/remember <key>: <note>", "Save a fact to long-term memory")
        table.add_row("/forget <key>", "Delete a fact from persistent memory")
        table.add_row("/save [name]", "Save current chat session to sessions/ folder")
        table.add_row("/load [name]", "Load a saved chat session")
        table.add_row("/sessions", "List all saved chat sessions")
        table.add_row("/model [name]", "View or switch active Ollama model")
        table.add_row("/workspace [path]", "View or change current workspace directory")
        table.add_row("/tools", "List available agent tools and parameters")
        table.add_row("/debug", "Toggle verbose debugging output")
        table.add_row("exit / quit", "Save state and exit")

        self.console.print()
        self.console.print(table)
        self.console.print()

    def show_history(self, messages: List[Dict[str, Any]]):
        """Displays chat history turns."""
        table = Table(title="[bold cyan]Conversation Turns[/bold cyan]", border_style="cyan")
        table.add_column("#", style="dim", width=4)
        table.add_column("Role", style="bold yellow", width=12)
        table.add_column("Preview / Calls", style="white")

        for idx, msg in enumerate(messages, 1):
            role = msg.get("role", "unknown")
            if role == "system":
                preview = "[dim]System Prompt & Directives[/dim]"
            elif role == "user":
                content = str(msg.get("content", ""))
                preview = content[:70] + "..." if len(content) > 70 else content
            elif role == "assistant":
                calls = msg.get("tool_calls", [])
                if calls:
                    fn_names = [c.get("function", {}).get("name", "tool") for c in calls]
                    preview = f"[bold cyan]Tool Calls:[/bold cyan] {', '.join(fn_names)}"
                else:
                    content = str(msg.get("content", ""))
                    preview = content[:70] + "..." if len(content) > 70 else content
            elif role == "tool":
                preview = f"[dim]Tool response: {msg.get('tool_name', 'tool')}[/dim]"
            else:
                preview = str(msg.get("content", ""))[:50]

            table.add_row(str(idx), role, preview)

        self.console.print()
        self.console.print(table)
        self.console.print()

    def show_memory(self, notes: Dict[str, str]):
        """Displays persistent memory facts."""
        if not notes:
            self.console.print("[yellow]No persistent memory notes found. Use /remember <key>: <note> to add one.[/yellow]")
            return

        table = Table(title="[bold cyan]Persistent Memory Notes[/bold cyan]", border_style="cyan")
        table.add_column("Key", style="bold yellow", width=20)
        table.add_column("Fact / Note", style="white")

        for k, v in notes.items():
            table.add_row(k, v)

        self.console.print()
        self.console.print(table)
        self.console.print()
