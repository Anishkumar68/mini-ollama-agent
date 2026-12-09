"""
UI module for Mini Ollama Agent.
Provides an elegant, modern terminal interface inspired by Antigravity CLI, Codex, and Claude Code.
"""

import sys
import re
from typing import Any, Dict, List, Optional
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
from rich.markdown import Markdown
from rich.rule import Rule

# FIX: Proper boolean for force_terminal
console = Console(force_terminal=sys.stdout.isatty())


class AgentUI:
    def __init__(self, debug: bool = False):
        self.console = console
        self.debug = debug

    def flush(self):
        sys.stdout.flush()

    def show_banner(self, model: str, workspace: str, notes_count: int, msg_count: int):
        """Displays a compact startup header."""
        self.console.print()
        self.console.print(
            f"[bold cyan]⚡ MINI OLLAMA AGENT[/bold cyan]  "
            f"[dim]|[/dim]  Model: [bold green]{model}[/bold green]  "
            f"[dim]|[/dim]  Workspace: [cyan]{workspace}[/cyan]"
        )
        self.console.print(
            f"[dim]Memory: {notes_count} notes  |  Context: {msg_count} turns  |  "
            f"Type [bold]/help[/bold] for commands[/dim]"
        )
        self.console.print(Rule(style="cyan"))
        self.flush()

    def show_thinking(self, thought_text: str, elapsed_sec: Optional[float] = None):
        """Displays the agent's reasoning process."""
        if not thought_text.strip():
            return

        time_badge = f" [dim]({elapsed_sec:.1f}s)[/dim]" if elapsed_sec is not None else ""
        title = f"[bold yellow]💭 Thinking{time_badge}[/bold yellow]"

        # Clean and format thoughts
        lines = [line.strip() for line in thought_text.strip().splitlines() if line.strip()]
        content = Text()
        
        for line in lines:
            # Check for list markers
            if re.match(r'^[-*•]\s', line):
                content.append(f"  {line}\n", style="italic yellow")
            else:
                content.append(f"  • {line}\n", style="italic dim white")

        panel = Panel(
            content.rstrip(),
            title=title,
            border_style="yellow",
            padding=(0, 1),
        )
        self.console.print(panel)
        self.flush()

    def show_tool_call(self, tool_name: str, arguments: Dict[str, Any]):
        """Displays an incoming tool action."""
        # Format arguments compactly
        args_parts = []
        for k, v in arguments.items():
            val_str = repr(v) if isinstance(v, str) else str(v)
            if len(val_str) > 40:
                val_str = val_str[:37] + "..."
            args_parts.append(f"[bold]{k}[/bold]=[dim]{val_str}[/dim]")
        
        args_str = ", ".join(args_parts)
        if len(args_str) > 100:
            args_str = args_str[:97] + "..."

        self.console.print(
            f"[bold cyan]⚙ Action:[/bold cyan] [bold yellow]{tool_name}[/bold yellow]({args_str})"
        )
        self.flush()

    def show_tool_result(self, tool_name: str, result: str, is_error: bool = False):
        """Displays the result of a tool execution."""
        if is_error:
            self.console.print(
                f"[bold red]✖ Error [{tool_name}]:[/bold red] {result}"
            )
            self.flush()
            return

        # Create compact preview
        lines = result.strip().splitlines()
        if not lines:
            preview = "[dim]Done[/dim]"
        else:
            first_line = lines[0]
            if len(first_line) > 80:
                first_line = first_line[:77] + "..."
            
            if len(lines) > 1:
                preview = f"{first_line} [dim](+{len(lines)-1} lines)[/dim]"
            else:
                preview = first_line

        self.console.print(
            f"[bold green]✔ Result [{tool_name}]:[/bold green] [dim]{preview}[/dim]"
        )

        # Show full output in debug mode
        if self.debug and len(result) > 100:
            self.console.print(
                Panel(result[:1000], title=f"[dim]{tool_name} Full Output[/dim]", border_style="dim")
            )
        
        self.flush()

    def show_assistant_message(self, content: str):
        """Renders the assistant's final response with Markdown."""
        if not content or not content.strip():
            self.console.print("[dim](No response)[/dim]")
            return

        self.console.print()
        self.console.print(Rule(title="[bold cyan]Agent[/bold cyan]", style="cyan", align="left"))
        
        try:
            md = Markdown(content)
            self.console.print(md)
        except Exception as e:
            # Fallback to plain text if Markdown parsing fails
            self.console.print(content)
        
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
        """Displays help table with commands."""
        table = Table(title="[bold cyan]Available Commands[/bold cyan]", border_style="cyan")
        table.add_column("Command", style="bold yellow")
        table.add_column("Description", style="white")

        commands = [
            ("/help", "Show this help screen"),
            ("/clear", "Clear conversation history (keeps memory)"),
            ("/compact", "Compress older messages into summary"),
            ("/history", "View conversation turns"),
            ("/memory", "View persistent memory notes"),
            ("/remember <key>: <note>", "Save a fact to memory"),
            ("/forget <key>", "Delete a memory note"),
            ("/save [name]", "Save current session"),
            ("/load <name>", "Load a saved session"),
            ("/sessions", "List saved sessions"),
            ("/model [name]", "View or switch model"),
            ("/workspace [path]", "View or change workspace"),
            ("/tools", "List available tools"),
            ("/debug", "Toggle debug mode"),
            ("exit / quit", "Save and exit"),
        ]

        for cmd, desc in commands:
            table.add_row(cmd, desc)

        self.console.print()
        self.console.print(table)
        self.console.print()

    def show_history(self, messages: List[Dict[str, Any]]):
        """Displays chat history."""
        table = Table(title="[bold cyan]Conversation History[/bold cyan]", border_style="cyan")
        table.add_column("#", style="dim", width=4)
        table.add_column("Role", style="bold yellow", width=12)
        table.add_column("Content", style="white")

        for idx, msg in enumerate(messages, 1):
            role = msg.get("role", "unknown")
            
            if role == "system":
                content = "[dim]System prompt[/dim]"
            elif role == "user":
                text = str(msg.get("content", ""))
                content = text[:70] + "..." if len(text) > 70 else text
            elif role == "assistant":
                calls = msg.get("tool_calls", [])
                if calls:
                    fn_names = [c.get("function", {}).get("name", "tool") for c in calls]
                    content = f"[cyan]Called: {', '.join(fn_names)}[/cyan]"
                else:
                    text = str(msg.get("content", ""))
                    content = text[:70] + "..." if len(text) > 70 else text
            elif role == "tool":
                tool_name = msg.get('tool_name', 'tool')
                content = f"[dim]Tool result: {tool_name}[/dim]"
            else:
                content = str(msg.get("content", ""))[:50]

            table.add_row(str(idx), role, content)

        self.console.print()
        self.console.print(table)
        self.console.print()

    def show_memory(self, notes: Dict[str, str]):
        """Displays persistent memory notes."""
        if not notes:
            self.console.print("[yellow]No memory notes. Use /remember <key>: <note> to add.[/yellow]")
            return

        table = Table(title="[bold cyan]Persistent Memory[/bold cyan]", border_style="cyan")
        table.add_column("Key", style="bold yellow", width=20)
        table.add_column("Value", style="white")

        for k, v in notes.items():
            table.add_row(k, v)

        self.console.print()
        self.console.print(table)
        self.console.print()