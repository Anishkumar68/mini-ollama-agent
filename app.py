import os
import sys
import re
import time
from pathlib import Path

import ollama 
import rich
from rich.table import Table

from ui import AgentUI, console
from memory_manager import MemoryManager
from tools import ToolRegistry
from agent import build_system_prompt, normalize_tool_args

# Define BASE_DIR (Assuming app.py is in the root of your project)
BASE_DIR = Path(__file__).parent.resolve()


class MiniAgentApp:
    def __init__(self):
        self.base_dir = BASE_DIR
        self.memory = MemoryManager(self.base_dir)
        self.model = self.memory.settings.get("model", "llama3.2:latest")

        # Workspace defaults to current project folder or saved setting
        saved_ws = self.memory.settings.get("workspace", str(self.base_dir))
        self.workspace = Path(saved_ws).resolve()
        self.workspace.mkdir(parents=True, exist_ok=True)

        self.tools = ToolRegistry(self.workspace, self.memory)
        self.ui = AgentUI(debug=False)

    def verify_ollama(self) -> bool:
        """Verifies Ollama service connectivity and model availability."""
        try:
            models_response = ollama.list()
            installed = [m.model for m in models_response.models]
            
            # Match exact or prefix (e.g. llama3.2 matches llama3.2:latest)
            matched = any(self.model == m or m.startswith(self.model) for m in installed)
            
            if not matched and installed:
                self.ui.show_info(f"Configured model '{self.model}' not found. Switching to '{installed[0]}'.")
                self.model = installed[0]
                self.memory.settings["model"] = self.model
                self.memory.save()
            return True
        except Exception as e:
            self.ui.show_error(f"Cannot connect to Ollama: {e}\nPlease ensure Ollama is running (`ollama serve`).")
            return False

    def handle_slash_command(self, cmd_line: str) -> bool:
        """Processes CLI slash commands. Returns True if handled, False if regular prompt."""
        parts = cmd_line.strip().split(maxsplit=1)
        cmd = parts[0].lower()
        arg = parts[1].strip() if len(parts) > 1 else ""

        if cmd in ("/exit", "exit", "/quit", "quit"):
            self.memory.save()
            self.ui.show_success("Memory and session saved. Goodbye!")
            sys.exit(0)

        elif cmd == "/help":
            self.ui.show_help()
        elif cmd == "/clear":
            self.memory.clear_history()
            self.ui.show_success("Conversation history cleared. (Persistent memory preserved)")
        elif cmd == "/compact":
            self.memory.compact_history(keep_last=4)
            self.ui.show_success("History compacted into summary context.")
        elif cmd == "/history":
            self.ui.show_history(self.memory.history)
        elif cmd == "/memory":
            self.ui.show_memory(self.memory.get_all_notes())
        elif cmd == "/remember":
            if ":" not in arg:
                self.ui.show_error("Usage: /remember <key>: <note>")
            else:
                k, v = arg.split(":", 1)
                self.memory.set_note(k.strip(), v.strip())
                self.ui.show_success(f"Saved memory note: '{k.strip()}'")
        elif cmd == "/forget":
            if not arg:
                self.ui.show_error("Usage: /forget <key>")
            else:
                if self.memory.delete_note(arg.strip()):
                    self.ui.show_success(f"Deleted memory note: '{arg.strip()}'")
                else:
                    self.ui.show_error(f"Note '{arg.strip()}' not found.")
        elif cmd == "/save":
            name = arg or "session_backup"
            saved_path = self.memory.save_session(name)
            self.ui.show_success(f"Saved session to {saved_path.name}")
        elif cmd == "/load":
            if not arg:
                self.ui.show_error("Usage: /load <session_name>")
            else:
                if self.memory.load_session(arg):
                    self.ui.show_success(f"Loaded session '{arg}' ({len(self.memory.history)} messages).")
                else:
                    self.ui.show_error(f"Session '{arg}' not found.")
        elif cmd == "/sessions":
            sessions = self.memory.list_sessions()
            if not sessions:
                self.ui.show_info("No saved sessions found.")
            else:
                table = Table(title="[bold cyan]Saved Sessions[/bold cyan]", border_style="cyan")
                table.add_column("Session Name", style="bold yellow")
                table.add_column("Messages", style="green")
                table.add_column("Saved At", style="dim")
                for s in sessions:
                    table.add_row(s["name"], str(s["messages_count"]), s["saved_at"][:19])
                console.print(table)
        elif cmd == "/model":
            try:
                available = [m.model for m in ollama.list().models]
            except Exception:
                available = []

            if not arg:
                self.ui.show_info(f"Current model: [bold green]{self.model}[/bold green]")
                if available:
                    self.ui.show_info(f"Installed: {', '.join(available)}")
            else:
                self.model = arg.strip()
                self.memory.settings["model"] = self.model
                self.memory.save()
                self.ui.show_success(f"Switched model to: [bold green]{self.model}[/bold green]")
        elif cmd == "/workspace":
            if not arg:
                self.ui.show_info(f"Current workspace: [bold cyan]{self.workspace}[/bold cyan]")
            else:
                new_ws = Path(arg).resolve()
                new_ws.mkdir(parents=True, exist_ok=True)
                self.workspace = new_ws
                self.tools.set_workspace(new_ws)
                self.memory.settings["workspace"] = str(new_ws)
                self.memory.save()
                self.ui.show_success(f"Workspace updated to: [bold cyan]{new_ws}[/bold cyan]")
        elif cmd == "/tools":
            schemas = self.tools.get_tool_schemas()
            table = Table(title="[bold cyan]Available Tools[/bold cyan]", border_style="cyan")
            table.add_column("Tool", style="bold yellow")
            table.add_column("Description", style="white")
            table.add_column("Parameters", style="dim")
            for t in schemas:
                fn = t["function"]
                params = list(fn.get("parameters", {}).get("properties", {}).keys())
                table.add_row(fn["name"], fn["description"], ", ".join(params))
            console.print(table)
        elif cmd == "/debug":
            self.ui.debug = not self.ui.debug
            status = "enabled" if self.ui.debug else "disabled"
            self.ui.show_info(f"Debug mode {status}.")
        else:
            return False # Not a recognized command

        return True # Command was handled

    def execute_agent_loop(self, user_prompt: str):
        """Runs the agent reasoning and tool loop."""
        self.memory.add_message({"role": "user", "content": user_prompt})

        system_prompt = build_system_prompt(self.workspace, self.memory.get_all_notes())
        tool_schemas = self.tools.get_tool_schemas()
        tool_map = self.tools.get_tool_map()

        max_steps = 5

        for step in range(max_steps):
            active_messages = self.memory.get_messages_for_llm(system_prompt)

            spinner_msg = "[bold cyan]⠋ Thinking...[/bold cyan]" if step == 0 else f"[bold cyan]⠋ Step {step+1}: Processing tool results...[/bold cyan]"
            start_time = time.time()
            
            chat_options = {"temperature": 0.2, "num_predict": 350}
            
            try:
                if sys.stdout.isatty():
                    with console.status(spinner_msg, spinner="dots"):
                        response = ollama.chat(
                            model=self.model,
                            messages=active_messages,
                            tools=tool_schemas,
                            options=chat_options,
                        )
                else:
                    console.print(spinner_msg)
                    self.ui.flush()
                    response = ollama.chat(
                        model=self.model,
                        messages=active_messages,
                        tools=tool_schemas,
                        options=chat_options,
                    )
            except Exception as e:
                self.ui.show_error(f"Ollama call failed: {e}")
                return

            msg = response.message
            content = msg.content or ""
            
            # FIX: Catch if the model hallucinates a tool call as raw text
            if content.strip().startswith("{") and '"name"' in content and '"parameters"' in content:
                self.ui.show_info("[dim](Agent attempted to call a tool via text. Retrying...)[/dim]")
                # Force the model to try again by feeding its own bad output back as a user correction
                self.memory.add_message({"role": "user", "content": "Do not output raw JSON. Use the proper tool call format, or just answer the question."})
                continue # This will loop back and try the step again

            # Strip <think> tags from the final output shown to the user
            clean_content = re.sub(r'<think>.*?</think>', '', content, flags=re.DOTALL).strip()
            
            # Extract thinking for UI (optional, but great for UX)
            think_match = re.search(r'<think>(.*?)</think>', content, re.DOTALL)
            if think_match and self.ui.debug: # Or remove "and self.ui.debug" to always show it
                self.ui.show_thinking(think_match.group(1).strip())

            tool_calls = list(msg.tool_calls or []) 

            # Store assistant turn in conversation (keep raw content for LLM context)
            asst_record = {"role": "assistant", "content": content}
            if tool_calls:
                serialized_calls = []
                for tc in tool_calls:
                    if isinstance(tc, dict):
                        serialized_calls.append({"function": {"name": tc["name"], "arguments": tc.get("arguments", {})}})
                    else:
                        serialized_calls.append(tc.model_dump(exclude_none=True))
                asst_record["tool_calls"] = serialized_calls

            self.memory.add_message(asst_record)

            # If no tool calls, display final assistant answer and exit loop
            if not tool_calls:
                if clean_content:
                    self.ui.show_assistant_message(clean_content)
                else:
                    self.ui.show_info("(Agent produced no content)")
                return

            # Execute tool calls step-by-step
            for tc in tool_calls:
                if isinstance(tc, dict):
                    fn_name = tc.get("name")
                    raw_args = tc.get("arguments", {})
                else:
                    fn_name = tc.function.name
                    raw_args = tc.function.arguments

                args = normalize_tool_args(fn_name, raw_args)
                self.ui.show_tool_call(fn_name, args)

                if fn_name not in tool_map:
                    result_str = f"Error: Tool '{fn_name}' is not recognized."
                    is_err = True
                else:
                    try:
                        result_str = str(tool_map[fn_name](**args))
                        is_err = result_str.startswith("Error:")
                    except Exception as e:
                        result_str = f"Error executing tool '{fn_name}': {e}"
                        is_err = True

                self.ui.show_tool_result(fn_name, result_str, is_error=is_err)

                # Append tool result to memory for next turn
                self.memory.add_message({
                    "role": "tool",
                    "tool_name": fn_name,
                    "content": result_str,
                })

        # If max steps exceeded
        self.ui.show_info("Reached maximum tool execution steps (5). Waiting for user input.")

    def run(self):
        """Main interactive agent loop."""
        if not self.verify_ollama():
            return

        self.ui.show_banner(
            model=self.model,
            workspace=str(self.workspace),
            notes_count=len(self.memory.notes),
            msg_count=len(self.memory.history),
        )

        while True:
            try:
                console.print("[bold cyan]❯[/bold cyan] ", end="")
                user_input = input().strip()

                if not user_input:
                    continue

                if user_input.startswith("/") or user_input.lower() in ("exit", "quit"):
                    if self.handle_slash_command(user_input):
                        continue

                self.execute_agent_loop(user_input)

            except KeyboardInterrupt:
                console.print("\n[yellow]Interrupted. Type /exit or Ctrl+D to quit.[/yellow]")
            except EOFError:
                self.memory.save()
                console.print("\n[bold green]Memory saved. Goodbye![/bold green]")
                break
            except Exception as e:
                self.ui.show_error(f"Unexpected error: {e}")

def main():
    app = MiniAgentApp()
    app.run()

if __name__ == "__main__":
    main()