#!/usr/bin/env python3
"""
Mini Ollama Agent - Sleek, lightweight local developer agent for 2B-4B models.
Features Antigravity / Claude Code / Codex terminal UI, live thinking/debugging view,
sliding-window context management, persistent memory notes, and robust file tools.
"""

import os
import sys
from pathlib import Path

# Auto-discover and add local or parent .venv site-packages to sys.path
BASE_DIR = Path(__file__).parent.resolve()
for venv_candidate in (BASE_DIR / ".venv", BASE_DIR.parent / ".venv"):
    if venv_candidate.is_dir():
        for sp in (venv_candidate / "lib").glob("python*/site-packages"):
            if sp.is_dir() and str(sp.resolve()) not in sys.path:
                sys.path.insert(0, str(sp.resolve()))

try:
    import ollama
    import rich
except ImportError:
    print("[Error] Required packages 'ollama' and 'rich' are not found.")
    print("Run: uv pip install ollama rich (or: uv venv && uv pip install ollama rich)")
    sys.exit(1)

import json
import re
import shlex
import time
from typing import Any, Dict, List, Optional, Tuple

from ui import AgentUI, console
from memory_manager import MemoryManager
from tools import ToolRegistry

def build_system_prompt(workspace: Path, notes: Dict[str, str]) -> str:
    """Builds a crisp, high-signal system prompt optimized for 2B-4B models."""
    prompt_lines = [
        "You are a local developer AI agent running on a compact local model.",
        f"Active Workspace: {workspace.resolve()}",
        "",
        "OPERATIONAL RULES:",
        "1. Always use provided tools to inspect files, edit code, or check directories. Never make up or guess file contents.",
        "2. All file paths must be relative to the workspace directory.",
        "3. When editing code or documents, prefer `edit_file` for targeted replacements, or `write_file` for creating new files.",
        "4. Be concise, direct, and actionable in your responses.",
        "5. Once you receive tool results, formulate your final answer to the user based on those results.",
        "6. When the user asks for a specific number of lines (e.g. 'top 20 lines'), formulate your answer immediately after reading those lines without calling read_file again.",
        "7. CRITICAL: Before calling any tool or giving an answer, ALWAYS write a 1-2 sentence thought inside <think>...</think> explaining your reasoning, plan, or tool choice.",
        "Example:",
        "<think>The user wants to inspect workspace files. I will call list_files to check directory contents.</think>",
    ]

    if notes:
        prompt_lines.append("")
        prompt_lines.append("PERSISTENT KNOWLEDGE / USER PREFERENCES:")
        for k, v in notes.items():
            prompt_lines.append(f"- {k}: {v}")

    return "\n".join(prompt_lines)

def extract_thinking(content: str) -> Tuple[Optional[str], str]:
    """
    Extracts <think>...</think> reasoning blocks common in reasoning models
    (such as DeepSeek-R1, Qwen 2.5, etc.) and models prompted to reason.
    Returns (thought_text, cleaned_content).
    """
    if not content:
        return None, ""

    match = re.search(r"<think>(.*?)</think>", content, re.DOTALL | re.IGNORECASE)
    if match:
        thought = match.group(1).strip()
        cleaned = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL | re.IGNORECASE).strip()
        return thought, cleaned

    return None, content

def extract_fallback_tool_call(content: str, known_tools: Optional[List[str]] = None) -> Tuple[Optional[Dict[str, Any]], str]:
    """
    Detects if a small model outputted tool call JSON or pseudo function call syntax in text.
    Handles:
    1. JSON format: {"name": "read_file", "parameters": {"filename": "README.md"}}
    2. Pseudo call: [./read_file(filename='readme.md',max_lines=20)] or [read_file(...)]
    """
    if not content:
        return None, content

    # 1. JSON tool call format
    pattern = r'(\{[\s\S]*\"(?:name|function)\"[\s\S]*\})'
    match = re.search(pattern, content)
    if match:
        try:
            parsed = json.loads(match.group(1))
            fn_name = parsed.get("name") or parsed.get("function")
            args = parsed.get("parameters") or parsed.get("arguments") or {}
            cleaned = content.replace(match.group(1), "").strip()
            return {"name": fn_name, "arguments": args}, cleaned
        except Exception:
            pass

    # 2. Pseudo function call format: [./tool_name(...)] or [tool_name(...)]
    tools_list = known_tools or ["list_files", "read_file", "write_file", "edit_file", "run_command", "remember_fact", "recall_facts"]
    tools_re = "|".join(re.escape(t) for t in tools_list)
    call_pattern = rf'(?:\[(?:\./)?)?({tools_re})\((.*?)\)\]?'
    call_match = re.search(call_pattern, content)
    if call_match:
        fn_name = call_match.group(1)
        args_str = call_match.group(2)
        args = {}
        # Parse key=value pairs: filename='readme.md', max_lines=20
        arg_pattern = r'([a-zA-Z0-9_]+)\s*=\s*(?:[\"\']([^\"\']*)[\"\']|([^\s,]+))'
        for k, v1, v2 in re.findall(arg_pattern, args_str):
            val = v1 if v1 != "" else v2
            if isinstance(val, str) and val.isdigit():
                val = int(val)
            args[k] = val

        cleaned = content.replace(call_match.group(0), "").strip()
        return {"name": fn_name, "arguments": args}, cleaned

    return None, content

def normalize_tool_args(name: str, raw_args: Any) -> Dict[str, Any]:
    """
    Normalizes arguments for small 2B-4B models that may output stringified JSON
    or slight variations in parameter naming or data types.
    """
    if isinstance(raw_args, str):
        try:
            args = json.loads(raw_args)
        except Exception:
            try:
                # Handle single-quoted pseudo-JSON
                cleaned = raw_args.replace("'", '"')
                args = json.loads(cleaned)
            except Exception:
                args = {"raw_input": raw_args}
    elif isinstance(raw_args, dict):
        args = dict(raw_args)
    else:
        args = {}

    # Common alias normalization for small models
    if "file_name" in args and "filename" not in args:
        args["filename"] = args.pop("file_name")
    if "file" in args and "filename" not in args:
        args["filename"] = args.pop("file")
    if "path" in args and "filename" not in args and name in ("read_file", "write_file", "edit_file"):
        args["filename"] = args.pop("path")
    if "cmd" in args and "command" not in args:
        args["command"] = args.pop("cmd")

    # Safe type conversions for small model outputs (e.g. max_lines='20')
    if "start_line" in args:
        try:
            args["start_line"] = int(args["start_line"])
        except (ValueError, TypeError):
            args["start_line"] = 1
    if "max_lines" in args:
        try:
            args["max_lines"] = int(args["max_lines"])
        except (ValueError, TypeError):
            args["max_lines"] = 150

    return args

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
            matched = any(self.model == m or self.model in m or m.startswith(self.model) for m in installed)
            if not matched and installed:
                self.ui.show_info(f"Configured model '{self.model}' not found in Ollama. Switching to '{installed[0]}'.")
                self.model = installed[0]
                self.memory.settings["model"] = self.model
                self.memory.save()
            return True
        except Exception as e:
            self.ui.show_error(f"Cannot connect to Ollama: {e}\nPlease ensure Ollama is running (`ollama serve`).")
            return False

    def handle_slash_command(self, cmd_line: str) -> bool:
        """
        Processes CLI slash commands. Returns True if handled, False if regular prompt.
        """
        parts = cmd_line.strip().split(maxsplit=1)
        cmd = parts[0].lower()
        arg = parts[1].strip() if len(parts) > 1 else ""

        if cmd in ("/exit", "exit", "/quit", "quit"):
            self.memory.save()
            self.ui.show_success("Memory and session saved. Goodbye!")
            sys.exit(0)

        elif cmd == "/help":
            self.ui.show_help()
            return True

        elif cmd == "/clear":
            self.memory.clear_history()
            self.ui.show_success("Conversation history cleared. (Persistent memory notes preserved)")
            return True

        elif cmd == "/compact":
            self.memory.compact_history(keep_last=4)
            self.ui.show_success("Conversation history compacted into summary context.")
            return True

        elif cmd == "/history":
            self.ui.show_history(self.memory.history)
            return True

        elif cmd == "/memory":
            self.ui.show_memory(self.memory.get_all_notes())
            return True

        elif cmd == "/remember":
            if ":" not in arg:
                self.ui.show_error("Usage: /remember <key>: <note>")
            else:
                k, v = arg.split(":", 1)
                self.memory.set_note(k.strip(), v.strip())
                self.ui.show_success(f"Saved memory note: '{k.strip()}'")
            return True

        elif cmd == "/forget":
            if not arg:
                self.ui.show_error("Usage: /forget <key>")
            else:
                if self.memory.delete_note(arg.strip()):
                    self.ui.show_success(f"Deleted memory note: '{arg.strip()}'")
                else:
                    self.ui.show_error(f"Note '{arg.strip()}' not found.")
            return True

        elif cmd == "/save":
            name = arg or "session_backup"
            saved_path = self.memory.save_session(name)
            self.ui.show_success(f"Saved session to {saved_path.name}")
            return True

        elif cmd == "/load":
            if not arg:
                self.ui.show_error("Usage: /load <session_name>")
            else:
                if self.memory.load_session(arg):
                    self.ui.show_success(f"Loaded session '{arg}' ({len(self.memory.history)} messages).")
                else:
                    self.ui.show_error(f"Session '{arg}' not found.")
            return True

        elif cmd == "/sessions":
            sessions = self.memory.list_sessions()
            if not sessions:
                self.ui.show_info("No saved sessions found in sessions/ directory.")
            else:
                table = rich.table.Table(title="[bold cyan]Saved Sessions[/bold cyan]", border_style="cyan")
                table.add_column("Session Name", style="bold yellow")
                table.add_column("Messages", style="green")
                table.add_column("Saved At", style="dim")
                for s in sessions:
                    table.add_row(s["name"], str(s["messages_count"]), s["saved_at"][:19])
                console.print(table)
            return True

        elif cmd == "/model":
            try:
                models_resp = ollama.list()
                available = [m.model for m in models_resp.models]
            except Exception:
                available = []

            if not arg:
                self.ui.show_info(f"Current model: [bold green]{self.model}[/bold green]")
                if available:
                    self.ui.show_info(f"Installed models: {', '.join(available)}")
            else:
                self.model = arg.strip()
                self.memory.settings["model"] = self.model
                self.memory.save()
                self.ui.show_success(f"Switched model to: [bold green]{self.model}[/bold green]")
            return True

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
            return True

        elif cmd == "/tools":
            schemas = self.tools.get_tool_schemas()
            table = rich.table.Table(title="[bold cyan]Available Tools[/bold cyan]", border_style="cyan")
            table.add_column("Tool", style="bold yellow")
            table.add_column("Description", style="white")
            table.add_column("Parameters", style="dim")
            for t in schemas:
                fn = t["function"]
                params = list(fn.get("parameters", {}).get("properties", {}).keys())
                table.add_row(fn["name"], fn["description"], ", ".join(params))
            console.print(table)
            return True

        elif cmd == "/debug":
            self.ui.debug = not self.ui.debug
            status = "enabled" if self.ui.debug else "disabled"
            self.ui.show_info(f"Debug mode {status}.")
            return True

        return False

    def execute_agent_loop(self, user_prompt: str):
        """Runs the agent reasoning and tool loop."""
        # 1. Add user turn
        self.memory.add_message({"role": "user", "content": user_prompt})

        system_prompt = build_system_prompt(self.workspace, self.memory.get_all_notes())
        tool_schemas = self.tools.get_tool_schemas()
        tool_map = self.tools.get_tool_map()

        # Small models iterate up to 5 times for multi-step tasks
        max_steps = 5

        for step in range(max_steps):
            active_messages = self.memory.get_messages_for_llm(system_prompt)

            # Visual thinking status
            spinner_msg = "[bold cyan]⠋ Thinking...[/bold cyan]" if step == 0 else f"[bold cyan]⠋ Step {step+1}: Processing tool results...[/bold cyan]"
            start_time = time.time()
            chat_options = {
                "temperature": 0.2,
                "num_predict": 350,
            }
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

            elapsed_sec = time.time() - start_time
            msg = response.message
            content = msg.content or ""
            tool_calls = list(msg.tool_calls or [])

            # 2. Check for thinking / reasoning tags (<think>...</think>)
            thought, clean_content = extract_thinking(content)

            # If no native tool calls, check if small model generated tool JSON or pseudo-call in text
            if not tool_calls:
                fallback_tool, clean_content = extract_fallback_tool_call(clean_content, known_tools=list(tool_map.keys()))
                if fallback_tool:
                    tool_calls = [fallback_tool]

            # Display what the agent is thinking
            if thought:
                self.ui.show_thinking(thought, elapsed_sec=elapsed_sec)
            elif tool_calls and not thought:
                # Inferred thinking if model immediately called a tool without <think>
                first_name = tool_calls[0].get("name") if isinstance(tool_calls[0], dict) else tool_calls[0].function.name
                self.ui.show_thinking(f"Selected action '{first_name}' to address user request.", elapsed_sec=elapsed_sec)

            # Store assistant turn in conversation
            asst_record = {"role": "assistant", "content": clean_content}
            if tool_calls:
                serialized_calls = []
                for tc in tool_calls:
                    if isinstance(tc, dict):
                        serialized_calls.append({"function": {"name": tc["name"], "arguments": tc.get("arguments", {})}})
                    else:
                        serialized_calls.append(tc.model_dump(exclude_none=True))
                asst_record["tool_calls"] = serialized_calls

            self.memory.add_message(asst_record)

            # 3. If no tool calls, display final assistant answer
            if not tool_calls:
                if clean_content:
                    self.ui.show_assistant_message(clean_content)
                else:
                    self.ui.show_info("(Agent produced no content)")
                return

            # 4. Execute tool calls step-by-step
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
