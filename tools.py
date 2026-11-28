"""
Tool implementations and schema definitions for Mini Ollama Agent.
Optimized for 2B-4B models with strict, unambiguous schemas and robust error handling.
"""

from pathlib import Path
import subprocess
from typing import Any, Callable, Dict, List, Optional
import shlex

class ToolRegistry:
    def __init__(self, workspace: Path, memory_manager: Any):
        self.workspace = Path(workspace).resolve()
        self.memory_manager = memory_manager
        self.workspace.mkdir(parents=True, exist_ok=True)

    def set_workspace(self, path: Path):
        self.workspace = Path(path).resolve()
        self.workspace.mkdir(parents=True, exist_ok=True)

    def _safe_path(self, filename: str) -> Path:
        """Resolves path and ensures it stays strictly inside workspace."""
        path = (self.workspace / filename).resolve()
        if not path.is_relative_to(self.workspace):
            raise PermissionError(f"Access denied: Path '{filename}' resolves outside workspace.")
        return path

    def _resolve_file(self, filename: str) -> Optional[Path]:
        """
        Resolves a file path safely with case-insensitive and workspace-wide fallback.
        Handles common cases like 'readme.md' -> 'README.md'.
        """
        try:
            exact = self._safe_path(filename)
            if exact.exists() and exact.is_file():
                return exact

            # Check case-insensitively in same parent directory
            parent = exact.parent
            target_name = exact.name.lower()
            if parent.exists() and parent.is_dir():
                for p in parent.iterdir():
                    if p.is_file() and p.name.lower() == target_name:
                        return p

            # Fallback: search workspace recursively for matching filename
            ignored = {".git", ".venv", "__pycache__", "node_modules", ".cache"}
            for p in self.workspace.rglob("*"):
                if any(part in ignored for part in p.parts):
                    continue
                if p.is_file() and p.name.lower() == target_name:
                    return p
        except Exception:
            pass

        return None

    # Tools
    def list_files(self, directory: str = ".") -> str:
        """Lists files and folders inside the workspace directory."""
        try:
            target_dir = self._safe_path(directory)
            if not target_dir.is_dir():
                return f"Error: '{directory}' is not a directory."

            ignored_names = {".git", ".venv", "__pycache__", "node_modules", ".cache", ".idea", ".vscode"}
            entries = []

            for p in sorted(target_dir.iterdir()):
                if p.name in ignored_names or p.name.startswith("."):
                    continue
                rel_path = p.relative_to(self.workspace)
                if p.is_dir():
                    entries.append(f"📁 {rel_path}/")
                else:
                    size_kb = p.stat().st_size / 1024
                    entries.append(f"📄 {rel_path} ({size_kb:.1f} KB)")

            if not entries:
                return f"Directory '{directory}' is empty."
            return "\n".join(entries)
        except Exception as e:
            return f"Error listing directory: {e}"

    def read_file(self, filename: str, start_line: Any = 1, max_lines: Any = 150) -> str:
        """Reads content of a file within the workspace, with optional pagination and case-insensitive resolution."""
        try:
            # Safely parse numeric arguments from small models
            try:
                start_line = int(start_line)
            except (ValueError, TypeError):
                start_line = 1

            try:
                max_lines = int(max_lines)
            except (ValueError, TypeError):
                max_lines = 150

            # Resolve file with case-insensitive fallback
            path = self._resolve_file(filename)
            if not path or not path.exists():
                return f"Error: File '{filename}' not found in workspace."
            if not path.is_file():
                return f"Error: '{filename}' is a directory, not a file."

            rel_name = str(path.relative_to(self.workspace))

            # Read lines safely
            try:
                content = path.read_text(encoding="utf-8", errors="replace")
            except Exception as e:
                return f"Error reading file '{rel_name}': {e}"

            lines = content.splitlines()
            total_lines = len(lines)
            if total_lines == 0:
                return f"File '{rel_name}' is empty."

            start_idx = max(0, start_line - 1)
            end_idx = min(total_lines, start_idx + max_lines)
            selected_lines = lines[start_idx:end_idx]

            numbered = [f"{i+1:4d} | {line}" for i, line in enumerate(selected_lines, start=start_idx)]
            header = f"--- File: {rel_name} (lines {start_idx+1}-{end_idx} of {total_lines}) ---\n"
            footer = ""
            if end_idx < total_lines:
                footer = f"\n\n[Note: {total_lines - end_idx} more lines. Call read_file with start_line={end_idx+1} to continue.]"

            return header + "\n".join(numbered) + footer
        except Exception as e:
            return f"Error: {e}"

    def write_file(self, filename: str, content: str, overwrite: bool = False) -> str:
        """Creates or overwrites a file inside the workspace."""
        try:
            path = self._safe_path(filename)
            if path.exists() and not overwrite:
                return f"Warning: File '{filename}' already exists. Pass overwrite=True to replace it."

            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
            size_kb = path.stat().st_size / 1024
            return f"Success: File '{filename}' written ({size_kb:.1f} KB)."
        except Exception as e:
            return f"Error writing file: {e}"

    def edit_file(self, filename: str, search_text: str, replace_text: str) -> str:
        """Replaces an exact occurrence of search_text with replace_text in a file."""
        try:
            path = self._resolve_file(filename)
            if not path or not path.is_file():
                return f"Error: File '{filename}' not found in workspace."

            content = path.read_text(encoding="utf-8")
            if search_text not in content:
                return f"Error: search_text was not found in '{filename}'. Ensure exact match."

            occurrences = content.count(search_text)
            if occurrences > 1:
                return f"Warning: search_text matches {occurrences} times. Provide a more specific unique substring."

            new_content = content.replace(search_text, replace_text, 1)
            path.write_text(new_content, encoding="utf-8")
            return f"Success: Modified '{filename}' (1 replacement made)."
        except Exception as e:
            return f"Error editing file: {e}"

    def run_command(self, command: str) -> str:
        """Executes a shell command inside the workspace directory."""
        try:
            # Block dangerous interactive commands
            blocked = ["sudo", "rm -rf /", ":(){ :|:& };:"]
            for b in blocked:
                if b in command:
                    return f"Error: Command contains blocked substring '{b}'."

            result = subprocess.run(
                command,
                shell=True,
                cwd=str(self.workspace),
                capture_output=True,
                text=True,
                timeout=15,
            )

            stdout = result.stdout.strip()
            stderr = result.stderr.strip()
            code = result.returncode

            out_parts = [f"Exit Code: {code}"]
            if stdout:
                out_parts.append(f"STDOUT:\n{stdout[:1500]}")
            if stderr:
                out_parts.append(f"STDERR:\n{stderr[:1500]}")
            if not stdout and not stderr:
                out_parts.append("(Command produced no output)")

            return "\n\n".join(out_parts)
        except subprocess.TimeoutExpired:
            return "Error: Command timed out after 15 seconds."
        except Exception as e:
            return f"Error executing command: {e}"

    def remember_fact(self, key: str, fact: str) -> str:
        """Saves a persistent fact or user preference into long-term memory."""
        self.memory_manager.set_note(key, fact)
        return f"Saved fact '{key}' into long-term memory."

    def recall_facts(self, query: str = "") -> str:
        """Retrieves saved facts from long-term memory."""
        notes = self.memory_manager.get_all_notes()
        if not notes:
            return "No persistent memory notes found."
        if query:
            matches = {k: v for k, v in notes.items() if query.lower() in k.lower() or query.lower() in v.lower()}
            if not matches:
                return f"No memories matching query '{query}'."
            return "\n".join(f"- {k}: {v}" for k, v in matches.items())
        return "\n".join(f"- {k}: {v}" for k, v in notes.items())

    def get_tool_map(self) -> Dict[str, Callable]:
        return {
            "list_files": self.list_files,
            "read_file": self.read_file,
            "write_file": self.write_file,
            "edit_file": self.edit_file,
            "run_command": self.run_command,
            "remember_fact": self.remember_fact,
            "recall_facts": self.recall_facts,
        }

    def get_tool_schemas(self) -> List[Dict[str, Any]]:
        """OpenAPI-compliant tool schemas optimized for 2B-4B models."""
        return [
            {
                "type": "function",
                "function": {
                    "name": "list_files",
                    "description": "List files and subdirectories in the workspace.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "directory": {
                                "type": "string",
                                "description": "Subdirectory path to list (default is '.')."
                            }
                        },
                        "required": []
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "description": "Read file contents with line numbering and range limits.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "filename": {
                                "type": "string",
                                "description": "Relative path of file to read."
                            },
                            "start_line": {
                                "type": "integer",
                                "description": "First line number to read (default 1)."
                            },
                            "max_lines": {
                                "type": "integer",
                                "description": "Maximum number of lines to read (default 150)."
                            }
                        },
                        "required": ["filename"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "write_file",
                    "description": "Create a new file or overwrite an existing file in the workspace.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "filename": {
                                "type": "string",
                                "description": "Relative path of file to write."
                            },
                            "content": {
                                "type": "string",
                                "description": "Full text content to write."
                            },
                            "overwrite": {
                                "type": "boolean",
                                "description": "Set true to overwrite if file already exists."
                            }
                        },
                        "required": ["filename", "content"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "edit_file",
                    "description": "Replace an exact substring in a file with new content.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "filename": {
                                "type": "string",
                                "description": "Relative path of file to edit."
                            },
                            "search_text": {
                                "type": "string",
                                "description": "Exact text substring to find and replace."
                            },
                            "replace_text": {
                                "type": "string",
                                "description": "New replacement text."
                            }
                        },
                        "required": ["filename", "search_text", "replace_text"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "run_command",
                    "description": "Run a non-interactive shell command inside the workspace.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "command": {
                                "type": "string",
                                "description": "Bash command string to execute (e.g., 'python -m unittest')."
                            }
                        },
                        "required": ["command"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "remember_fact",
                    "description": "Store an important fact or user preference into long-term memory across sessions.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "key": {
                                "type": "string",
                                "description": "Identifier key for the fact (e.g. 'user_name', 'project_stack')."
                            },
                            "fact": {
                                "type": "string",
                                "description": "The information to remember."
                            }
                        },
                        "required": ["key", "fact"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "recall_facts",
                    "description": "Retrieve stored facts from long-term memory.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {
                                "type": "string",
                                "description": "Optional search term to filter remembered facts."
                            }
                        },
                        "required": []
                    }
                }
            }
        ]
