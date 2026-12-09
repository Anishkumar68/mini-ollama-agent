"""
Tool implementations and schema definitions for Mini Ollama Agent.
Optimized for 2B-4B models with strict schemas and robust error handling.
"""

from pathlib import Path
import subprocess
import shlex
from typing import Any, Callable, Dict, List, Optional, Union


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
        try:
            path = (self.workspace / filename).resolve()
            # Check if path is within workspace (handles symlinks)
            if not str(path).startswith(str(self.workspace)):
                raise PermissionError(f"Access denied: Path escapes workspace.")
            return path
        except Exception as e:
            raise PermissionError(f"Invalid path: {e}")

    def _resolve_file(self, filename: str) -> Optional[Path]:
        """
        Resolves a file path safely with case-insensitive fallback.
        Optimized to avoid scanning entire workspace.
        """
        try:
            exact = self._safe_path(filename)
            if exact.exists() and exact.is_file():
                return exact

            # Case-insensitive check in same directory only (fast)
            parent = exact.parent
            if parent.exists() and parent.is_dir():
                target_name = exact.name.lower()
                for p in parent.iterdir():
                    if p.is_file() and p.name.lower() == target_name:
                        return p

            # Recursive fallback with proper directory pruning
            ignored_dirs = {".git", ".venv", "__pycache__", "node_modules", ".cache", ".idea", ".vscode", "dist", "build"}
            target_name = exact.name.lower()
            
            for root, dirs, files in self.workspace.walk():
                # Prune ignored directories (modifies dirs in-place to prevent descending)
                dirs[:] = [d for d in dirs if d not in ignored_dirs and not d.startswith('.')]
                
                # Check files in current directory
                if target_name in [f.lower() for f in files]:
                    for f in files:
                        if f.lower() == target_name:
                            candidate = root / f
                            if candidate.is_file():
                                return candidate
        except Exception:
            pass

        return None

    def _is_binary_file(self, path: Path) -> bool:
        """Detects if a file is binary by checking for null bytes."""
        try:
            with open(path, 'rb') as f:
                chunk = f.read(1024)
                return b'\x00' in chunk
        except Exception:
            return False

    # ============ TOOLS ============

    def list_files(self, directory: str = ".") -> str:
        """Lists files and folders inside the workspace directory."""
        try:
            target_dir = self._safe_path(directory)
            if not target_dir.is_dir():
                return f"Error: '{directory}' is not a directory."

            ignored_names = {"__pycache__", "node_modules", ".cache", ".idea", ".vscode", "dist", "build"}
            entries = []

            for p in sorted(target_dir.iterdir()):
                # Skip ignored directories, but allow hidden files like .env, .gitignore
                if p.name in ignored_names:
                    continue
                if p.is_dir() and p.name.startswith('.') and p.name != '.':
                    continue  # Skip hidden directories except current dir
                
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

    def read_file(self, filename: str, start_line: Union[int, str] = 1, max_lines: Union[int, str] = 150) -> str:
        """Reads file contents with line numbering and range limits."""
        try:
            # Parse numeric arguments
            try:
                start_line = int(start_line)
            except (ValueError, TypeError):
                start_line = 1

            try:
                max_lines = int(max_lines)
            except (ValueError, TypeError):
                max_lines = 150

            # Resolve file
            path = self._resolve_file(filename)
            if not path or not path.exists():
                return f"Error: File '{filename}' not found."
            if not path.is_file():
                return f"Error: '{filename}' is a directory."

            # Check for binary files
            if self._is_binary_file(path):
                return f"Error: '{filename}' appears to be a binary file. Cannot read as text."

            rel_name = str(path.relative_to(self.workspace))

            # Read file
            try:
                content = path.read_text(encoding="utf-8", errors="replace")
            except Exception as e:
                return f"Error reading file: {e}"

            lines = content.splitlines()
            total_lines = len(lines)
            
            if total_lines == 0:
                return f"File '{rel_name}' is empty."

            start_idx = max(0, start_line - 1)
            end_idx = min(total_lines, start_idx + max_lines)
            selected_lines = lines[start_idx:end_idx]

            numbered = [f"{i+1:4d} | {line}" for i, line in enumerate(selected_lines, start=start_idx)]
            header = f"--- {rel_name} (lines {start_idx+1}-{end_idx} of {total_lines}) ---\n"
            footer = ""
            
            if end_idx < total_lines:
                footer = f"\n[+{total_lines - end_idx} more lines. Use start_line={end_idx+1} to continue]"

            return header + "\n".join(numbered) + footer
        except Exception as e:
            return f"Error: {e}"

    def write_file(self, filename: str, content: str, overwrite: bool = False) -> str:
        """Creates or overwrites a file in the workspace."""
        try:
            path = self._safe_path(filename)
            
            if path.exists() and not overwrite:
                return f"Error: File '{filename}' exists. Set overwrite=True to replace."

            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
            size_kb = path.stat().st_size / 1024
            return f"✓ Written '{filename}' ({size_kb:.1f} KB)"
        except Exception as e:
            return f"Error writing file: {e}"

    def edit_file(self, filename: str, old_str: str = "", new_str: str = "", 
                  search_text: str = "", replace_text: str = "") -> str:
        """
        Replaces exact text in a file.
        Accepts both old_str/new_str and search_text/replace_text for compatibility.
        """
        try:
            # Normalize parameter names (support both conventions)
            search = old_str or search_text
            replace = new_str or replace_text
            
            if not search:
                return "Error: Must provide old_str or search_text parameter."

            path = self._resolve_file(filename)
            if not path or not path.is_file():
                return f"Error: File '{filename}' not found."

            content = path.read_text(encoding="utf-8")
            
            if search not in content:
                return f"Error: Text not found in '{filename}'. Ensure exact match."

            occurrences = content.count(search)
            if occurrences > 1:
                return f"Error: Text matches {occurrences} times. Provide more context for unique match."

            new_content = content.replace(search, replace, 1)
            path.write_text(new_content, encoding="utf-8")
            return f"✓ Modified '{filename}' (1 replacement)"
        except Exception as e:
            return f"Error editing file: {e}"

    def delete_file(self, filename: str) -> str:
        """Deletes a file from the workspace."""
        try:
            path = self._safe_path(filename)
            if not path.exists():
                return f"Error: File '{filename}' not found."
            if not path.is_file():
                return f"Error: '{filename}' is a directory. Use rmdir for directories."
            
            path.unlink()
            return f"✓ Deleted '{filename}'"
        except Exception as e:
            return f"Error deleting file: {e}"

    def run_command(self, command: str, timeout: int = 15) -> str:
        """Executes a shell command in the workspace directory."""
        try:
            # Enhanced security checks
            dangerous_patterns = [
                "sudo", "rm -rf /", "mkfs", "dd if=", ":(){", 
                "chmod -R 777 /", "chown -R", "> /dev/", "mv /* /"
            ]
            
            cmd_lower = command.lower()
            for pattern in dangerous_patterns:
                if pattern in cmd_lower:
                    return f"Error: Blocked dangerous command pattern '{pattern}'."

            # Parse timeout
            try:
                timeout = int(timeout)
            except (ValueError, TypeError):
                timeout = 15

            result = subprocess.run(
                command,
                shell=True,
                cwd=str(self.workspace),
                capture_output=True,
                text=True,
                timeout=timeout,
            )

            stdout = result.stdout.strip()
            stderr = result.stderr.strip()
            code = result.returncode

            parts = [f"Exit: {code}"]
            if stdout:
                parts.append(f"STDOUT:\n{stdout[:2000]}")
            if stderr:
                parts.append(f"STDERR:\n{stderr[:1000]}")
            if not stdout and not stderr:
                parts.append("(no output)")

            return "\n\n".join(parts)
        except subprocess.TimeoutExpired:
            return f"Error: Command timed out after {timeout}s."
        except Exception as e:
            return f"Error: {e}"

    def remember_fact(self, key: str, fact: str) -> str:
        """Saves a fact to long-term memory."""
        if not key or not fact:
            return "Error: Both key and fact are required."
        self.memory_manager.set_note(key.strip(), fact.strip())
        return f"✓ Saved '{key}' to memory."

    def recall_facts(self, query: str = "") -> str:
        """Retrieves facts from long-term memory."""
        notes = self.memory_manager.get_all_notes()
        if not notes:
            return "No memory notes found."
        
        if query:
            query_lower = query.lower()
            matches = {k: v for k, v in notes.items() 
                      if query_lower in k.lower() or query_lower in v.lower()}
            if not matches:
                return f"No memories matching '{query}'."
            return "\n".join(f"• {k}: {v}" for k, v in matches.items())
        
        return "\n".join(f"• {k}: {v}" for k, v in notes.items())

    def get_tool_map(self) -> Dict[str, Callable]:
        return {
            "list_files": self.list_files,
            "read_file": self.read_file,
            "write_file": self.write_file,
            "edit_file": self.edit_file,
            "delete_file": self.delete_file,
            "run_command": self.run_command,
            "remember_fact": self.remember_fact,
            "recall_facts": self.recall_facts,
        }

    def get_tool_schemas(self) -> List[Dict[str, Any]]:
        """Compact tool schemas optimized for small models."""
        return [
            {
                "type": "function",
                "function": {
                    "name": "list_files",
                    "description": "List files in workspace directory.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "directory": {"type": "string", "description": "Subdirectory path (default '.')."}
                        },
                        "required": []
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "description": "Read file contents with line numbers.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "filename": {"type": "string", "description": "File path to read."},
                            "start_line": {"type": "integer", "description": "Start line (default 1)."},
                            "max_lines": {"type": "integer", "description": "Max lines (default 150)."}
                        },
                        "required": ["filename"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "write_file",
                    "description": "Create or overwrite a file.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "filename": {"type": "string", "description": "File path to write."},
                            "content": {"type": "string", "description": "File content."},
                            "overwrite": {"type": "boolean", "description": "Overwrite if exists (default false)."}
                        },
                        "required": ["filename", "content"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "edit_file",
                    "description": "Replace exact text in a file.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "filename": {"type": "string", "description": "File path to edit."},
                            "old_str": {"type": "string", "description": "Text to find (must be unique)."},
                            "new_str": {"type": "string", "description": "Replacement text."}
                        },
                        "required": ["filename", "old_str", "new_str"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "delete_file",
                    "description": "Delete a file from workspace.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "filename": {"type": "string", "description": "File path to delete."}
                        },
                        "required": ["filename"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "run_command",
                    "description": "Execute shell command in workspace.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "command": {"type": "string", "description": "Shell command to run."},
                            "timeout": {"type": "integer", "description": "Timeout seconds (default 15)."}
                        },
                        "required": ["command"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "remember_fact",
                    "description": "Save fact to long-term memory.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "key": {"type": "string", "description": "Memory key."},
                            "fact": {"type": "string", "description": "Fact to remember."}
                        },
                        "required": ["key", "fact"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "recall_facts",
                    "description": "Retrieve facts from memory.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string", "description": "Optional search term."}
                        },
                        "required": []
                    }
                }
            }
        ]