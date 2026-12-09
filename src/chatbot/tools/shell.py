"""Async sandboxed shell command execution tool."""

from __future__ import annotations

import asyncio
import contextlib
from pathlib import Path

_BLOCKED_PATTERNS = (
    "sudo ",
    "rm -rf /",
    "mkfs",
    "dd if=",
    ":(){",
    "chmod -r 777 /",
    "chown -r",
    "> /dev/",
    "mv /* /",
    "shutdown",
    "reboot",
)


class ShellTool:
    def __init__(self, workspace: Path, max_output_chars: int = 4000) -> None:
        self.workspace = Path(workspace).resolve()
        self.max_output_chars = max_output_chars

    def set_workspace(self, workspace: Path) -> None:
        self.workspace = Path(workspace).resolve()

    async def run_command(self, command: str, timeout: int = 15) -> str:
        if not command.strip():
            return "Error: Command cannot be empty."
        lower = command.lower()
        for pat in _BLOCKED_PATTERNS:
            if pat in lower:
                return f"Error: Blocked dangerous command pattern '{pat}'."

        clamped_timeout = max(1, min(int(timeout), 60))
        proc: asyncio.subprocess.Process | None = None
        try:
            proc = await asyncio.create_subprocess_shell(
                command,
                cwd=str(self.workspace),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout_b, stderr_b = await asyncio.wait_for(
                proc.communicate(), timeout=clamped_timeout
            )
            stdout = stdout_b.decode("utf-8", errors="replace").strip()
            stderr = stderr_b.decode("utf-8", errors="replace").strip()
            parts = [f"Exit: {proc.returncode}"]
            if stdout:
                parts.append(f"STDOUT:\n{stdout[:self.max_output_chars]}")
            if stderr:
                parts.append(f"STDERR:\n{stderr[:self.max_output_chars // 2]}")
            if not stdout and not stderr:
                parts.append("(no output)")
            return "\n\n".join(parts)
        except TimeoutError:
            if proc is not None:
                with contextlib.suppress(ProcessLookupError):
                    proc.kill()
            return f"Error: Command timed out after {clamped_timeout}s."
        except Exception as exc:
            return f"Error executing command: {exc}"
