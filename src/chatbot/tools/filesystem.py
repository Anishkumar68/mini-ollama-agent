"""Workspace-jailed async filesystem & code search tools."""

from __future__ import annotations

import asyncio
import os
import re
from pathlib import Path

_IGNORED_DIRS = {
    ".git",
    ".venv",
    "__pycache__",
    "node_modules",
    ".cache",
    ".idea",
    ".vscode",
    "dist",
    "build",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
}


class WorkspaceFilesystemTools:
    """Strict workspace-confined filesystem operations."""

    def __init__(self, workspace: Path) -> None:
        self.workspace = Path(workspace).resolve()
        self.workspace.mkdir(parents=True, exist_ok=True)

    def set_workspace(self, workspace: Path) -> None:
        self.workspace = Path(workspace).resolve()
        self.workspace.mkdir(parents=True, exist_ok=True)

    def _safe_path(self, filename: str) -> Path:
        raw = Path(filename)
        candidate = (self.workspace / raw).resolve() if not raw.is_absolute() else raw.resolve()
        if not candidate.is_relative_to(self.workspace):
            raise PermissionError("Access denied: Path escapes configured workspace.")
        return candidate

    def _resolve_file(self, filename: str) -> Path | None:
        exact = self._safe_path(filename)
        if exact.exists() and exact.is_file():
            return exact

        parent = exact.parent
        target_lower = exact.name.lower()
        if parent.exists() and parent.is_dir():
            for p in parent.iterdir():
                if p.is_file() and p.name.lower() == target_lower:
                    return p

        for root, dirs, files in os.walk(self.workspace):
            dirs[:] = [d for d in dirs if d not in _IGNORED_DIRS and not d.startswith(".")]
            for fname in files:
                if fname.lower() == target_lower:
                    candidate = Path(root) / fname
                    if candidate.is_file():
                        return candidate
        return None

    @staticmethod
    def _is_binary(path: Path) -> bool:
        try:
            with open(path, "rb") as f:
                return b"\x00" in f.read(1024)
        except Exception:
            return True

    async def list_files(self, directory: str = ".") -> str:
        def _run() -> str:
            target = self._safe_path(directory)
            if not target.is_dir():
                return f"Error: '{directory}' is not a directory."
            entries: list[str] = []
            for p in sorted(target.iterdir()):
                if p.name in _IGNORED_DIRS:
                    continue
                if p.is_dir() and p.name.startswith(".") and p.name != ".":
                    continue
                rel = p.relative_to(self.workspace)
                if p.is_dir():
                    entries.append(f"📁 {rel}/")
                else:
                    size_kb = p.stat().st_size / 1024
                    entries.append(f"📄 {rel} ({size_kb:.1f} KB)")
            return "\n".join(entries) if entries else f"Directory '{directory}' is empty."

        try:
            return await asyncio.to_thread(_run)
        except Exception as exc:
            return f"Error listing directory: {exc}"

    async def read_file(self, filename: str, start_line: int = 1, max_lines: int = 150) -> str:
        def _run() -> str:
            path = self._resolve_file(filename)
            if not path or not path.exists():
                return f"Error: File '{filename}' not found."
            if not path.is_file():
                return f"Error: '{filename}' is a directory."
            if self._is_binary(path):
                return f"Error: '{filename}' appears to be binary."

            rel_name = str(path.relative_to(self.workspace))
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
            if not lines:
                return f"File '{rel_name}' is empty."

            s_idx = max(0, int(start_line) - 1)
            e_idx = min(len(lines), s_idx + max(1, min(int(max_lines), 300)))
            numbered = [f"{i + 1:4d} | {line}" for i, line in enumerate(lines[s_idx:e_idx], start=s_idx)]
            header = f"--- {rel_name} (lines {s_idx + 1}-{e_idx} of {len(lines)}) ---\n"
            footer = (
                f"\n[+{len(lines) - e_idx} more lines. Use start_line={e_idx + 1} to continue]"
                if e_idx < len(lines)
                else ""
            )
            return header + "\n".join(numbered) + footer

        try:
            return await asyncio.to_thread(_run)
        except Exception as exc:
            return f"Error reading file: {exc}"

    async def write_file(self, filename: str, content: str, overwrite: bool = False) -> str:
        def _run() -> str:
            path = self._safe_path(filename)
            if path.exists() and not overwrite:
                return f"Error: File '{filename}' exists. Set overwrite=True to replace."
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
            size_kb = path.stat().st_size / 1024
            return f"✓ Written '{filename}' ({size_kb:.1f} KB)"

        try:
            return await asyncio.to_thread(_run)
        except Exception as exc:
            return f"Error writing file: {exc}"

    async def edit_file(
        self,
        filename: str,
        old_str: str = "",
        new_str: str = "",
        search_text: str = "",
        replace_text: str = "",
    ) -> str:
        search = old_str or search_text
        replace = new_str or replace_text
        if not search:
            return "Error: Must provide old_str."

        def _run() -> str:
            path = self._resolve_file(filename)
            if not path or not path.is_file():
                return f"Error: File '{filename}' not found."
            text = path.read_text(encoding="utf-8")
            if search not in text:
                return f"Error: Text not found in '{filename}'."
            count = text.count(search)
            if count > 1:
                return f"Error: Text matches {count} times. Provide more context."
            path.write_text(text.replace(search, replace, 1), encoding="utf-8")
            return f"✓ Modified '{filename}' (1 replacement)"

        try:
            return await asyncio.to_thread(_run)
        except Exception as exc:
            return f"Error editing file: {exc}"

    async def search_code(self, query: str, directory: str = ".", max_results: int = 30) -> str:
        if not query.strip():
            return "Error: Search query cannot be empty."

        def _run() -> str:
            root_dir = self._safe_path(directory)
            if not root_dir.is_dir():
                return f"Error: '{directory}' is not a directory."
            pat = re.compile(re.escape(query), re.IGNORECASE)
            hits: list[str] = []
            for r, dirs, files in os.walk(root_dir):
                dirs[:] = [d for d in dirs if d not in _IGNORED_DIRS and not d.startswith(".")]
                for fname in sorted(files):
                    fpath = Path(r) / fname
                    if self._is_binary(fpath):
                        continue
                    try:
                        for lineno, line in enumerate(
                            fpath.read_text(encoding="utf-8", errors="replace").splitlines(), start=1
                        ):
                            if pat.search(line):
                                rel = fpath.relative_to(self.workspace)
                                hits.append(f"{rel}:{lineno}: {line.strip()[:160]}")
                                if len(hits) >= max_results:
                                    return "\n".join(hits) + f"\n[Truncated at {max_results} hits]"
                    except Exception:
                        continue
            return "\n".join(hits) if hits else f"No matches found for '{query}'."

        try:
            return await asyncio.to_thread(_run)
        except Exception as exc:
            return f"Error searching code: {exc}"
