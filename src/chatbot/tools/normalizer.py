"""Small-model tool argument & alias normalizer (preserved & hardened from legacy agent.py)."""

from __future__ import annotations

import json
import re
from typing import Any


def normalize_tool_args(name: str, raw_args: Any) -> dict[str, Any]:
    """Parses stringified JSON/single-quoted dicts and normalizes common parameter aliases."""
    args: dict[str, Any] = {}

    if isinstance(raw_args, str):
        raw_str = raw_args.strip()
        if not raw_str:
            args = {}
        else:
            try:
                parsed = json.loads(raw_str)
                args = parsed if isinstance(parsed, dict) else {"raw_input": parsed}
            except Exception:
                try:
                    parsed = json.loads(raw_str.replace("'", '"'))
                    args = parsed if isinstance(parsed, dict) else {"raw_input": parsed}
                except Exception:
                    match = re.search(r"\{.*\}", raw_str, re.DOTALL)
                    if match:
                        try:
                            parsed = json.loads(match.group(0).replace("'", '"'))
                            args = parsed if isinstance(parsed, dict) else {"raw_input": raw_str}
                        except Exception:
                            args = {"raw_input": raw_str}
                    else:
                        args = {"raw_input": raw_str}
    elif isinstance(raw_args, dict):
        args = dict(raw_args)

    def _map_alias(target_key: str, aliases: list[str]) -> None:
        if target_key not in args:
            for alias in aliases:
                if alias in args:
                    args[target_key] = args.pop(alias)
                    return

    _map_alias("filename", ["file_name", "file", "path", "file_path", "name"])
    _map_alias("command", ["cmd", "shell_cmd", "bash", "script"])
    _map_alias("content", ["text", "body", "data", "new_content", "file_content"])
    _map_alias("old_str", ["search", "old_text", "find", "original", "target", "search_text"])
    _map_alias("new_str", ["replace", "new_text", "replacement", "new", "substitute", "replace_text"])
    _map_alias("query", ["q", "search_query", "term", "keyword"])
    _map_alias("url", ["uri", "link", "href"])

    for key in ("start_line", "max_lines", "timeout", "top_k"):
        if key in args:
            try:
                args[key] = int(args[key])
            except (ValueError, TypeError):
                if key == "start_line":
                    args[key] = 1
                elif key == "max_lines":
                    args[key] = 150
                elif key == "timeout":
                    args[key] = 15
                elif key == "top_k":
                    args[key] = 5

    return args
