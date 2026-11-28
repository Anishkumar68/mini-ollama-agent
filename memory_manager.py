"""
Memory and session manager for Mini Ollama Agent.
Handles short-term sliding window compaction, long-term memory notes, and session serialization.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional
import datetime

class MemoryManager:
    def __init__(self, base_dir: Path):
        self.base_dir = Path(base_dir).resolve()
        self.memory_file = self.base_dir / "memory.json"
        self.sessions_dir = self.base_dir / "sessions"
        self.sessions_dir.mkdir(parents=True, exist_ok=True)

        self.notes: Dict[str, str] = {}
        self.summary: str = ""
        self.history: List[Dict[str, Any]] = []
        self.settings: Dict[str, Any] = {
            "model": "llama3.2:latest",
            "workspace": str(self.base_dir),
            "max_history_turns": 8,
        }

        self.load()

    def load(self):
        """Loads state from memory.json if available."""
        if self.memory_file.exists():
            try:
                data = json.loads(self.memory_file.read_text(encoding="utf-8"))
                # Handle legacy format if memory.json was a flat list
                if isinstance(data, list):
                    self.history = data
                    self.notes = {}
                    self.summary = ""
                elif isinstance(data, dict):
                    self.notes = data.get("notes", {})
                    self.summary = data.get("summary", "")
                    self.history = data.get("history", [])
                    self.settings.update(data.get("settings", {}))
            except Exception as e:
                print(f"[Warning] Failed to load memory.json: {e}")
                self.history = []

    def save(self):
        """Persists current state to memory.json."""
        data = {
            "version": "2.0",
            "updated_at": datetime.datetime.now().isoformat(),
            "settings": self.settings,
            "notes": self.notes,
            "summary": self.summary,
            "history": self.history,
        }
        try:
            self.memory_file.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        except Exception as e:
            print(f"[Error] Failed to write memory.json: {e}")

    # Long-term Memory Notes
    def set_note(self, key: str, value: str):
        self.notes[key.strip()] = value.strip()
        self.save()

    def get_note(self, key: str) -> Optional[str]:
        return self.notes.get(key.strip())

    def delete_note(self, key: str) -> bool:
        if key in self.notes:
            del self.notes[key]
            self.save()
            return True
        return False

    def get_all_notes(self) -> Dict[str, str]:
        return dict(self.notes)

    # Chat History & Context Management
    def add_message(self, message: Dict[str, Any]):
        self.history.append(message)
        self.save()

    def clear_history(self):
        self.history = []
        self.summary = ""
        self.save()

    def get_messages_for_llm(self, system_prompt: str) -> List[Dict[str, Any]]:
        """
        Builds the active context window for small 2B-4B models.
        Includes system prompt, any compacted summary, and recent history.
        """
        llm_messages = [{"role": "system", "content": system_prompt}]

        if self.summary:
            llm_messages.append({
                "role": "system",
                "content": f"[Context from previous conversation]\n{self.summary}"
            })

        max_turns = self.settings.get("max_history_turns", 8)
        # Filter out old system prompts from history
        turns = [m for m in self.history if m.get("role") != "system"]

        # If history exceeds max_turns, auto-compact older turns
        if len(turns) > max_turns:
            self.compact_history(keep_last=max_turns)
            turns = [m for m in self.history if m.get("role") != "system"]

        llm_messages.extend(turns)
        return llm_messages

    def compact_history(self, keep_last: int = 6):
        """
        Compacts older turns into a rolling summary to prevent context overflow.
        """
        turns = [m for m in self.history if m.get("role") != "system"]
        if len(turns) <= keep_last:
            return

        older_turns = turns[:-keep_last]
        recent_turns = turns[-keep_last:]

        # Create bullet summary of older turns
        summary_lines = []
        for turn in older_turns:
            role = turn.get("role")
            content = turn.get("content", "")
            calls = turn.get("tool_calls", [])
            if role == "user":
                summary_lines.append(f"- User: {content[:100]}")
            elif role == "assistant" and content:
                summary_lines.append(f"- Agent: {content[:100]}")
            elif calls:
                names = [c.get("function", {}).get("name", "tool") for c in calls]
                summary_lines.append(f"- Agent used tools: {', '.join(names)}")

        new_summary_chunk = "\n".join(summary_lines)
        if self.summary:
            self.summary = f"{self.summary}\n{new_summary_chunk}"
            # Keep summary concise
            if len(self.summary) > 1000:
                self.summary = self.summary[-1000:]
        else:
            self.summary = new_summary_chunk

        self.history = recent_turns
        self.save()

    # Session Management
    def save_session(self, name: str) -> Path:
        """Saves current conversation into sessions/<name>.json."""
        session_file = self.sessions_dir / f"{name}.json"
        data = {
            "name": name,
            "saved_at": datetime.datetime.now().isoformat(),
            "summary": self.summary,
            "history": self.history,
        }
        session_file.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        return session_file

    def load_session(self, name: str) -> bool:
        """Loads a conversation from sessions/<name>.json."""
        session_file = self.sessions_dir / f"{name}.json"
        if not session_file.exists():
            return False
        try:
            data = json.loads(session_file.read_text(encoding="utf-8"))
            self.summary = data.get("summary", "")
            self.history = data.get("history", [])
            self.save()
            return True
        except Exception:
            return False

    def list_sessions(self) -> List[Dict[str, Any]]:
        """Lists all saved sessions."""
        sessions = []
        for p in self.sessions_dir.glob("*.json"):
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                sessions.append({
                    "name": p.stem,
                    "saved_at": data.get("saved_at", "Unknown"),
                    "messages_count": len(data.get("history", [])),
                })
            except Exception:
                continue
        return sorted(sessions, key=lambda x: x["saved_at"], reverse=True)
