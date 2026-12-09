"""Production memory orchestration: token-budgeted window, async compaction, and facts."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from chatbot.config import Settings
from chatbot.models.registry import ProviderRegistry
from chatbot.repositories.base import FactRecord, MemoryRepository, MessageRecord, SessionRecord
from chatbot.repositories.sqlalchemy_memory import estimate_tokens
from chatbot.utils.logging import get_logger

log = get_logger(__name__)

_THINK_TAG_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


def strip_thinking(text: str) -> str:
    """Removes internal <think> blocks so reasoning never pollutes summaries or memory."""
    return _THINK_TAG_RE.sub("", text).strip()


class MemoryService:
    """Manages multi-tenant sessions, token-budgeted context windows, and rolling compaction."""

    def __init__(
        self,
        repo: MemoryRepository,
        settings: Settings,
        providers: ProviderRegistry | None = None,
    ) -> None:
        self.repo = repo
        self.settings = settings
        self.providers = providers

    async def get_session(
        self, tenant_id: str, user_id: str, session_id: str, model: str = ""
    ) -> SessionRecord:
        return await self.repo.get_or_create_session(tenant_id, user_id, session_id, model=model)

    async def add_turn(
        self,
        tenant_id: str,
        session_id: str,
        role: str,
        content: str,
        tool_name: str | None = None,
        tool_calls: list[dict[str, Any]] | None = None,
    ) -> MessageRecord:
        clean_for_storage = strip_thinking(content) if role == "assistant" else content
        return await self.repo.append_message(
            tenant_id,
            session_id,
            MessageRecord(
                role=role,
                content=clean_for_storage,
                tool_name=tool_name,
                tool_calls=tool_calls,
                token_estimate=estimate_tokens(clean_for_storage),
            ),
        )

    async def build_context_messages(
        self,
        tenant_id: str,
        user_id: str,
        session_id: str,
        system_prompt: str,
        rag_context: str = "",
    ) -> list[dict[str, Any]]:
        """Assembles token-budgeted message list without bloating small or cloud context windows."""
        session = await self.repo.get_or_create_session(tenant_id, user_id, session_id)
        messages = await self.repo.get_messages(
            tenant_id, session_id, limit=max(self.settings.memory.max_history_turns * 3, 24)
        )

        llm_msgs: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
        used_tokens = estimate_tokens(system_prompt)

        if session.summary.strip():
            summary_block = f"CONVERSATION SUMMARY:\n{session.summary.strip()}"
            llm_msgs.append({"role": "system", "content": summary_block})
            used_tokens += estimate_tokens(summary_block)

        if rag_context.strip():
            rag_block = f"RETRIEVED KNOWLEDGE:\n{rag_context.strip()}"
            llm_msgs.append({"role": "system", "content": rag_block})
            used_tokens += estimate_tokens(rag_block)

        budget = self.settings.memory.max_context_tokens
        selected: list[dict[str, Any]] = []
        for msg in reversed(messages):
            tok = msg.token_estimate or estimate_tokens(msg.content)
            if selected and (used_tokens + tok > budget):
                break
            entry: dict[str, Any] = {"role": msg.role, "content": msg.content}
            if msg.tool_calls:
                entry["tool_calls"] = msg.tool_calls
            if msg.tool_name:
                entry["tool_name"] = msg.tool_name
            selected.append(entry)
            used_tokens += tok

        selected.reverse()
        llm_msgs.extend(selected)
        return llm_msgs

    async def maybe_compact(self, tenant_id: str, user_id: str, session_id: str) -> bool:
        """Compacts older turns into a concise rolling summary when history exceeds threshold."""
        if not self.settings.memory.auto_compact:
            return False
        max_turns = self.settings.memory.max_history_turns
        keep_last = self.settings.memory.compact_keep_last
        messages = await self.repo.get_messages(tenant_id, session_id, limit=max_turns * 4)
        if len(messages) <= max_turns:
            return False

        cutoff = max(0, len(messages) - keep_last)
        if cutoff == 0:
            return False

        to_compact = messages[:cutoff]
        session = await self.repo.get_or_create_session(tenant_id, user_id, session_id)
        new_summary = await self._summarize_turns(session.summary, to_compact)
        await self.repo.update_summary(
            tenant_id, session_id, new_summary, trim_oldest_count=cutoff
        )
        log.info("memory.compacted", session_id=session_id, compacted_count=cutoff)
        return True

    async def force_compact(self, tenant_id: str, user_id: str, session_id: str) -> bool:
        keep_last = self.settings.memory.compact_keep_last
        messages = await self.repo.get_messages(tenant_id, session_id, limit=200)
        if len(messages) <= keep_last:
            return False
        cutoff = len(messages) - keep_last
        session = await self.repo.get_or_create_session(tenant_id, user_id, session_id)
        new_summary = await self._summarize_turns(session.summary, messages[:cutoff])
        await self.repo.update_summary(
            tenant_id, session_id, new_summary, trim_oldest_count=cutoff
        )
        return True

    async def _summarize_turns(self, prev_summary: str, turns: list[MessageRecord]) -> str:
        lines: list[str] = []
        for t in turns:
            body = strip_thinking(t.content).replace("\n", " ").strip()
            if t.role == "tool":
                lines.append(f"- Tool({t.tool_name or 'tool'}): {body[:140]}")
            elif body:
                lines.append(f"- {t.role.capitalize()}: {body[:200]}")

        transcript = "\n".join(lines)
        if self.providers is not None:
            try:
                provider, model = self.providers.resolve(self.settings.llm.fast_model)
                prompt = (
                    "Merge the previous summary and new turns into <=6 concise bullet points "
                    "preserving user goals, key decisions, file paths, and facts. No filler.\n\n"
                    f"Previous summary:\n{prev_summary or '(none)'}\n\n"
                    f"New turns:\n{transcript}"
                )
                resp = await provider.chat(
                    messages=[{"role": "user", "content": prompt}],
                    model=model,
                    temperature=0.1,
                    max_tokens=220,
                )
                cleaned = strip_thinking(resp.text)
                if cleaned:
                    return cleaned[:1600]
            except Exception as exc:
                log.warning("memory.llm_compact_fallback", error=str(exc))

        combined = f"{prev_summary}\n{transcript}".strip()
        return combined[-1500:]

    # Facts & legacy migration
    async def set_fact(
        self, tenant_id: str, user_id: str, key: str, value: str, source: str = "user"
    ) -> None:
        await self.repo.set_fact(tenant_id, user_id, key, value, source=source)

    async def delete_fact(self, tenant_id: str, user_id: str, key: str) -> bool:
        return await self.repo.delete_fact(tenant_id, user_id, key)

    async def get_facts(self, tenant_id: str, user_id: str) -> dict[str, str]:
        return await self.repo.get_facts(tenant_id, user_id)

    async def search_facts(
        self, tenant_id: str, user_id: str, query: str, limit: int = 10
    ) -> list[FactRecord]:
        return await self.repo.search_facts(tenant_id, user_id, query, limit=limit)

    async def import_legacy_memory_json(
        self, path: Path, tenant_id: str = "default", user_id: str = "local-user"
    ) -> int:
        """Imports legacy v1 `memory.json` facts into the production memory repository."""
        if not path.exists():
            return 0
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return 0
        if not isinstance(data, dict):
            return 0
        notes = data.get("notes") or {}
        count = 0
        for k, v in notes.items():
            await self.set_fact(tenant_id, user_id, str(k), str(v), source="legacy_import")
            count += 1
        return count
