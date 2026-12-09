"""High-speed async Agent Orchestrator with streaming, intent shortcut, parallel tools & stage timing."""

from __future__ import annotations

import asyncio
import datetime as dt
import hashlib
import time
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader

from chatbot.config import Settings
from chatbot.core.guardrails import GuardrailsEngine
from chatbot.core.intent import classify_intent
from chatbot.core.memory import MemoryService, strip_thinking
from chatbot.core.router import ModelRouter
from chatbot.core.security import AuthContext
from chatbot.models.base import ToolCallRequest
from chatbot.repositories.audit import DatabaseAuditRepository
from chatbot.repositories.base import AuditRecord, CacheRepository
from chatbot.utils.logging import get_logger
from chatbot.utils.metrics import (
    CACHE_OPERATIONS_TOTAL,
    CHAT_COST_USD_TOTAL,
    CHAT_LATENCY_SECONDS,
    CHAT_REQUESTS_TOTAL,
    CHAT_TOKENS_TOTAL,
    CHAT_TTFT_SECONDS,
    TOOL_CALLS_TOTAL,
    TOOL_LATENCY_SECONDS,
    estimate_cost_usd,
)

log = get_logger(__name__)


@dataclass
class AgentEvent:
    type: str  # thinking_delta | text_delta | tool_call | tool_result | error | done
    content: str = ""
    tool_name: str = ""
    tool_args: dict[str, Any] = field(default_factory=dict)
    is_error: bool = False
    meta: dict[str, Any] = field(default_factory=dict)


class AgentOrchestrator:
    """Async streaming agent loop with intent shortcuts, parallel tools, cache, and stage telemetry."""

    def __init__(
        self,
        settings: Settings,
        router: ModelRouter,
        memory: MemoryService,
        cache: CacheRepository,
        audit: DatabaseAuditRepository,
        guardrails: GuardrailsEngine,
        tool_registry: Any,
        retriever: Any | None = None,
    ) -> None:
        self.settings = settings
        self.router = router
        self.memory = memory
        self.cache = cache
        self.audit = audit
        self.guardrails = guardrails
        self.tools = tool_registry
        self.retriever = retriever

        prompts_dir = Path(__file__).resolve().parent.parent / "prompts"
        self.jinja = Environment(loader=FileSystemLoader(str(prompts_dir)), autoescape=False)

    def _render_system_prompt(self, facts: dict[str, str], mcp_names: list[str]) -> str:
        tmpl = self.jinja.get_template("system.j2")
        return tmpl.render(
            app_name=self.settings.app.name,
            workspace=str(self.settings.workspace_path),
            facts=facts,
            mcp_servers=mcp_names,
            rag_enabled=bool(self.retriever and self.settings.rag.enabled),
        )

    @staticmethod
    def _usage_key(tenant_id: str) -> str:
        day = dt.datetime.now(dt.UTC).strftime("%Y-%m-%d")
        return f"usage:{tenant_id}:{day}"

    async def run_stream(
        self,
        auth: AuthContext,
        session_id: str,
        user_prompt: str,
        model: str | None = None,
        provider: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        use_rag: bool = True,
        trace_id: str | None = None,
    ) -> AsyncIterator[AgentEvent]:
        req_start = time.perf_counter()
        trace = trace_id or uuid.uuid4().hex[:12]

        # Stage timing metrics (ms)
        embed_ms = 0.0
        retrieve_ms = 0.0
        embed_cache_hit = False
        prompt_build_ms = 0.0
        llm_ttft_ms: float | None = None
        llm_total_ms = 0.0
        tools_ms = 0.0

        # 1. Rate Limit Check
        rl = await self.cache.check_rate_limit(
            f"rl:{auth.tenant_id}:{auth.user_id}",
            max_requests=self.settings.security.rate_limit_rpm,
            window_sec=60,
        )
        if not rl.allowed:
            yield AgentEvent(
                type="error",
                content=f"Rate limit exceeded. Retry in {rl.reset_sec}s.",
                is_error=True,
            )
            return

        # 2. Daily Budget Check
        usage_key = self._usage_key(auth.tenant_id)
        snap = await self.cache.get_usage(usage_key)
        if (
            snap.tokens_used >= self.settings.security.daily_token_budget
            or snap.cost_usd >= self.settings.security.daily_cost_budget_usd
        ):
            yield AgentEvent(
                type="error",
                content="Daily tenant token or cost budget exceeded.",
                is_error=True,
            )
            return

        # 3. Input Guardrails & PII Redaction
        t_guard = time.perf_counter()
        guard = self.guardrails.check_input(user_prompt)
        guardrails_ms = round((time.perf_counter() - t_guard) * 1000.0, 2)
        if not guard.allowed:
            await self.audit.record(
                AuditRecord(
                    tenant_id=auth.tenant_id,
                    user_id=auth.user_id,
                    trace_id=trace,
                    event_type="guardrail_block",
                    status="blocked",
                    details={"reason": guard.reason},
                )
            )
            yield AgentEvent(type="error", content=guard.reason, is_error=True)
            return

        clean_prompt = guard.sanitized_text

        # 4. Fast Intent Shortcut (skip RAG & tools for greetings/small talk)
        t_intent = time.perf_counter()
        intent_res = classify_intent(clean_prompt)
        intent_ms = round((time.perf_counter() - t_intent) * 1000.0, 2)

        await self.memory.get_session(auth.tenant_id, auth.user_id, session_id)
        await self.memory.add_turn(auth.tenant_id, session_id, "user", clean_prompt)

        # 5. Optional Hybrid RAG Retrieval (skipped on greeting intent)
        rag_context = ""
        if (
            not intent_res.skip_rag
            and use_rag
            and self.retriever
            and self.settings.rag.enabled
        ):
            try:
                if hasattr(self.retriever, "retrieve_with_timing"):
                    hits, r_timing = await self.retriever.retrieve_with_timing(
                        auth.tenant_id, clean_prompt
                    )
                    embed_ms = r_timing.embed_ms
                    retrieve_ms = r_timing.retrieve_ms
                    embed_cache_hit = r_timing.cache_hit
                else:
                    t_ret = time.perf_counter()
                    hits = await self.retriever.retrieve(auth.tenant_id, clean_prompt)
                    retrieve_ms = round((time.perf_counter() - t_ret) * 1000.0, 2)
                if hits:
                    rag_context = "\n\n".join(
                        f"[{h.source_id} score={h.score:.3f}]\n{h.content}" for h in hits
                    )
            except Exception as exc:
                log.warning("rag.retrieve_failed", error=str(exc))

        t_pb = time.perf_counter()
        facts = (
            {}
            if intent_res.skip_rag
            else await self.memory.get_facts(auth.tenant_id, auth.user_id)
        )
        mcp_names = [] if intent_res.skip_tools else self.tools.get_mcp_server_names()
        system_prompt = self._render_system_prompt(facts, mcp_names)
        tool_schemas = [] if intent_res.skip_tools else self.tools.get_allowed_schemas(self.guardrails)
        prompt_build_ms += round((time.perf_counter() - t_pb) * 1000.0, 2)

        model_spec = self.router.select_model_spec(
            clean_prompt, requested_model=model, requested_provider=provider
        )
        ephemeral_custom = bool(base_url and base_url.strip())
        candidates = self.router.resolve_with_fallbacks(
            model_spec, custom_base_url=base_url, custom_api_key=api_key
        )

        # 6. Exact Response Cache (single-turn deterministic check when no tools & cache enabled)
        if self.settings.cache.enabled and not tool_schemas and not ephemeral_custom:
            cache_key = "resp:" + hashlib.sha256(
                f"{auth.tenant_id}:{model_spec}:{clean_prompt}:{rag_context}".encode()
            ).hexdigest()
            cached_ans = await self.cache.get(cache_key)
            if cached_ans:
                CACHE_OPERATIONS_TOTAL.labels(cache_type="response", result="hit").inc()
                await self.memory.add_turn(auth.tenant_id, session_id, "assistant", cached_ans)
                total_ms = round((time.perf_counter() - req_start) * 1000.0, 2)
                yield AgentEvent(type="text_delta", content=cached_ans)
                yield AgentEvent(
                    type="done",
                    meta={
                        "cached": True,
                        "intent": intent_res.intent,
                        "latency_ms": int(total_ms),
                        "stage_timings": {
                            "guardrails_ms": guardrails_ms,
                            "intent_ms": intent_ms,
                            "embed_ms": embed_ms,
                            "retrieve_ms": retrieve_ms,
                            "prompt_build_ms": prompt_build_ms,
                            "llm_ttft_ms": 0.0,
                            "llm_total_ms": 0.0,
                            "tools_ms": 0.0,
                            "total_ms": total_ms,
                        },
                    },
                )
                return
            CACHE_OPERATIONS_TOTAL.labels(cache_type="response", result="miss").inc()

        total_prompt_tokens = 0
        total_completion_tokens = 0
        final_model_used = model_spec
        final_provider_used = "unknown"

        try:
            # 7. Multi-step Tool & Reasoning Loop
            for _step in range(self.settings.agent.max_steps):
                t_ctx = time.perf_counter()
                messages = await self.memory.build_context_messages(
                    auth.tenant_id,
                    auth.user_id,
                    session_id,
                    system_prompt,
                    rag_context=rag_context,
                )
                prompt_build_ms += round((time.perf_counter() - t_ctx) * 1000.0, 2)

                text_buf: list[str] = []
                think_buf: list[str] = []
                tool_calls: list[ToolCallRequest] = []
                step_prompt_tok = 0
                step_comp_tok = 0
                ttft_recorded = False
                step_start = time.perf_counter()
                succeeded = False
                last_err: Exception | None = None

                for prov, resolved_model in candidates:
                    final_provider_used = prov.name
                    final_model_used = resolved_model
                    try:
                        async for chunk in prov.stream_chat(
                            messages=messages,
                            tools=tool_schemas or None,
                            model=resolved_model,
                            temperature=self.settings.llm.temperature,
                            max_tokens=self.settings.llm.max_tokens,
                        ):
                            if not ttft_recorded and (chunk.delta_text or chunk.delta_thinking):
                                ttft_recorded = True
                                ttft_s = time.perf_counter() - step_start
                                if llm_ttft_ms is None:
                                    llm_ttft_ms = round(ttft_s * 1000.0, 2)
                                CHAT_TTFT_SECONDS.labels(
                                    provider=prov.name, model=resolved_model
                                ).observe(ttft_s)

                            if chunk.delta_thinking:
                                think_buf.append(chunk.delta_thinking)
                                yield AgentEvent(type="thinking_delta", content=chunk.delta_thinking)

                            if chunk.delta_text:
                                text_buf.append(chunk.delta_text)
                                yield AgentEvent(type="text_delta", content=chunk.delta_text)

                            if chunk.tool_calls:
                                tool_calls.extend(chunk.tool_calls)

                            if chunk.done:
                                step_prompt_tok = chunk.prompt_tokens
                                step_comp_tok = chunk.completion_tokens

                        llm_total_ms += round((time.perf_counter() - step_start) * 1000.0, 2)
                        succeeded = True
                        break
                    except Exception as exc:
                        last_err = exc
                        log.warning(
                            "llm.provider_error",
                            provider=prov.name,
                            model=resolved_model,
                            error=str(exc),
                        )
                        text_buf.clear()
                        think_buf.clear()
                        tool_calls.clear()

                if not succeeded:
                    CHAT_REQUESTS_TOTAL.labels(
                        provider=final_provider_used,
                        model=final_model_used,
                        status="error",
                        tenant_id=auth.tenant_id,
                    ).inc()
                    yield AgentEvent(
                        type="error",
                        content=f"All configured LLM providers failed: {last_err}",
                        is_error=True,
                    )
                    return

                total_prompt_tokens += step_prompt_tok
                total_completion_tokens += step_comp_tok

                raw_text = "".join(text_buf)
                clean_text = self.guardrails.check_output(strip_thinking(raw_text))

                if (
                    not tool_calls
                    and clean_text.startswith("{")
                    and '"name"' in clean_text
                    and '"parameters"' in clean_text
                ):
                    await self.memory.add_turn(
                        auth.tenant_id,
                        session_id,
                        "user",
                        "Do not output raw JSON text for tool calls. Invoke the tool properly or answer directly.",
                    )
                    continue

                serialized_calls = [
                    {
                        "id": tc.id,
                        "function": {
                            "name": tc.name,
                            "arguments": self.tools.normalize_args(tc.name, tc.arguments),
                        },
                    }
                    for tc in tool_calls
                ]

                await self.memory.add_turn(
                    auth.tenant_id,
                    session_id,
                    "assistant",
                    clean_text,
                    tool_calls=serialized_calls or None,
                )

                if not tool_calls:
                    break

                # Execute tools (parallel when enabled)
                t_tools_start = time.perf_counter()
                sem = asyncio.Semaphore(max(1, self.settings.agent.max_concurrent_tools))

                async def _exec_one(
                    tc: ToolCallRequest, sem_lock: asyncio.Semaphore = sem
                ) -> tuple[ToolCallRequest, dict[str, Any], str, bool]:
                    norm_args = self.tools.normalize_args(tc.name, tc.arguments)
                    t0 = time.perf_counter()
                    source = "mcp" if tc.name.startswith("mcp__") else "native"

                    if not self.guardrails.is_tool_allowed(tc.name):
                        TOOL_CALLS_TOTAL.labels(
                            tool_name=tc.name, source=source, status="blocked"
                        ).inc()
                        return tc, norm_args, f"Error: Tool '{tc.name}' is not in the allowlist.", True

                    if self.guardrails.requires_approval(tc.name):
                        TOOL_CALLS_TOTAL.labels(
                            tool_name=tc.name, source=source, status="approval_required"
                        ).inc()
                        return (
                            tc,
                            norm_args,
                            f"Error: Tool '{tc.name}' requires explicit human approval.",
                            True,
                        )

                    async with sem_lock:
                        result_str, is_err = await self.tools.execute(
                            tc.name, norm_args, tenant_id=auth.tenant_id, user_id=auth.user_id
                        )

                    TOOL_LATENCY_SECONDS.labels(tool_name=tc.name, source=source).observe(
                        time.perf_counter() - t0
                    )
                    TOOL_CALLS_TOTAL.labels(
                        tool_name=tc.name, source=source, status="error" if is_err else "ok"
                    ).inc()
                    return tc, norm_args, result_str, is_err

                for tc in tool_calls:
                    yield AgentEvent(
                        type="tool_call",
                        tool_name=tc.name,
                        tool_args=self.tools.normalize_args(tc.name, tc.arguments),
                    )

                if self.settings.agent.parallel_tool_calls and len(tool_calls) > 1:
                    results = await asyncio.gather(*[_exec_one(tc) for tc in tool_calls])
                else:
                    results = [await _exec_one(tc) for tc in tool_calls]

                tools_ms += round((time.perf_counter() - t_tools_start) * 1000.0, 2)

                for tc, norm_args, result_str, is_err in results:
                    yield AgentEvent(
                        type="tool_result",
                        tool_name=tc.name,
                        tool_args=norm_args,
                        content=result_str,
                        is_error=is_err,
                    )
                    await self.memory.add_turn(
                        auth.tenant_id,
                        session_id,
                        "tool",
                        result_str,
                        tool_name=tc.name,
                    )
                    await self.audit.record(
                        AuditRecord(
                            tenant_id=auth.tenant_id,
                            user_id=auth.user_id,
                            trace_id=trace,
                            event_type="tool_execution",
                            resource=tc.name,
                            status="error" if is_err else "ok",
                            details={"args": norm_args},
                        )
                    )
        finally:
            if ephemeral_custom:
                for prov, _ in candidates:
                    await prov.close()

        # 8. Compaction, usage accounting & structured stage timing log
        await self.memory.maybe_compact(auth.tenant_id, auth.user_id, session_id)

        total_tokens = total_prompt_tokens + total_completion_tokens
        cost_usd = estimate_cost_usd(final_model_used, total_prompt_tokens, total_completion_tokens)
        await self.cache.increment_usage(usage_key, total_tokens, cost_usd)

        elapsed = time.perf_counter() - req_start
        total_ms = round(elapsed * 1000.0, 2)

        stage_timings = {
            "guardrails_ms": guardrails_ms,
            "intent_ms": intent_ms,
            "embed_ms": embed_ms,
            "embed_cache_hit": embed_cache_hit,
            "retrieve_ms": retrieve_ms,
            "prompt_build_ms": round(prompt_build_ms, 2),
            "llm_ttft_ms": llm_ttft_ms,
            "llm_total_ms": round(llm_total_ms, 2),
            "tools_ms": round(tools_ms, 2),
            "total_ms": total_ms,
        }

        log.info(
            "chat.pipeline_timing",
            trace_id=trace,
            session_id=session_id,
            intent=intent_res.intent,
            provider=final_provider_used,
            model=final_model_used,
            **stage_timings,
        )

        CHAT_LATENCY_SECONDS.labels(provider=final_provider_used, model=final_model_used).observe(
            elapsed
        )
        CHAT_REQUESTS_TOTAL.labels(
            provider=final_provider_used,
            model=final_model_used,
            status="ok",
            tenant_id=auth.tenant_id,
        ).inc()
        CHAT_TOKENS_TOTAL.labels(
            provider=final_provider_used,
            model=final_model_used,
            direction="input",
            tenant_id=auth.tenant_id,
        ).inc(total_prompt_tokens)
        CHAT_TOKENS_TOTAL.labels(
            provider=final_provider_used,
            model=final_model_used,
            direction="output",
            tenant_id=auth.tenant_id,
        ).inc(total_completion_tokens)
        if cost_usd > 0:
            CHAT_COST_USD_TOTAL.labels(
                provider=final_provider_used, model=final_model_used, tenant_id=auth.tenant_id
            ).inc(cost_usd)

        await self.audit.record(
            AuditRecord(
                tenant_id=auth.tenant_id,
                user_id=auth.user_id,
                trace_id=trace,
                event_type="chat_turn",
                resource=final_model_used,
                status="ok",
                cost_usd=cost_usd,
                details={
                    "session_id": session_id,
                    "intent": intent_res.intent,
                    "prompt_tokens": total_prompt_tokens,
                    "completion_tokens": total_completion_tokens,
                    "stage_timings": stage_timings,
                },
            )
        )

        yield AgentEvent(
            type="done",
            meta={
                "trace_id": trace,
                "intent": intent_res.intent,
                "provider": final_provider_used,
                "model": final_model_used,
                "prompt_tokens": total_prompt_tokens,
                "completion_tokens": total_completion_tokens,
                "cost_usd": round(cost_usd, 6),
                "latency_ms": int(total_ms),
                "stage_timings": stage_timings,
            },
        )
