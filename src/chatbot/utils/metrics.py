"""Prometheus metrics, SLO telemetry (TTFT, TPS, cost), and optional OTel hooks."""

from __future__ import annotations

from prometheus_client import Counter, Histogram, generate_latest

CHAT_REQUESTS_TOTAL = Counter(
    "chatbot_requests_total",
    "Total chat requests",
    ["provider", "model", "status", "tenant_id"],
)

CHAT_TTFT_SECONDS = Histogram(
    "chatbot_ttft_seconds",
    "Time to first token in seconds",
    ["provider", "model"],
    buckets=(0.05, 0.1, 0.25, 0.5, 0.8, 1.5, 3.0, 5.0, 10.0),
)

CHAT_LATENCY_SECONDS = Histogram(
    "chatbot_request_latency_seconds",
    "End-to-end chat turn latency in seconds",
    ["provider", "model"],
    buckets=(0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 25.0, 60.0),
)

CHAT_TOKENS_TOTAL = Counter(
    "chatbot_tokens_total",
    "Total LLM tokens consumed",
    ["provider", "model", "direction", "tenant_id"],
)

CHAT_COST_USD_TOTAL = Counter(
    "chatbot_cost_usd_total",
    "Estimated LLM cost in USD",
    ["provider", "model", "tenant_id"],
)

TOOL_CALLS_TOTAL = Counter(
    "chatbot_tool_calls_total",
    "Tool and MCP invocations",
    ["tool_name", "source", "status"],
)

TOOL_LATENCY_SECONDS = Histogram(
    "chatbot_tool_latency_seconds",
    "Tool execution latency in seconds",
    ["tool_name", "source"],
    buckets=(0.005, 0.02, 0.05, 0.1, 0.5, 1.0, 5.0, 15.0),
)

CACHE_OPERATIONS_TOTAL = Counter(
    "chatbot_cache_operations_total",
    "Cache hit/miss counters",
    ["cache_type", "result"],
)

# Rough per-1M-token USD pricing table for cost estimation (input, output)
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "claude-3-5-sonnet": (3.00, 15.00),
    "claude-3-5-haiku": (0.80, 4.00),
    "gemini-2.5-flash": (0.15, 0.60),
    "gemini-2.5-pro": (1.25, 10.00),
}


def estimate_cost_usd(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    """Estimates USD cost for cloud models; returns 0.0 for local models."""
    lower = model.lower()
    for key, (in_rate, out_rate) in MODEL_PRICING_PER_1M.items():
        if key in lower:
            return (prompt_tokens * in_rate + completion_tokens * out_rate) / 1_000_000.0
    return 0.0


def render_prometheus_metrics() -> bytes:
    """Renders Prometheus exposition payload."""
    return generate_latest()
