# ⚡ GenAI Chatbot — Production-Ready Boilerplate & Architecture Plan

> **Status:** `IN IMPLEMENTATION (PHASE 1+)`  
> **Locked Stack Decisions:**
> - **Local-First Fast Runtime + Production Memory/Data Plane**: Zero-config local-first LLM default (`Ollama` / direct cloud SDKs) paired with production-safe memory & retrieval (`PostgreSQL` + `pgvector` / `tsvector` FTS and/or `Qdrant` native hybrid dense+sparse + `Redis` — **no fragile in-memory BM25**, plus clean repository interfaces for single-node dev fallback).
> - **Zero-Build Web UI**: Fast, low-footprint **HTML + Tailwind + SSE** Web Chat UI served directly by FastAPI (zero Node/Vite build step) alongside the Rich streaming CLI.

---

## 1. Design Philosophy: Production-First, Interface-Driven

To avoid fragile "local-only" bottlenecks (single-writer SQLite, file-locked embedded vectors, in-process caches, unauthenticated endpoints), this boilerplate is architected around **stateless horizontal scaling** and **real repository abstractions**:

1. **Stateless API Tier + Hardened Stateful Data Plane**: API replicas hold zero local state—sessions, memory, vector indexes, caches, rate limits, and audit logs live in **PostgreSQL**, **Redis**, and **Qdrant** (or `pgvector`).
2. **Real Repository Interfaces (Zero Lock-In)**: Core subsystems depend on strict Python `Protocol` / ABC interfaces (`LLMProvider`, `MemoryRepository`, `VectorStoreRepository`, `CacheRepository`, `EmbeddingProvider`), backed by production drivers (`Postgres`, `Redis`, `Qdrant`, direct SDKs) with an optional `dev` profile for offline unit/local testing.
3. **Direct SDKs on the Hot Path**: Official async provider SDKs (`openai`, `anthropic`, `google-genai`, `ollama`) over pooled HTTP/2 `httpx` clients—avoiding proxy/wrapper latency and version churn.
4. **Security, Tenancy & Governance Built-In**: Tenant isolation (`tenant_id`), JWT/API-key auth, Redis-backed rate limits & token/cost budgets, PII redaction, prompt-injection guardrails, MCP sandboxing, and immutable audit logs.
5. **Full Observability & SLO Driven**: OpenTelemetry traces, Prometheus `/metrics`, structured JSON logs (`structlog`), and load-testing suites measuring **TTFT**, **TPS**, **p95 latency**, **error rate**, and **cost per conversation**.

---

## 2. Production Topology

```mermaid
flowchart TB
    subgraph Edge["Clients & Ingress (TLS / Proxy: Buffering Off)"]
        WebUI["Web Chat UI (SSE / WS)"]
        CLI["Rich Streaming CLI"]
        Channels["Slack / WhatsApp / CRM Webhooks"]
        API["REST / SSE / WS Consumers"]
    end

    subgraph AppTier["Stateless FastAPI Replicas (Non-Root Containers)"]
        Auth["AuthN/AuthZ (JWT / API Key) & Tenant Context"]
        RL["Redis Rate Limiter & Token/Cost Quota"]
        Guard["Input/Output Guardrails & PII Redaction"]
        Orch["Async Agent Loop (Streaming + Parallel Tools)"]
        Router["Fast / Primary Model Tier Router"]
        MCP["Sandboxed MCP Client Pool (stdio / streamable-http)"]
        RAG["Hybrid RAG Retriever + Rerank Hook"]
    end

    subgraph DataPlane["Production Stateful Services"]
        PG[("PostgreSQL + Alembic\n(Sessions, Memory, Facts, Audit, Quotas)")]
        Redis[("Redis\n(Shared Cache, Rate Limits, Locks)")]
        Qdrant[("Qdrant (or pgvector)\n(Hybrid Dense + Sparse BM25 Vectors)")]
        Embed["Dedicated Embedding Service\n(TEI / ONNX Worker / Cloud API)"]
    end

    subgraph Providers["LLM & External Ecosystem"]
        Cloud["OpenAI / Anthropic / Gemini (Direct Async SDKs)"]
        SelfHosted["vLLM / Ollama (Internal Inference)"]
        ExtMCP["External MCP Servers (Timeout + Allowlist)"]
    end

    subgraph Obs["Observability & Ops"]
        OTel["OTel Collector / Langfuse / Prometheus"]
    end

    Edge --> Auth --> RL --> Guard --> Orch
    Orch <--> Router
    Orch <--> PG
    Orch <--> Redis
    Orch <--> RAG <--> Qdrant
    RAG <--> Embed
    Orch <--> MCP <--> ExtMCP
    Router <--> Cloud
    Router <--> SelfHosted
    AppTier --> OTel
```

---

## 3. Production Tech Stack

| Layer | Production Stack | Local / Edge Profile | Rationale & Production Guarantees |
| --- | --- | --- | --- |
| **Runtime & Packaging** | Python `3.12+` + `uv` | Same | Reproducible lockfile (`uv.lock`), fast builds, strict typing |
| **API & Streaming** | `FastAPI` + `Uvicorn` (`uvloop`) | Same | Async SSE (`X-Accel-Buffering: no`, heartbeats), WebSockets, graceful `SIGTERM` drain |
| **Config & Secrets** | `Pydantic v2` + `pydantic-settings` + `PyYAML` | `.env` + `chatbot.yaml` | Schema-validated config; Cloud Secret Manager / Vault env injection |
| **LLM Hot Path** | Direct Async SDKs: `openai`, `anthropic`, `google-genai`, `httpx` | `ollama` (local/vLLM) | No middleman latency (`litellm` avoided on hot path); circuit breakers & fallback chains |
| **Relational DB & Migrations** | **PostgreSQL 16** (`SQLAlchemy 2.0` async + `asyncpg`) + **Alembic** | `aiosqlite` (dev/tests only) | Multi-replica safe, ACID transactions, tenant isolation, schema migrations, backups |
| **Vector DB & Hybrid RAG** | **Qdrant** (dense + sparse BM25 native hybrid) or **`pgvector` + Postgres FTS** | In-memory/Qdrant container | Multi-replica consistency, scalable hybrid search, metadata filtering by `tenant_id` |
| **Embeddings** | Dedicated **TEI / vLLM / Cloud Embedding API** or isolated **ONNX `fastembed`** worker | Same / `ollama` | Decouples heavy CPU/GPU inference from API event loop; versioned index migrations |
| **Cache, Quotas & Rate Limits** | **Redis 7+** (`redis.asyncio`) | In-memory fake/local Redis | Shared across all replicas for exact/semantic cache, token buckets & cost budgets |
| **MCP Layer** | Official `mcp` Python SDK (`ClientSession`, `FastMCP`) | Same | `stdio` & `streamable-http` with strict timeouts, payload caps, allowlists & circuit breakers |
| **Auth, Tenancy & Security** | JWT (`PyJWT`) + Scoped API Keys + RBAC + Audit Logs | Dev API key bypass opt-in | Strict `tenant_id` scoping across DB, Redis, Qdrant, tools, and logs |
| **Guardrails & PII** | Prompt-injection classifier/heuristics, tool allowlists, PII redactor | Same | Prevents data exfiltration, enforces approval policies & retention rules |
| **Observability** | `structlog` (JSON) + **OpenTelemetry** + **Prometheus** (`/metrics`) + **Langfuse** hook | Pretty console logs | End-to-end trace IDs, TTFT, TPS, p95 latency, cost/conversation, error budgets |
| **Testing & Load Evals** | `pytest`, `pytest-asyncio`, `respx`, `locust` / `k6` | Same | Unit, integration, multi-turn conversation, grounding regression & SLO load tests |
| **Containers & CI/CD** | Multi-stage non-root `Dockerfile`, `docker-compose.yml`, Cloud Run, GitHub Actions | Same | `HEALTHCHECK`, `pip-audit`/`trivy`, ruff/mypy/pytest gates, SSE proxy timeouts |

---

## 4. Target Project Structure

```text
BITdiff/
├── pyproject.toml                  # uv dependencies, ruff, mypy, pytest config
├── alembic.ini                     # Alembic DB migration configuration
├── chatbot.yaml                    # Typed operational config (models, routing, MCP, RAG, SLOs)
├── .env.example                    # Environment variables & secret placeholders
├── .gitignore
├── README.md                       # Architecture plan, stack & operations guide
│
├── alembic/                        # PostgreSQL schema & embedding-metadata migrations
│   ├── env.py
│   └── versions/
│
├── src/
│   └── chatbot/
│       ├── __init__.py
│       ├── main.py                 # Entrypoint: `api`, `cli`, `worker`, `mcp-server`, `migrate`
│       ├── config.py               # Pydantic v2 settings (YAML + env + secret masking)
│       │
│       ├── repositories/           # Strict repository interfaces & production backends
│       │   ├── base.py             # Protocols: MemoryRepo, VectorRepo, CacheRepo, AuditRepo
│       │   ├── postgres_memory.py  # SQLAlchemy async + asyncpg (sessions, turns, facts, budgets)
│       │   ├── sqlite_memory.py    # Dev/test-only single-node fallback
│       │   ├── qdrant_vector.py    # Qdrant hybrid (dense + sparse BM25) tenant-scoped store
│       │   ├── pgvector_store.py   # Optional Postgres pgvector + tsvector hybrid store
│       │   ├── redis_cache.py      # Shared Redis cache, distributed rate limiter & cost tracker
│       │   └── audit.py            # Postgres + structured audit log writer
│       │
│       ├── core/                   # Async agent orchestration & governance
│       │   ├── agent.py            # Streaming ReAct loop, parallel tool calls, circuit breakers
│       │   ├── router.py           # Fast vs Primary model routing & provider fallback chain
│       │   ├── memory.py           # Sliding window, token budgeter, async LLM compaction
│       │   ├── guardrails.py       # Prompt-injection checks, PII redaction, output moderation
│       │   └── security.py         # JWT/API-key auth, RBAC, tenant context, secret scrubbing
│       │
│       ├── models/                 # Direct async LLM & Embedding SDK adapters
│       │   ├── base.py             # LLMProvider & EmbeddingProvider protocols + StreamEvent
│       │   ├── openai_provider.py  # Official async OpenAI / OpenAI-compatible (vLLM, Groq)
│       │   ├── anthropic_provider.py
│       │   ├── gemini_provider.py
│       │   ├── ollama_provider.py  # Local / internal Ollama inference + <think> stream parser
│       │   └── embeddings.py       # Dedicated TEI / OpenAI / isolated ONNX fastembed pool
│       │
│       ├── tools/                  # Sandboxed native tools
│       │   ├── registry.py         # Schema registry, tenant allowlists, parallel dispatcher
│       │   ├── normalizer.py       # Argument & alias normalization for small/edge models
│       │   ├── filesystem.py       # Workspace-jailed read/write/edit/search tools
│       │   ├── shell.py            # Sandboxed command runner (allowlist, timeout, output cap)
│       │   ├── web.py              # SSRF-safe async HTTP fetch & web search
│       │   └── memory_tools.py     # Tenant-scoped remember_fact, recall_facts, search_kb
│       │
│       ├── mcp/                    # Hardened Model Context Protocol layer
│       │   ├── client.py           # MCPClientManager (stdio + streamable-http, pooling, health)
│       │   ├── sandbox.py          # Per-server tool allowlists, timeouts, payload limits, retries
│       │   ├── adapter.py          # Namespaced MCP -> ToolRegistry bridge
│       │   └── server.py           # Optional FastMCP server exposing chatbot tools & RAG
│       │
│       ├── pipelines/              # Production RAG ingestion & retrieval
│       │   ├── ingest.py           # Content-hashed incremental ingestion & versioned re-indexing
│       │   ├── chunker.py          # Token & structure-aware chunking
│       │   └── retriever.py        # Hybrid dense+sparse retrieval + optional reranker + ACL filter
│       │
│       ├── prompts/                # Versioned Jinja2 prompt templates
│       │   ├── system.j2
│       │   ├── compaction.j2
│       │   └── safety.j2
│       │
│       ├── integrations/           # FastAPI gateway & external channel adapters
│       │   ├── api_server.py       # FastAPI (/v1/chat/stream SSE, /v1/ws, /health/live, /health/ready, /metrics)
│       │   ├── sse.py              # Proxy-safe SSE formatter (keepalive pings, X-Accel-Buffering: no)
│       │   ├── slack.py            # Verified Slack Events webhook adapter
│       │   ├── whatsapp.py         # Signature-verified WhatsApp/Twilio adapter
│       │   └── webhooks.py         # HMAC-signed outbound/inbound CRM & order API hooks
│       │
│       ├── handlers/               # Custom domain workflow & tool approval handlers
│       │   ├── base.py
│       │   └── actions.py
│       │
│       ├── ui/
│       │   ├── cli.py              # Upgraded Rich + prompt_toolkit streaming CLI
│       │   └── web/                # Production Web Chat UI (streaming SSE, tool/MCP inspector, auth)
│       │
│       └── utils/
│           ├── logging.py          # structlog JSON logging with trace_id & tenant_id
│           ├── metrics.py          # OTel + Prometheus (TTFT, TPS, p95, cost, cache hits)
│           └── lifecycle.py        # Graceful shutdown, connection pool draining & health probes
│
├── data/
│   ├── knowledge/                  # Source docs/FAQs for RAG ingestion
│   ├── dictionaries/               # Named-entity CSV dictionaries
│   └── responses.yaml              # Fallback, guardrail & system response templates
│
├── tests/
│   ├── conftest.py                 # Mock LLM, fake Redis/SQLite & loopback MCP fixtures
│   ├── unit/                       # Config, auth, guardrails, SSRF/path sandbox, normalizer
│   ├── integration/                # FastAPI SSE, Postgres/Redis/Qdrant, MCP stdio/HTTP tests
│   ├── conversation/               # Multi-turn scenario & tool-calling YAML scripts
│   ├── regression/                 # Hallucination, grounding accuracy & PII leak checks
│   └── load/                       # Locust / k6 SSE streaming & concurrency load tests
│
├── deployment/
│   ├── Dockerfile                  # Non-root multi-stage Python 3.12 + uv production container
│   ├── docker-compose.yml          # Full prod-like stack: API + Postgres + Redis + Qdrant (+ optional Ollama/OTel)
│   ├── nginx/
│   │   └── sse.conf                # Reverse proxy config (proxy_buffering off, timeouts)
│   ├── cloudrun/
│   │   └── service.yaml            # Cloud Run (min-instances=1, SSE timeout, secrets, VPC/DB)
│   ├── scripts/
│   │   ├── backup_db.sh            # pg_dump + Qdrant snapshot backup/restore runbook
│   │   └── reindex_embeddings.py   # Zero-downtime embedding model migration script
│   └── ci-cd/
│       └── ci.yml                  # GitHub Actions: ruff, mypy, pytest, pip-audit, trivy, docker build
│
└── logs/                           # Local runtime logs (gitignored)
    ├── conversations/
    └── metrics/
```

---

## 5. Production Hardening & SLO Targets

Every production gap identified during architecture review is addressed explicitly:

1. **Multi-Replica State Safety**:
   - **PostgreSQL + Alembic** replaces SQLite for concurrent multi-writer sessions, long-term facts, tenant quotas, and audit logs.
   - **Qdrant** (dense + sparse BM25 hybrid search) or **`pgvector` + Postgres `tsvector`** replaces embedded file-based vector stores and in-memory BM25.
   - **Redis** replaces in-process `cachetools`/`diskcache` for shared response/embedding caches and distributed sliding-window rate limits.
2. **AuthN / AuthZ, Tenancy & Cost Governance**:
   - Scoped API keys / JWT Bearer auth resolves `tenant_id` and `user_id` on every request.
   - Per-tenant rate limits (RPM / concurrent streams) and daily/monthly token + USD cost budgets enforced in Redis before calling LLMs.
   - All DB queries, Qdrant payloads, Redis keys, and audit logs enforce `tenant_id` isolation.
3. **Guardrails, SSRF & MCP Sandboxing**:
   - Input prompt-injection screening, configurable PII redaction (`email`, `phone`, `SSN`, `API keys`), and output safety hooks.
   - Tool execution enforces per-tenant/role allowlists, workspace path confinement, shell command allowlists/timeouts, and SSRF protection (blocking private/metadata IP ranges in web fetch).
   - MCP client connections enforce per-server tool allowlists, max payload bytes, strict per-call timeouts, concurrency semaphores, and circuit breakers.
4. **SSE / WebSocket Proxy & Cloud Run Readiness**:
   - SSE responses emit `Cache-Control: no-cache`, `Connection: keep-alive`, `X-Accel-Buffering: no`, and periodic `: heartbeat` comments so proxies/CDNs do not buffer or drop idle reasoning streams.
   - Graceful `SIGTERM` handler drains active streams and closes Postgres, Redis, Qdrant, `httpx`, and MCP pools cleanly.
   - Separate `/health/live` (process alive) and `/health/ready` (Postgres + Redis + Qdrant connectivity) endpoints.
5. **SLOs & Load Testing**:
   - Tracked via Prometheus & OpenTelemetry: **TTFT** (`p95 < 800ms` on fast tier), **TPS**, **API overhead** (`< 25ms` excl. LLM), **error rate** (`< 0.5%`), and **cost per conversation**.
   - `tests/load/` includes `locust` / `k6` scripts simulating concurrent SSE streams and tool calls.
6. **Backups, Migrations & CI/CD Security**:
   - Automated `alembic` migrations, `pg_dump` + Qdrant snapshot backup/restore scripts, and versioned embedding collection re-indexing (`reindex_embeddings.py`).
   - CI pipeline runs `ruff`, `mypy`, `pytest`, `pip-audit`, `trivy` image scan, and non-root container build.

---

## 6. Planned `chatbot.yaml` Configuration Schema

```yaml
app:
  name: "GenAI Chatbot"
  environment: "production" # development | staging | production
  workspace: "."

security:
  auth_enabled: true
  tenant_isolation: true
  pii_redaction: true
  prompt_injection_check: true
  rate_limit_rpm: 60
  daily_token_budget: 500000

llm:
  default_provider: "openai" # openai | anthropic | gemini | ollama | openai_compat
  default_model: "gpt-4o-mini"
  fast_model: "gpt-4o-mini" # Compaction, routing, guardrails
  reasoning_model: "gpt-4o" # Escalation for complex tool chains
  temperature: 0.2
  max_tokens: 2048
  stream: true
  timeout_sec: 60
  fallback_chain: ["anthropic:claude-3-5-sonnet-latest"]

agent:
  max_steps: 8
  parallel_tool_calls: true
  max_concurrent_tools: 4
  normalize_small_model_args: true
  tool_allowlist: ["read_file", "search_code", "search_kb", "recall_facts", "remember_fact"]
  require_approval_for: ["run_command", "write_file", "edit_file"]

storage:
  memory_backend: "postgres" # postgres | sqlite (dev only)
  cache_backend: "redis"     # redis | memory (dev only)
  vector_backend: "qdrant"   # qdrant | pgvector

memory:
  max_history_turns: 12
  auto_compact: true
  compact_keep_last: 4
  retention_days: 90

rag:
  enabled: true
  embedding_provider: "openai" # openai | tei | fastembed | ollama
  embedding_model: "text-embedding-3-small"
  embedding_dim: 1536
  hybrid_search: true
  top_k: 5

mcp:
  enabled: true
  default_timeout_sec: 15
  max_payload_bytes: 262144
  servers: {}

observability:
  log_level: "INFO"
  log_format: "json" # json | console
  otel_enabled: true
  prometheus_enabled: true
  audit_log_enabled: true
```

---

## 7. Phased Implementation Roadmap

### Phase 1 — Packaging, Config, Infrastructure & Migrations
- Create `pyproject.toml` (`uv`), `.env.example`, `.gitignore`, and populate `chatbot.yaml`.
- Implement `src/chatbot/config.py`, structured JSON logging (`utils/logging.py`), and OTel/Prometheus metrics (`utils/metrics.py`).
- Set up `deployment/docker-compose.yml` (Postgres + Redis + Qdrant + optional Ollama/OTel) and `alembic/` initial migration schema (tenants, sessions, messages, memory facts, audit logs, usage quotas).

### Phase 2 — Repository Interfaces & Production Data Plane
- Implement `repositories/base.py` protocols and concrete production drivers:
  - `postgres_memory.py` (+ `sqlite_memory.py` dev/test fallback)
  - `redis_cache.py` (shared cache + sliding-window rate limiter + cost/token quota tracker)
  - `qdrant_vector.py` (hybrid dense + sparse BM25 with `tenant_id` filtering) & `pgvector_store.py`
  - `audit.py` (immutable audit trail)

### Phase 3 — Direct-SDK LLM Gateway, Guardrails & Async Agent Core
- Implement direct async providers (`openai_provider.py`, `anthropic_provider.py`, `gemini_provider.py`, `ollama_provider.py`) with HTTP/2 pooling, `<think>` stream extraction, and fallback circuit breakers.
- Implement `core/security.py` (JWT/API key auth, tenant context), `core/guardrails.py` (PII redaction, prompt-injection defense), `core/router.py`, `core/memory.py`, and `core/agent.py` (streaming + parallel tool calls).

### Phase 4 — Sandboxed Native Tools, Hardened MCP & Hybrid RAG
- Upgrade native tools under `src/chatbot/tools/` (workspace jail, SSRF-safe web tool, shell allowlist, small-model arg normalizer).
- Implement `src/chatbot/mcp/` (`client.py`, `sandbox.py`, `adapter.py`, optional `server.py`) with `stdio`/`streamable-http`, per-server allowlists, timeouts, and payload caps.
- Implement `src/chatbot/pipelines/` (incremental ingestion, chunking, dedicated/isolated embeddings, hybrid retrieval + `reindex_embeddings.py`).

### Phase 5 — Streaming API Gateway, Web UI, CLI & Channel Integrations
- Build `integrations/api_server.py` + `sse.py` (`/v1/chat/stream`, `/v1/ws`, `/v1/sessions`, `/v1/rag/ingest`, `/v1/mcp/servers`, `/health/live`, `/health/ready`, `/metrics`, graceful shutdown).
- Build upgraded streaming Rich CLI (`ui/cli.py`) and modern Web Chat UI (`ui/web/`).
- Implement signature-verified channel adapters (`slack.py`, `whatsapp.py`, `webhooks.py`).

### Phase 6 — Tests, Load Testing, Hardening & CI/CD
- Write `tests/unit/`, `tests/integration/`, `tests/conversation/`, and `tests/regression/` suites.
- Add `tests/load/` (`locustfile.py` / `k6` SSE benchmark) and SLO documentation.
- Finalize hardened non-root `deployment/Dockerfile`, `deployment/nginx/sse.conf`, `deployment/cloudrun/service.yaml`, `deployment/scripts/backup_db.sh`, and `deployment/ci-cd/ci.yml`.

---

## 8. Migration of Current Prototype Files
- `app.py`, `agent.py`, `tools.py`, `memory_manager.py`, `ui.py` -> refactored cleanly into `src/chatbot/` modules, keeping a thin `./agent.py` CLI launcher shim for backwards compatibility.
- Existing `memory.json` & `sessions/` -> importable via a one-shot CLI migration command into PostgreSQL (or usable in `dev` profile).

---

> **Ready to begin Phase 1?** Confirm if this production stack and layout look good (and whether you prefer **Qdrant** or **`pgvector`** as the primary default vector store, and **embedded HTML/SSE UI** vs **React + Vite** for `ui/web/`), and I will start building!
