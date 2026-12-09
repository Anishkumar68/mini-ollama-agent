# Feedback and Next Steps

## Fix MD File

* No text to edit required
* Attached file: Docs/feedback.md

## Production Risks

### SQLite/AiosQLite

* WAL helps in reads but has issues with single-writer, multi-instance safety
* Keeping SQLite for local development and using Postgres in production for multi-replica consistency

### LanceDB/Chroma

* File-based with issues in multi-process/multi-replica consistency
* Using Qdrant/pgvector in production and keeping embedded for local use

### BM25

* In-memory solution as it won’t scale cleanly
* Using Qdrant hybrid search or Postgres for full-text with vector

### cachetools/diskcache

* Using Redis for shared exact/semantic cache across workers/replicas
* In-process cache issue

### Ollama Embeddings

* Perform well locally but fail in high-throughput production environment
* Using fastembed/ONNX or a dedicated embedding service
* Isolate CPU/GPU

### litellm

* Convenient but may add latency and version churn
* Pin versions
* Use direct SDKs on the hot path

### Cloud Run

* Stateless and ephemeral disk
* Won’t survive managed Postgres/Redis/Qdrant
* Configure SSE/WebSocket timeouts and min instances

### Production Blockers

* Missing authn/authz, tenant isolation, rate limiting, quotas, cost budgets from the stack

### Secrets Management

* Add prompt-injection defense
* Tool allowlists
* MCP sandboxing/resource limits
* Output moderation
* PII redaction/retention

### Security and Migrations

* DB migrations (Alembic if Postgres)
* Backups/restore
* Schema/embedding-model migration strategy

### SSE Proxy

* Disable buffering
* Set timeouts/keepalive
* Worker/graceful-shutdown settings

### Load Testing

* TTFT, TPS, p95 latency
* Error rate
* Cost per conversation

### CI/CD + Container Hardening

* Non-root user
* Healthchecks
* Dependency scanning

### Recommended Production Topology

* Keep local-first defaults for development
* Add a prod profile:
  * Postgres (sessions/memory) + Redis (cache/rate limits)
  * Qdrant or pgvector (RAG)
  * Dedicated embeddings
  * OTel collector/Langfuse
  * For local/desktop/edge: SQLite/LanceDB/Chroma/diskcache
  * Add repository interfaces for real swaps
