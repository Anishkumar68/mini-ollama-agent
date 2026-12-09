"""Typed configuration loader merging `chatbot.yaml` and environment secrets."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class AppConfig(BaseModel):
    name: str = "GenAI Chatbot"
    version: str = "0.2.0"
    environment: Literal["development", "staging", "production"] = "development"
    workspace: str = "."


class SecurityConfig(BaseModel):
    auth_enabled: bool = False
    tenant_isolation: bool = True
    pii_redaction: bool = True
    prompt_injection_check: bool = True
    rate_limit_rpm: int = 60
    daily_token_budget: int = 500_000
    daily_cost_budget_usd: float = 25.0


class LLMConfig(BaseModel):
    default_provider: Literal["ollama", "openai", "anthropic", "gemini", "openai_compat"] = "ollama"
    default_model: str = "llama3.2:latest"
    fast_model: str = "llama3.2:latest"
    reasoning_model: str = "llama3.2:latest"
    temperature: float = 0.2
    max_tokens: int = 1024
    stream: bool = True
    timeout_sec: float = 60.0
    fallback_chain: list[str] = Field(default_factory=list)


class AgentConfig(BaseModel):
    max_steps: int = 8
    parallel_tool_calls: bool = True
    max_concurrent_tools: int = 4
    normalize_small_model_args: bool = True
    tool_allowlist: list[str] = Field(
        default_factory=lambda: [
            "list_files",
            "read_file",
            "search_code",
            "write_file",
            "edit_file",
            "run_command",
            "web_fetch",
            "remember_fact",
            "recall_facts",
            "search_knowledge",
        ]
    )
    require_approval_for: list[str] = Field(default_factory=list)


class StorageConfig(BaseModel):
    memory_backend: Literal["postgres", "sqlite"] = "postgres"
    cache_backend: Literal["redis", "memory"] = "redis"
    vector_backend: Literal["qdrant", "pgvector"] = "qdrant"
    auto_fallback_local_in_dev: bool = True
    sqlite_path: str = "data/chatbot.db"


class MemoryConfig(BaseModel):
    max_history_turns: int = 12
    max_context_tokens: int = 6000
    auto_compact: bool = True
    compact_keep_last: int = 4
    retention_days: int = 90


class RAGConfig(BaseModel):
    enabled: bool = False
    collection_name: str = "chatbot_knowledge"
    embedding_provider: Literal["ollama", "openai", "tei", "fastembed"] = "ollama"
    embedding_model: str = "nomic-embed-text"
    embedding_dim: int = 768
    chunk_size_chars: int = 1200
    chunk_overlap_chars: int = 180
    hybrid_search: bool = True
    top_k: int = 5


class MCPServerConfig(BaseModel):
    transport: Literal["stdio", "streamable_http"] = "stdio"
    command: str | None = None
    args: list[str] = Field(default_factory=list)
    env: dict[str, str] = Field(default_factory=dict)
    url: str | None = None
    headers: dict[str, str] = Field(default_factory=dict)
    allowed_tools: list[str] | None = None
    timeout_sec: float | None = None
    enabled: bool = True


class MCPConfig(BaseModel):
    enabled: bool = True
    default_timeout_sec: float = 15.0
    max_payload_bytes: int = 262_144
    max_concurrent_calls: int = 4
    servers: dict[str, MCPServerConfig] = Field(default_factory=dict)


class CacheConfig(BaseModel):
    enabled: bool = True
    response_ttl_sec: int = 300
    embedding_ttl_sec: int = 86_400


class APIConfig(BaseModel):
    host: str = "0.0.0.0"
    port: int = 8000
    cors_origins: list[str] = Field(default_factory=lambda: ["*"])
    sse_heartbeat_sec: int = 15
    graceful_shutdown_sec: int = 20


class ChannelToggle(BaseModel):
    enabled: bool = False


class IntegrationsConfig(BaseModel):
    api: APIConfig = Field(default_factory=APIConfig)
    slack: ChannelToggle = Field(default_factory=ChannelToggle)
    whatsapp: ChannelToggle = Field(default_factory=ChannelToggle)


class ObservabilityConfig(BaseModel):
    log_level: str = "INFO"
    log_format: Literal["console", "json"] = "console"
    otel_enabled: bool = False
    prometheus_enabled: bool = True
    audit_log_enabled: bool = True
    save_transcripts: bool = True


class EnvSettings(BaseSettings):
    """Environment variable & secret settings."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    chatbot_env: str | None = None
    chatbot_workspace: str | None = None
    chatbot_auth_enabled: bool | None = None
    chatbot_jwt_secret: SecretStr = SecretStr("dev-insecure-jwt-secret-change-in-prod")
    chatbot_api_keys: str = "dev-local-key:default:admin"

    ollama_base_url: str = "http://localhost:11434"
    openai_api_key: SecretStr | None = None
    openai_base_url: str = "https://api.openai.com/v1"
    anthropic_api_key: SecretStr | None = None
    gemini_api_key: SecretStr | None = None

    database_url: str = "postgresql+asyncpg://chatbot:chatbot@localhost:5432/chatbot"
    redis_url: str = "redis://localhost:6379/0"
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: SecretStr | None = None

    embedding_api_url: str | None = None
    embedding_api_key: SecretStr | None = None

    slack_signing_secret: SecretStr | None = None
    slack_bot_token: SecretStr | None = None
    twilio_auth_token: SecretStr | None = None
    webhook_signing_secret: SecretStr | None = None

    otel_exporter_otlp_endpoint: str | None = None
    langfuse_public_key: str | None = None
    langfuse_secret_key: SecretStr | None = None
    langfuse_host: str = "https://cloud.langfuse.com"


class Settings(BaseModel):
    """Unified runtime configuration combining chatbot.yaml and .env secrets."""

    base_dir: Path = Path(".")
    app: AppConfig = Field(default_factory=AppConfig)
    security: SecurityConfig = Field(default_factory=SecurityConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    agent: AgentConfig = Field(default_factory=AgentConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)
    memory: MemoryConfig = Field(default_factory=MemoryConfig)
    rag: RAGConfig = Field(default_factory=RAGConfig)
    mcp: MCPConfig = Field(default_factory=MCPConfig)
    cache: CacheConfig = Field(default_factory=CacheConfig)
    integrations: IntegrationsConfig = Field(default_factory=IntegrationsConfig)
    observability: ObservabilityConfig = Field(default_factory=ObservabilityConfig)
    env: EnvSettings = Field(default_factory=EnvSettings)

    @property
    def workspace_path(self) -> Path:
        ws = Path(self.app.workspace)
        if not ws.is_absolute():
            ws = (self.base_dir / ws).resolve()
        return ws

    @property
    def is_production(self) -> bool:
        return self.app.environment == "production"

    def parse_api_keys(self) -> dict[str, tuple[str, str]]:
        """Parses `key:tenant:role,...` into `{api_key: (tenant_id, role)}`."""
        mapping: dict[str, tuple[str, str]] = {}
        for item in self.env.chatbot_api_keys.split(","):
            item = item.strip()
            if not item:
                continue
            parts = item.split(":")
            key = parts[0]
            tenant_id = parts[1] if len(parts) > 1 and parts[1] else "default"
            role = parts[2] if len(parts) > 2 and parts[2] else "member"
            mapping[key] = (tenant_id, role)
        return mapping


def load_settings(config_path: str | Path | None = None) -> Settings:
    """Loads settings from `chatbot.yaml` and overlays `.env` overrides."""
    base_dir = Path(os.environ.get("CHATBOT_BASE_DIR", Path.cwd())).resolve()
    yaml_path = Path(config_path) if config_path else base_dir / "chatbot.yaml"

    raw_yaml: dict[str, Any] = {}
    if yaml_path.exists():
        content = yaml_path.read_text(encoding="utf-8").strip()
        if content:
            loaded = yaml.safe_load(content)
            if isinstance(loaded, dict):
                raw_yaml = loaded

    env = EnvSettings()
    settings = Settings(base_dir=base_dir, env=env, **raw_yaml)

    # Apply explicit environment overrides
    if env.chatbot_env in ("development", "staging", "production"):
        settings.app.environment = env.chatbot_env  # type: ignore[assignment]
    if env.chatbot_workspace:
        settings.app.workspace = env.chatbot_workspace
    if env.chatbot_auth_enabled is not None:
        settings.security.auth_enabled = env.chatbot_auth_enabled

    return settings


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Returns cached global settings singleton."""
    return load_settings()
