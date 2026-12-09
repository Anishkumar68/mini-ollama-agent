"""Provider registry managing active LLM providers, custom endpoints (llama.cpp/vLLM), and fallbacks."""

from __future__ import annotations

from typing import Any

from chatbot.config import Settings
from chatbot.models.anthropic_provider import AnthropicProvider
from chatbot.models.base import LLMProvider
from chatbot.models.gemini_provider import GeminiProvider
from chatbot.models.ollama_provider import OllamaProvider
from chatbot.models.openai_provider import OpenAIProvider


class ProviderRegistry:
    """Manages initialized direct-SDK LLM providers and runtime custom endpoints."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.providers: dict[str, LLMProvider] = {}
        self.custom_endpoints: dict[str, dict[str, str]] = {}
        self._init_providers()

    def _init_providers(self) -> None:
        timeout = self.settings.llm.timeout_sec
        default_model = self.settings.llm.default_model

        self.providers["ollama"] = OllamaProvider(
            base_url=self.settings.env.ollama_base_url,
            default_model=default_model,
            timeout_sec=timeout,
        )

        if self.settings.env.openai_api_key:
            self.providers["openai"] = OpenAIProvider(
                api_key=self.settings.env.openai_api_key.get_secret_value(),
                base_url=self.settings.env.openai_base_url,
                default_model=(
                    default_model if self.settings.llm.default_provider == "openai" else "gpt-4o-mini"
                ),
                timeout_sec=timeout,
                provider_name="openai",
            )
            self.providers["openai_compat"] = self.providers["openai"]
        elif self.settings.llm.default_provider == "openai_compat":
            self.providers["openai_compat"] = OpenAIProvider(
                api_key="not-required",
                base_url=self.settings.env.openai_base_url,
                default_model=default_model,
                timeout_sec=timeout,
                provider_name="openai_compat",
            )

        if self.settings.env.anthropic_api_key:
            self.providers["anthropic"] = AnthropicProvider(
                api_key=self.settings.env.anthropic_api_key.get_secret_value(),
                default_model=(
                    default_model
                    if self.settings.llm.default_provider == "anthropic"
                    else "claude-3-5-sonnet-latest"
                ),
                timeout_sec=timeout,
            )

        if self.settings.env.gemini_api_key:
            self.providers["gemini"] = GeminiProvider(
                api_key=self.settings.env.gemini_api_key.get_secret_value(),
                default_model=(
                    default_model
                    if self.settings.llm.default_provider == "gemini"
                    else "gemini-2.5-flash"
                ),
            )

    def register_custom_provider(
        self,
        name: str,
        base_url: str,
        model: str,
        api_key: str = "",
    ) -> OpenAIProvider:
        """Registers or updates a custom OpenAI-compatible provider (e.g., llama.cpp, vLLM, LM Studio)."""
        clean_name = name.strip() or "custom"
        clean_url = base_url.strip().rstrip("/")
        if not clean_url.endswith("/v1") and "/v1/" not in clean_url:
            clean_url = f"{clean_url}/v1"

        prov = OpenAIProvider(
            api_key=api_key.strip() or "not-required",
            base_url=clean_url,
            default_model=model.strip() or "default",
            timeout_sec=self.settings.llm.timeout_sec,
            provider_name=clean_name,
        )
        self.providers[clean_name] = prov
        self.custom_endpoints[clean_name] = {
            "name": clean_name,
            "base_url": clean_url,
            "model": model.strip() or "default",
        }
        return prov

    def resolve(self, model_spec: str | None = None) -> tuple[LLMProvider, str]:
        """Resolves `provider:model` or plain `model` to `(LLMProvider, model_name)`."""
        spec = (model_spec or "").strip()
        if ":" in spec:
            prefix, rest = spec.split(":", 1)
            if prefix in self.providers:
                return self.providers[prefix], rest

        default_prov = self.settings.llm.default_provider
        if default_prov in self.providers:
            return self.providers[default_prov], spec or self.settings.llm.default_model

        return self.providers["ollama"], spec or self.settings.llm.default_model

    def resolve_custom_ephemeral(
        self,
        base_url: str,
        model: str,
        api_key: str = "",
    ) -> tuple[LLMProvider, str]:
        """Creates a transient OpenAI-compatible provider for a one-off custom endpoint request."""
        clean_url = base_url.strip().rstrip("/")
        if not clean_url.endswith("/v1") and "/v1/" not in clean_url:
            clean_url = f"{clean_url}/v1"
        prov = OpenAIProvider(
            api_key=api_key.strip() or "not-required",
            base_url=clean_url,
            default_model=model.strip() or "default",
            timeout_sec=self.settings.llm.timeout_sec,
            provider_name="custom",
        )
        return prov, model.strip() or "default"

    def list_providers_info(self) -> list[dict[str, Any]]:
        info: list[dict[str, Any]] = []
        for pname, prov in self.providers.items():
            entry: dict[str, Any] = {
                "name": pname,
                "default_model": getattr(prov, "default_model", ""),
                "is_custom": pname in self.custom_endpoints,
            }
            if pname in self.custom_endpoints:
                entry["base_url"] = self.custom_endpoints[pname]["base_url"]
            info.append(entry)
        return info

    async def close(self) -> None:
        seen: set[int] = set()
        for prov in self.providers.values():
            if id(prov) not in seen:
                seen.add(id(prov))
                await prov.close()
