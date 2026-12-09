"""Provider registry managing active LLM providers, custom endpoints (llama.cpp/vLLM), and fallbacks."""

from __future__ import annotations

from typing import Any
from urllib.parse import urlparse

from chatbot.config import Settings
from chatbot.models.anthropic_provider import AnthropicProvider
from chatbot.models.base import LLMProvider
from chatbot.models.gemini_provider import GeminiProvider
from chatbot.models.ollama_provider import OllamaProvider
from chatbot.models.openai_provider import OpenAIProvider


def normalize_openai_base_url(base_url: str) -> str:
    """Validates http(s) URL and appends `/v1` only when path is empty/root."""
    raw = base_url.strip().rstrip("/")
    parsed = urlparse(raw)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError("Base URL must be a valid http:// or https:// URL.")
    if parsed.path in ("", "/"):
        return f"{raw}/v1"
    return raw


def normalize_http_base_url(base_url: str) -> str:
    """Validates an http(s) base URL without forcing `/v1` (e.g. Ollama)."""
    raw = base_url.strip().rstrip("/")
    parsed = urlparse(raw)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError("Base URL must be a valid http:// or https:// URL.")
    return raw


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

    def _build_custom_provider(
        self,
        name: str,
        provider_type: str,
        base_url: str,
        model: str,
        api_key: str,
    ) -> tuple[LLMProvider, str, str]:
        clean_name = name.strip() or "custom"
        clean_model = model.strip() or "default"
        clean_key = api_key.strip()
        ptype = provider_type.strip().lower() or "openai_compat"
        timeout = self.settings.llm.timeout_sec

        if ptype == "ollama":
            clean_url = normalize_http_base_url(base_url or self.settings.env.ollama_base_url)
            prov: LLMProvider = OllamaProvider(
                base_url=clean_url,
                default_model=clean_model,
                timeout_sec=timeout,
            )
            prov.name = clean_name
            return prov, clean_url, ptype

        if ptype == "anthropic":
            if not clean_key:
                raise ValueError("API key is required for Anthropic.")
            prov = AnthropicProvider(
                api_key=clean_key,
                default_model=clean_model if clean_model != "default" else "claude-3-5-sonnet-latest",
                timeout_sec=timeout,
            )
            prov.name = clean_name
            return prov, "https://api.anthropic.com", ptype

        if ptype == "gemini":
            if not clean_key:
                raise ValueError("API key is required for Gemini.")
            prov = GeminiProvider(
                api_key=clean_key,
                default_model=clean_model if clean_model != "default" else "gemini-2.5-flash",
            )
            prov.name = clean_name
            return prov, "https://generativelanguage.googleapis.com", ptype

        # openai or openai_compat (llama.cpp, vLLM, LM Studio, OpenRouter, Groq)
        default_url = "https://api.openai.com/v1" if ptype == "openai" else base_url
        clean_url = normalize_openai_base_url(base_url or default_url)
        prov = OpenAIProvider(
            api_key=clean_key or "not-required",
            base_url=clean_url,
            default_model=clean_model,
            timeout_sec=timeout,
            provider_name=clean_name,
        )
        return prov, clean_url, ptype

    def register_custom_provider(
        self,
        name: str,
        base_url: str = "",
        model: str = "default",
        api_key: str = "",
        provider_type: str = "openai_compat",
    ) -> LLMProvider:
        """Registers or updates a custom provider synchronously."""
        clean_name = name.strip() or "custom"
        prov, clean_url, ptype = self._build_custom_provider(
            clean_name, provider_type, base_url, model, api_key
        )
        self.providers[clean_name] = prov
        self.custom_endpoints[clean_name] = {
            "name": clean_name,
            "provider_type": ptype,
            "base_url": clean_url,
            "model": getattr(prov, "default_model", model.strip() or "default"),
        }
        return prov

    async def register_custom_provider_async(
        self,
        name: str,
        base_url: str = "",
        model: str = "default",
        api_key: str = "",
        provider_type: str = "openai_compat",
    ) -> LLMProvider:
        """Registers or updates a custom provider and closes any replaced client cleanly."""
        clean_name = name.strip() or "custom"
        old = self.providers.get(clean_name)
        prov = self.register_custom_provider(
            name=clean_name,
            base_url=base_url,
            model=model,
            api_key=api_key,
            provider_type=provider_type,
        )
        if old is not None and old is not prov:
            await old.close()
        return prov

    async def remove_custom_provider(self, name: str) -> bool:
        clean_name = name.strip()
        if clean_name not in self.custom_endpoints:
            return False
        self.custom_endpoints.pop(clean_name, None)
        prov = self.providers.pop(clean_name, None)
        if prov is not None:
            await prov.close()
        return True

    def resolve(self, model_spec: str | None = None) -> tuple[LLMProvider, str]:
        """Resolves `provider:model` or plain `model` to `(LLMProvider, model_name)`."""
        spec = (model_spec or "").strip()
        if ":" in spec:
            prefix, rest = spec.split(":", 1)
            if prefix in self.providers:
                prov = self.providers[prefix]
                chosen_model = rest.strip() or getattr(
                    prov, "default_model", self.settings.llm.default_model
                )
                return prov, chosen_model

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
        clean_url = normalize_openai_base_url(base_url)
        clean_model = model.strip() or "default"
        prov = OpenAIProvider(
            api_key=api_key.strip() or "not-required",
            base_url=clean_url,
            default_model=clean_model,
            timeout_sec=self.settings.llm.timeout_sec,
            provider_name="custom",
        )
        return prov, clean_model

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
                entry["provider_type"] = self.custom_endpoints[pname].get(
                    "provider_type", "openai_compat"
                )
            info.append(entry)
        return info

    async def close(self) -> None:
        seen: set[int] = set()
        for prov in self.providers.values():
            if id(prov) not in seen:
                seen.add(id(prov))
                await prov.close()
