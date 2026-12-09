"""Model tier routing (fast vs primary vs reasoning) & fallback resolution."""

from __future__ import annotations

from chatbot.config import Settings
from chatbot.models.base import LLMProvider
from chatbot.models.registry import ProviderRegistry

_COMPLEX_HINTS = (
    "architect",
    "refactor",
    "debug",
    "analyze",
    "compare",
    "security",
    "migrate",
    "optimize",
)


class ModelRouter:
    """Routes requests across fast, default, and reasoning model tiers with fallback support."""

    def __init__(self, settings: Settings, registry: ProviderRegistry) -> None:
        self.settings = settings
        self.registry = registry

    def select_model_spec(
        self,
        user_prompt: str,
        requested_model: str | None = None,
        requested_provider: str | None = None,
    ) -> str:
        prov = (requested_provider or "").strip()
        mod = (requested_model or "").strip()

        if prov:
            # Strip stale provider prefix if mod came from a different provider (e.g. "ollama:llama3.2:latest")
            if ":" in mod:
                prefix, rest = mod.split(":", 1)
                if prefix == prov:
                    return mod
                if prefix in self.registry.providers:
                    # Stale prefix from another provider -> use selected provider's default model
                    return f"{prov}:"
            return f"{prov}:{mod}" if mod else f"{prov}:"

        if mod:
            return mod

        lower = user_prompt.lower()
        if len(user_prompt) > 350 or any(h in lower for h in _COMPLEX_HINTS):
            return self.settings.llm.reasoning_model or self.settings.llm.default_model
        return self.settings.llm.default_model

    def resolve_with_fallbacks(
        self,
        model_spec: str,
        custom_base_url: str | None = None,
        custom_api_key: str | None = None,
    ) -> list[tuple[LLMProvider, str]]:
        if custom_base_url and custom_base_url.strip():
            _, mod_name = (
                model_spec.split(":", 1) if ":" in model_spec else ("custom", model_spec)
            )
            return [
                self.registry.resolve_custom_ephemeral(
                    base_url=custom_base_url,
                    model=mod_name or self.settings.llm.default_model,
                    api_key=custom_api_key or "",
                )
            ]

        candidates: list[tuple[LLMProvider, str]] = [self.registry.resolve(model_spec)]
        for fb in self.settings.llm.fallback_chain:
            prov, mod = self.registry.resolve(fb)
            if (prov, mod) not in candidates:
                candidates.append((prov, mod))
        return candidates
