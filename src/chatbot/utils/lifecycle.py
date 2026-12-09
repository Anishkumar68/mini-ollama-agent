"""Application lifecycle hooks, graceful shutdown, and dependency readiness checks."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

from chatbot.utils.logging import get_logger

log = get_logger(__name__)


@dataclass
class ReadinessResult:
    healthy: bool
    checks: dict[str, str] = field(default_factory=dict)


class LifecycleManager:
    """Tracks startup/shutdown hooks and readiness probes."""

    def __init__(self) -> None:
        self._shutdown_hooks: list[tuple[str, Callable[[], Awaitable[None]]]] = []
        self._readiness_probes: list[tuple[str, Callable[[], Awaitable[bool]]]] = []
        self.shutting_down: bool = False

    def register_shutdown(self, name: str, hook: Callable[[], Awaitable[None]]) -> None:
        self._shutdown_hooks.append((name, hook))

    def register_probe(self, name: str, probe: Callable[[], Awaitable[bool]]) -> None:
        self._readiness_probes.append((name, probe))

    async def check_readiness(self, timeout_sec: float = 3.0) -> ReadinessResult:
        if self.shutting_down:
            return ReadinessResult(healthy=False, checks={"lifecycle": "shutting_down"})

        checks: dict[str, str] = {}
        healthy = True
        for name, probe in self._readiness_probes:
            try:
                ok = await asyncio.wait_for(probe(), timeout=timeout_sec)
                checks[name] = "ok" if ok else "degraded"
                if not ok:
                    healthy = False
            except Exception as exc:
                checks[name] = f"error: {exc}"
                healthy = False
        return ReadinessResult(healthy=healthy, checks=checks)

    async def shutdown(self) -> None:
        self.shutting_down = True
        for name, hook in reversed(self._shutdown_hooks):
            try:
                await hook()
                log.info("lifecycle.hook_closed", hook=name)
            except Exception as exc:
                log.warning("lifecycle.hook_close_error", hook=name, error=str(exc))
