"""Redis shared cache, sliding-window rate limiter, and usage budget repository."""

from __future__ import annotations

import asyncio
import time
import uuid

import redis.asyncio as aioredis

from chatbot.repositories.base import RateLimitResult, UsageSnapshot


class RedisCacheRepository:
    """Production Redis-backed cache, distributed rate limiter, and quota tracker."""

    def __init__(self, redis_url: str) -> None:
        self.redis_url = redis_url
        self.client: aioredis.Redis = aioredis.from_url(
            redis_url, encoding="utf-8", decode_responses=True
        )

    async def ping(self) -> bool:
        try:
            return bool(await self.client.ping())
        except Exception:
            return False

    async def close(self) -> None:
        await self.client.aclose()

    async def get(self, key: str) -> str | None:
        val = await self.client.get(key)
        if val is None:
            return None
        return val.decode("utf-8") if isinstance(val, bytes) else str(val)

    async def set(self, key: str, value: str, ttl_sec: int) -> None:
        await self.client.set(key, value, ex=max(1, ttl_sec))

    async def delete(self, key: str) -> None:
        await self.client.delete(key)

    async def check_rate_limit(
        self, key: str, max_requests: int, window_sec: int = 60
    ) -> RateLimitResult:
        now = time.time()
        window_start = now - window_sec
        member = f"{now}:{uuid.uuid4().hex[:8]}"

        pipe = self.client.pipeline(transaction=True)
        pipe.zremrangebyscore(key, 0, window_start)
        pipe.zcard(key)
        pipe.zadd(key, {member: now})
        pipe.expire(key, window_sec + 5)
        results = await pipe.execute()

        current_count = int(results[1])
        if current_count >= max_requests:
            # Remove the speculative entry we just added
            await self.client.zrem(key, member)
            return RateLimitResult(allowed=False, remaining=0, reset_sec=window_sec)

        remaining = max(0, max_requests - current_count - 1)
        return RateLimitResult(allowed=True, remaining=remaining, reset_sec=window_sec)

    async def increment_usage(
        self, key: str, tokens: int, cost_usd: float, ttl_sec: int = 86_400
    ) -> UsageSnapshot:
        pipe = self.client.pipeline(transaction=True)
        pipe.hincrby(key, "tokens", tokens)
        pipe.hincrbyfloat(key, "cost_usd", cost_usd)
        pipe.expire(key, ttl_sec)
        res = await pipe.execute()
        return UsageSnapshot(tokens_used=int(res[0]), cost_usd=float(res[1]))

    async def get_usage(self, key: str) -> UsageSnapshot:
        data = await self.client.hgetall(key)
        return UsageSnapshot(
            tokens_used=int(data.get("tokens", 0)),
            cost_usd=float(data.get("cost_usd", 0.0)),
        )


class InMemoryCacheRepository:
    """Dev/test-only in-memory cache implementing the CacheRepository protocol."""

    def __init__(self) -> None:
        self._store: dict[str, tuple[str, float]] = {}
        self._windows: dict[str, list[float]] = {}
        self._usage: dict[str, tuple[int, float, float]] = {}
        self._lock = asyncio.Lock()

    async def ping(self) -> bool:
        return True

    async def close(self) -> None:
        self._store.clear()
        self._windows.clear()
        self._usage.clear()

    async def get(self, key: str) -> str | None:
        item = self._store.get(key)
        if not item:
            return None
        val, expires_at = item
        if time.time() > expires_at:
            self._store.pop(key, None)
            return None
        return val

    async def set(self, key: str, value: str, ttl_sec: int) -> None:
        self._store[key] = (value, time.time() + max(1, ttl_sec))

    async def delete(self, key: str) -> None:
        self._store.pop(key, None)

    async def check_rate_limit(
        self, key: str, max_requests: int, window_sec: int = 60
    ) -> RateLimitResult:
        async with self._lock:
            now = time.time()
            cutoff = now - window_sec
            events = [ts for ts in self._windows.get(key, []) if ts > cutoff]
            if len(events) >= max_requests:
                self._windows[key] = events
                return RateLimitResult(allowed=False, remaining=0, reset_sec=window_sec)
            events.append(now)
            self._windows[key] = events
            return RateLimitResult(
                allowed=True, remaining=max(0, max_requests - len(events)), reset_sec=window_sec
            )

    async def increment_usage(
        self, key: str, tokens: int, cost_usd: float, ttl_sec: int = 86_400
    ) -> UsageSnapshot:
        async with self._lock:
            now = time.time()
            cur_tok, cur_cost, expires_at = self._usage.get(key, (0, 0.0, now + ttl_sec))
            if now > expires_at:
                cur_tok, cur_cost, expires_at = 0, 0.0, now + ttl_sec
            new_tok = cur_tok + tokens
            new_cost = cur_cost + cost_usd
            self._usage[key] = (new_tok, new_cost, expires_at)
            return UsageSnapshot(tokens_used=new_tok, cost_usd=new_cost)

    async def get_usage(self, key: str) -> UsageSnapshot:
        cur_tok, cur_cost, expires_at = self._usage.get(key, (0, 0.0, 0.0))
        if time.time() > expires_at:
            return UsageSnapshot()
        return UsageSnapshot(tokens_used=cur_tok, cost_usd=cur_cost)
