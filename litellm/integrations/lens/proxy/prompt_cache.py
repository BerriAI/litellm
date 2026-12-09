import asyncio
import base64
import hashlib
import hmac
import os
import time
from collections.abc import Awaitable, Callable
from functools import lru_cache
from typing import Final, cast
from weakref import WeakValueDictionary

import httpx
from cryptography.fernet import Fernet, InvalidToken
from pydantic import BaseModel, ValidationError

from litellm.agent_config import AgentConfig
from litellm.caching.dual_cache import DualCache
from litellm.caching.redis_cache import RedisCache, RedisCircuitBreakerOpenError

_FRESH_SECONDS: Final = 5
_FALLBACK_SECONDS: Final = 60


class _Entry(BaseModel):
    key: str
    fetched_at: float
    config: AgentConfig


class PromptCache:
    def __init__(self, redis: RedisCache) -> None:
        self.redis: Final = redis
        self.cache: Final = DualCache(
            redis_cache=redis, default_in_memory_ttl=_FALLBACK_SECONDS, default_redis_ttl=_FALLBACK_SECONDS
        )
        self._locks: Final[WeakValueDictionary[tuple[asyncio.AbstractEventLoop, str], asyncio.Lock]] = (
            WeakValueDictionary()
        )

    async def resolve(
        self,
        config_id: str,
        installation: str,
        secret: str,
        fetch: Callable[[], Awaitable[AgentConfig]],
    ) -> AgentConfig:
        generation_key: Final = f"lens:prompt-generation:{config_id}:production"
        from redis.exceptions import RedisError

        try:
            generation: Final = await self.redis.async_getrange(generation_key, 0, -1)
        except (OSError, RedisError, RedisCircuitBreakerOpenError):
            return await fetch()
        key_material: Final = hmac.digest(secret.encode(), f"lens-prompt-cache:{installation}".encode(), "sha256")
        cipher: Final = Fernet(base64.urlsafe_b64encode(key_material))
        key: Final = (
            f"lens:prompt-config:{hashlib.sha256(key_material).hexdigest()}:{config_id}:production:{generation}"
        )
        entry = await self._read(key, cipher)
        if entry is not None and time.time() - entry.fetched_at < _FRESH_SECONDS:
            return entry.config
        async with self._locks.setdefault((asyncio.get_running_loop(), key), asyncio.Lock()):
            entry = await self._read(key, cipher)
            if entry is not None and time.time() - entry.fetched_at < _FRESH_SECONDS:
                return entry.config
            fetched_at: Final = time.time()
            try:
                config: Final = await fetch()
            except (httpx.RequestError, httpx.HTTPStatusError) as error:
                unavailable: Final = isinstance(error, httpx.RequestError) or error.response.status_code >= 500
                if unavailable and entry is not None and time.time() - entry.fetched_at < _FALLBACK_SECONDS:
                    return entry.config
                raise
            sealed: Final = cipher.encrypt(
                _Entry(key=key, fetched_at=fetched_at, config=config).model_dump_json().encode()
            )
            await self.cache.async_set_cache(key, sealed.decode("ascii"))
            return config

    async def _read(self, key: str, cipher: Fernet) -> _Entry | None:
        value: Final = cast(object, await self.cache.async_get_cache(key))  # pyright: ignore[reportUnknownMemberType]
        if not isinstance(value, str):
            return None
        try:
            entry: Final = _Entry.model_validate_json(cipher.decrypt(value.encode(), ttl=_FALLBACK_SECONDS))
        except (InvalidToken, ValidationError):
            return None
        return entry if entry.key == key else None


@lru_cache(maxsize=4)
def _shared_cache(url: str) -> PromptCache:
    return PromptCache(RedisCache(url=url, socket_timeout=0.15, socket_connect_timeout=0.15))


def configured_prompt_cache() -> PromptCache | None:
    url: Final = os.getenv("LENS_PROMPT_REDIS_URL")
    return _shared_cache(url) if url else None


def prompt_config_id(team: str, name: str) -> str:
    encoded_team: Final = base64.urlsafe_b64encode(team.encode()).decode().rstrip("=")
    encoded_name: Final = base64.urlsafe_b64encode(name.encode()).decode().rstrip("=")
    return f"agent-config/{encoded_team}/{encoded_name}"
