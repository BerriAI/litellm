"""Per-worker cache of users' MCP env var values, keyed so peer workers can evict it over the auth cache pub/sub."""

import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final

from litellm.caching.in_memory_cache import InMemoryCache
from litellm.proxy.common_utils.cache_invalidation_pubsub import publish_cache_invalidation

_CACHE_KEY_PREFIX: Final = "mcp_user_env_vars"
_CACHE_TTL_SECONDS: Final = 60
_CACHE_MAX_SIZE: Final = 4096


@dataclass(frozen=True, slots=True)
class _CachedUserEnvVars:
    values: Mapping[str, str]


user_env_vars_cache: Final = InMemoryCache(max_size_in_memory=_CACHE_MAX_SIZE, default_ttl=_CACHE_TTL_SECONDS)


def _cache_key(user_id: str, server_id: str) -> str:
    return f"{_CACHE_KEY_PREFIX}:{json.dumps((user_id, server_id))}"


def get_cached_user_env_vars(user_id: str, server_id: str) -> Mapping[str, str] | None:
    cached: Final = user_env_vars_cache.get_cache(  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]  # InMemoryCache is untyped
        _cache_key(user_id, server_id)
    )
    return cached.values if isinstance(cached, _CachedUserEnvVars) else None


def cache_user_env_vars(user_id: str, server_id: str, values: Mapping[str, str]) -> None:
    user_env_vars_cache.set_cache(  # pyright: ignore[reportUnknownMemberType]  # InMemoryCache is untyped
        _cache_key(user_id, server_id), _CachedUserEnvVars(values=values)
    )


async def invalidate_user_env_vars_cache(user_id: str, server_id: str) -> None:
    """Drop a user's stored, cleared or deleted values from this worker's cache and from every peer worker's."""
    cache_key: Final = _cache_key(user_id, server_id)
    user_env_vars_cache.delete_cache(cache_key)  # pyright: ignore[reportUnknownMemberType]  # InMemoryCache is untyped
    await publish_cache_invalidation(cache_key=cache_key)
