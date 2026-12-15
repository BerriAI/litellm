from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from litellm.rust_bridge._rust import (
    ActiveTeams,
    AuthCache,
    DeploymentHealth,
    RateLimits,
    RedisClient,
    RouterSessionPins,
    RustRouterCooldowns,
    RustRouterUsage,
    SensitiveRoutePins,
    SpendCounters,
    TransactionBuffer,
)

if TYPE_CHECKING:
    from litellm.caching.redis_cache import RedisCache
    from litellm.redis.stores.auth_cache.types import AuthCacheSettings


@dataclass(frozen=True, slots=True)
class RedisStores:
    """Builds every store family's handle on one shared client. Without a client the handles run memory-only."""

    client: RedisClient | None

    def router_cooldowns(self) -> RustRouterCooldowns:
        return RustRouterCooldowns(self.client)

    def router_usage(self) -> RustRouterUsage:
        return RustRouterUsage(self.client)

    def spend_counters(self) -> SpendCounters:
        return SpendCounters(self.client)

    def rate_limits(self, backfill_ttl: float | None = None) -> RateLimits:
        return RateLimits(self.client, backfill_ttl)

    def auth_cache(self, settings: AuthCacheSettings) -> AuthCache:
        return AuthCache(self.client, memory_entries=settings.memory_entries, memory_ttl_seconds=settings.memory_ttl)

    def sensitive_route_pins(self) -> SensitiveRoutePins:
        return SensitiveRoutePins(self.client)

    def deployment_health(self) -> DeploymentHealth:
        return DeploymentHealth(self.client)

    def router_session_pins(self) -> RouterSessionPins:
        return RouterSessionPins(self.client)

    def active_teams(self, clock: Callable[[], float] | None = None) -> ActiveTeams:
        return ActiveTeams(self.client, clock)

    def transaction_buffer(self) -> TransactionBuffer:
        return TransactionBuffer(self.client)


def connect(redis_cache: RedisCache | None) -> RedisStores:
    settings: Final = None if redis_cache is None else redis_cache.store_settings
    if settings is None:
        return RedisStores(None)
    return RedisStores(RedisClient.connect(settings))
