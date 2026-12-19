"""A Redis stand-in for ``PodLockManager``: values JSON-encoded the way ``RedisCache`` stores them, and keys that
expire on a clock the test moves. ``ClockedLockStore`` has no Lua, so the manager takes its GET fallbacks.
``ScriptedClockedLockStore`` runs the manager's compare-and-delete and compare-and-expire scripts."""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field


@dataclass
class ClockedLockStore:
    now: float = 0.0
    values: dict[str, str] = field(default_factory=dict)
    expires_at: dict[str, float] = field(default_factory=dict)

    def raw(self, key: str) -> str | None:
        if key in self.values and self.now >= self.expires_at[key]:
            del self.values[key]
            del self.expires_at[key]
        return self.values.get(key)

    async def async_set_cache(
        self, key: str, value: object, nx: bool = False, ttl: int | None = None, **_: object
    ) -> bool | None:
        assert ttl is not None, "a lock without a TTL never frees"
        if nx and self.raw(key) is not None:
            return None
        self.values[key] = json.dumps(value)
        self.expires_at[key] = self.now + ttl
        return True

    async def async_get_cache(self, key: str, **_: object) -> object:
        stored = self.raw(key)
        return None if stored is None else json.loads(stored)

    async def async_delete_cache(self, key: str, **_: object) -> int:
        if self.raw(key) is None:
            return 0
        del self.values[key]
        del self.expires_at[key]
        return 1

    async def async_refresh_ttl(self, key: str, ttl: int | None = None) -> bool:
        if ttl is None or self.raw(key) is None:
            return False
        self.expires_at[key] = self.now + ttl
        return True


@dataclass
class ScriptedClockedLockStore(ClockedLockStore):
    def async_register_script(self, script: str) -> Callable[..., Awaitable[object]]:
        expires: bool = '"expire"' in script

        async def run(keys: Sequence[str], args: Sequence[object]) -> int:
            key = keys[0]
            if self.raw(key) != args[0]:
                return 0
            if expires:
                self.expires_at[key] = self.now + int(str(args[1]))
                return 1
            del self.values[key]
            del self.expires_at[key]
            return 1

        return run
