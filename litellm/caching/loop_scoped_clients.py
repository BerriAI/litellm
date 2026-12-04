"""Async clients kept for the life of the event loop they were built on.

redis-py's async ``RedisCluster`` owns its node connections and is built to live long,
with health checks, keepalive and its own topology refresh. Kept in the TTL-bound,
size-capped LLM client cache, it was rebuilt every ten minutes, or on every call once
provider clients filled that cache, and each old one was freed without being closed,
which redis-py logs as "Unclosed RedisCluster client". One per loop is kept here instead.

A kept client holds its loop alive, so a loop gives up its clients once it is closed,
or once it is not running and they are older than ``idle_seconds``, which covers a
loop the app dropped without closing.
"""

import asyncio
import threading
import time
import weakref
from collections.abc import Callable
from dataclasses import dataclass
from typing import Final, Generic, TypeVar

from .evicted_client_closer import running_loop_token

ClientT = TypeVar("ClientT")


@dataclass(frozen=True, slots=True)
class _KeptClient(Generic[ClientT]):
    client: ClientT
    loop: "weakref.ref[asyncio.AbstractEventLoop]"
    kept_at: float


class LoopScopedClients(Generic[ClientT]):
    def __init__(self, idle_seconds: float = 600.0, clock: Callable[[], float] = time.monotonic) -> None:
        self._idle_seconds: Final = idle_seconds
        self._clock: Final = clock
        self._kept: Final[dict[tuple[str, int], _KeptClient[ClientT]]] = {}  # mutable-ok: shared across loops
        self._lock: Final = threading.Lock()

    def get(self, key: str) -> ClientT | None:
        """The client kept under ``key`` for the running loop, if any."""
        loop_token: Final = running_loop_token()
        if loop_token is None:
            return None
        kept: Final = self._kept.get((key, loop_token))
        return None if kept is None else kept.client

    def keep(self, key: str, client: ClientT) -> ClientT | None:
        """Keep ``client`` for the running loop and return the client kept under ``key``.

        Returns None outside a running loop, where there is no loop to scope it to.
        """
        loop_token: Final = running_loop_token()
        if loop_token is None:
            return None
        kept_client: Final = _KeptClient(client, weakref.ref(asyncio.get_running_loop()), self._clock())
        with self._lock:
            self._release_stale_locked()
            return self._kept.setdefault((key, loop_token), kept_client).client

    def _release_stale_locked(self) -> None:
        now: Final = self._clock()
        stale: Final = tuple(key for key, kept in self._kept.items() if self._is_stale(kept, now))
        for key in stale:
            del self._kept[key]

    def _is_stale(self, kept: _KeptClient[ClientT], now: float) -> bool:
        loop: Final = kept.loop()
        if loop is None or loop.is_closed():
            return True
        return not loop.is_running() and now - kept.kept_at >= self._idle_seconds
