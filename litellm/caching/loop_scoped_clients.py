import asyncio
import contextlib
import itertools
import threading
import time
import weakref
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final, Generic, Protocol, TypeVar

from litellm.litellm_core_utils.attribute_shapes import has_attributes

from .evicted_client_closer import running_loop_token


class _AsyncClosable(Protocol):
    def aclose(self) -> Awaitable[object]: ...


ClientT = TypeVar("ClientT")


@dataclass(frozen=True, slots=True)
class _KeptClient(Generic[ClientT]):
    client: ClientT
    loop: "weakref.ref[asyncio.AbstractEventLoop]"
    kept_at: float


async def _close_quietly(client: object) -> None:
    if not has_attributes(client, _AsyncClosable, "aclose"):
        return
    with contextlib.suppress(Exception):
        await client.aclose()


class LoopScopedClients(Generic[ClientT]):
    def __init__(
        self,
        lifetime_seconds: float = 600.0,
        close_delay_seconds: float = 60.0,
        max_clients: int = 200,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._lifetime_seconds: Final = lifetime_seconds
        self._close_delay_seconds: Final = close_delay_seconds
        self._max_clients: Final = max_clients
        self._clock: Final = clock
        self._lock: Final = threading.Lock()
        self._kept: MappingProxyType[tuple[str, int], _KeptClient[ClientT]] = MappingProxyType({})
        self._closing: frozenset[asyncio.Task[None]] = frozenset()

    def get(self, key: str) -> ClientT | None:
        loop_token: Final = running_loop_token()
        if loop_token is None:
            return None
        with self._lock:
            self._retire_locked()
            kept: Final = self._kept.get((key, loop_token))
        return None if kept is None else kept.client

    def keep(self, key: str, client: ClientT) -> ClientT | None:
        loop_token: Final = running_loop_token()
        if loop_token is None:
            return None
        loop: Final = asyncio.get_running_loop()
        with self._lock:
            existing: Final = self._kept.get((key, loop_token))
            if existing is not None:
                return existing.client
            self._kept = MappingProxyType(
                {**self._kept, (key, loop_token): _KeptClient(client, weakref.ref(loop), self._clock())}
            )
            self._retire_locked()
        return client

    def _retire_locked(self) -> None:
        now: Final = self._clock()
        expired_count: Final = sum(
            1
            for _ in itertools.takewhile(lambda kept: now - kept.kept_at >= self._lifetime_seconds, self._kept.values())
        )
        retiring_count: Final = max(expired_count, len(self._kept) - self._max_clients)
        if retiring_count <= 0:
            return
        retiring: Final = tuple(itertools.islice(self._kept.values(), retiring_count))
        self._kept = MappingProxyType(dict(itertools.islice(self._kept.items(), retiring_count, None)))
        for kept in retiring:
            self._close_later(kept)

    def _close_later(self, kept: _KeptClient[ClientT]) -> None:
        loop: Final = kept.loop()
        if loop is None:
            return
        with contextlib.suppress(RuntimeError):
            loop.call_soon_threadsafe(loop.call_later, self._close_delay_seconds, self._start_close, kept.client)

    def _start_close(self, client: ClientT) -> None:
        task: Final = asyncio.get_running_loop().create_task(_close_quietly(client))
        with self._lock:
            self._closing = self._closing | {task}
        task.add_done_callback(self._forget_close)

    def _forget_close(self, task: "asyncio.Task[None]") -> None:
        with self._lock:
            self._closing = self._closing - {task}
