import asyncio
import gc
import weakref
from typing import Final

from litellm.caching.loop_scoped_clients import LoopScopedClients


class _ManualClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


class _LoopBoundClient:
    """Holds its loop alive, as redis-py's async clients do."""

    def __init__(self) -> None:
        self.loop: Final = asyncio.get_running_loop()


def test_a_loop_keeps_the_first_client_stored_under_each_key() -> None:
    clients: Final = LoopScopedClients[object]()
    first: Final = object()
    second: Final = object()
    other: Final = object()

    async def exercise() -> None:
        assert clients.get("cluster") is None
        assert clients.keep("cluster", first) is first
        assert clients.keep("cluster", second) is first
        assert clients.keep("pubsub", other) is other
        assert clients.get("cluster") is first
        assert clients.get("pubsub") is other

    asyncio.run(exercise())


def test_nothing_is_kept_outside_a_running_loop() -> None:
    clients: Final = LoopScopedClients[object]()

    assert clients.keep("cluster", object()) is None
    assert clients.get("cluster") is None


def test_another_loop_never_sees_a_loops_client() -> None:
    clients: Final = LoopScopedClients[object]()
    first_loop_client: Final = object()

    async def keep_one() -> None:
        clients.keep("cluster", first_loop_client)

    async def look_up() -> object | None:
        return clients.get("cluster")

    asyncio.run(keep_one())

    assert asyncio.run(look_up()) is None


def test_a_closed_loop_gives_up_its_clients() -> None:
    clients: Final = LoopScopedClients[_LoopBoundClient]()

    async def keep_a_client() -> "weakref.ref[_LoopBoundClient]":
        client: Final = _LoopBoundClient()
        clients.keep("cluster", client)
        return weakref.ref(client)

    first_client: Final = asyncio.run(keep_a_client())
    gc.collect()
    assert first_client() is not None, "the client was let go before another loop needed a client"

    asyncio.run(keep_a_client())
    gc.collect()

    assert first_client() is None


def test_a_loop_dropped_without_closing_gives_up_its_clients_once_idle() -> None:
    idle_seconds: Final = 600.0
    clock: Final = _ManualClock()
    clients: Final = LoopScopedClients[_LoopBoundClient](idle_seconds=idle_seconds, clock=clock)

    async def keep_a_client(key: str) -> "weakref.ref[_LoopBoundClient]":
        client: Final = _LoopBoundClient()
        clients.keep(key, client)
        return weakref.ref(client)

    dropped_loop = asyncio.new_event_loop()
    dropped_loop_client: Final = dropped_loop.run_until_complete(keep_a_client("cluster"))
    del dropped_loop

    clock.now = idle_seconds - 1
    asyncio.run(keep_a_client("cluster"))
    gc.collect()
    assert dropped_loop_client() is not None, "an idle loop's client was let go before the idle window passed"

    clock.now = idle_seconds
    asyncio.run(keep_a_client("cluster"))
    gc.collect()

    assert dropped_loop_client() is None


def test_a_running_loop_keeps_its_clients_past_the_idle_window() -> None:
    idle_seconds: Final = 600.0
    clock: Final = _ManualClock()
    clients: Final = LoopScopedClients[object](idle_seconds=idle_seconds, clock=clock)
    cluster_client: Final = object()

    async def exercise() -> None:
        clients.keep("cluster", cluster_client)
        clock.now = idle_seconds * 10
        clients.keep("pubsub", object())

        assert clients.get("cluster") is cluster_client

    asyncio.run(exercise())
