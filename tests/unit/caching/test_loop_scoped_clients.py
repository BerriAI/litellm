import asyncio
import gc
import threading
import weakref
from collections.abc import Callable
from typing import Final
from unittest.mock import MagicMock

import pytest

from litellm.caching.loop_scoped_clients import LoopScopedClients

LIFETIME_SECONDS: Final = 600.0


class _Client:
    def __init__(self) -> None:
        self.loop: Final = asyncio.get_running_loop()
        self.closed_on: asyncio.AbstractEventLoop | None = None
        self.closed: Final = asyncio.Event()

    async def aclose(self) -> None:
        self.closed_on = asyncio.get_running_loop()
        self.closed.set()


async def _yield_to_the_loop() -> None:
    for _ in range(5):
        await asyncio.sleep(0)


def _clients(close_delay_seconds: float = 0.0, max_clients: int = 200) -> tuple[LoopScopedClients[_Client], MagicMock]:
    clock: Final = MagicMock(return_value=0.0)
    clients: Final = LoopScopedClients[_Client](
        lifetime_seconds=LIFETIME_SECONDS,
        close_delay_seconds=close_delay_seconds,
        max_clients=max_clients,
        clock=clock,
    )
    return clients, clock


def test_a_loop_reuses_the_first_client_kept_under_each_key() -> None:
    clients, _ = _clients()

    async def exercise() -> None:
        first: Final = _Client()
        second: Final = _Client()
        other: Final = _Client()

        assert clients.get("cluster") is None
        assert clients.keep("cluster", first) is first
        assert clients.keep("cluster", second) is first
        assert clients.keep("other", other) is other
        assert clients.get("cluster") is first
        assert clients.get("other") is other

    asyncio.run(exercise())


def test_nothing_is_kept_outside_a_running_loop() -> None:
    clients, _ = _clients()

    assert clients.keep("cluster", MagicMock()) is None
    assert clients.get("cluster") is None


def test_another_loop_never_sees_a_loops_client() -> None:
    clients, _ = _clients()

    async def keep_one() -> None:
        clients.keep("cluster", _Client())

    async def look_up() -> _Client | None:
        return clients.get("cluster")

    asyncio.run(keep_one())

    assert asyncio.run(look_up()) is None


def test_a_client_is_replaced_and_closed_on_its_loop_once_its_lifetime_ends() -> None:
    clients, clock = _clients()

    async def exercise() -> None:
        client: Final = _Client()
        clients.keep("cluster", client)

        clock.return_value = LIFETIME_SECONDS - 1
        assert clients.get("cluster") is client
        await _yield_to_the_loop()
        assert not client.closed.is_set()

        clock.return_value = LIFETIME_SECONDS
        assert clients.get("cluster") is None
        await asyncio.wait_for(client.closed.wait(), timeout=5)
        assert client.closed_on is client.loop

    asyncio.run(exercise())


def test_a_replaced_client_stays_open_until_the_close_delay_passes() -> None:
    clients, clock = _clients(close_delay_seconds=3600.0)

    async def exercise() -> None:
        client: Final = _Client()
        clients.keep("cluster", client)

        clock.return_value = LIFETIME_SECONDS
        assert clients.get("cluster") is None
        await _yield_to_the_loop()

        assert not client.closed.is_set()

    asyncio.run(exercise())


def test_the_oldest_client_is_closed_once_more_than_the_cap_are_kept() -> None:
    clients, clock = _clients(max_clients=2)

    async def exercise() -> None:
        oldest: Final = _Client()
        newer: Final = _Client()
        newest: Final = _Client()
        clients.keep("oldest", oldest)
        clock.return_value = 1.0
        clients.keep("newer", newer)
        clock.return_value = 2.0
        clients.keep("newest", newest)

        await asyncio.wait_for(oldest.closed.wait(), timeout=5)
        assert clients.get("oldest") is None
        assert clients.get("newer") is newer
        assert clients.get("newest") is newest
        assert not newer.closed.is_set()
        assert not newest.closed.is_set()

    asyncio.run(exercise())


def test_a_client_kept_on_another_threads_loop_is_closed_on_that_loop() -> None:
    clients, clock = _clients()
    owner_loop: Final = asyncio.new_event_loop()
    owner_thread: Final = threading.Thread(target=owner_loop.run_forever, daemon=True)
    owner_thread.start()

    async def keep_one() -> _Client:
        client: Final = _Client()
        clients.keep("cluster", client)
        return client

    async def look_up_after_the_lifetime() -> None:
        clock.return_value = LIFETIME_SECONDS
        clients.get("cluster")

    try:
        client: Final = asyncio.run_coroutine_threadsafe(keep_one(), owner_loop).result(timeout=5)
        asyncio.run(look_up_after_the_lifetime())
        asyncio.run_coroutine_threadsafe(asyncio.wait_for(client.closed.wait(), timeout=5), owner_loop).result(
            timeout=10
        )

        assert client.closed_on is owner_loop
    finally:
        owner_loop.call_soon_threadsafe(owner_loop.stop)
        owner_thread.join(timeout=5)
        owner_loop.close()


def test_a_client_retired_while_its_loop_is_stopped_is_closed_when_that_loop_runs_again() -> None:
    clients, clock = _clients()
    stopped_loop: Final = asyncio.new_event_loop()

    async def keep_one() -> _Client:
        client: Final = _Client()
        clients.keep("cluster", client)
        return client

    async def look_up_after_the_lifetime() -> None:
        clock.return_value = LIFETIME_SECONDS
        clients.get("cluster")

    try:
        client: Final = stopped_loop.run_until_complete(keep_one())
        asyncio.run(look_up_after_the_lifetime())
        assert not client.closed.is_set()

        stopped_loop.run_until_complete(asyncio.wait_for(client.closed.wait(), timeout=5))

        assert client.closed_on is stopped_loop
    finally:
        stopped_loop.close()


def _keep_on_a_loop_that_is_closed(clients: LoopScopedClients[_Client]) -> "weakref.ref[_Client]":
    async def keep_one() -> "weakref.ref[_Client]":
        client: Final = _Client()
        clients.keep("cluster", client)
        return weakref.ref(client)

    return asyncio.run(keep_one())


def _keep_on_a_loop_left_open(clients: LoopScopedClients[_Client]) -> "weakref.ref[_Client]":
    async def keep_one() -> "weakref.ref[_Client]":
        client: Final = _Client()
        clients.keep("cluster", client)
        return weakref.ref(client)

    return asyncio.new_event_loop().run_until_complete(keep_one())


@pytest.mark.parametrize("keep_on_a_stopped_loop", [_keep_on_a_loop_that_is_closed, _keep_on_a_loop_left_open])
def test_a_stopped_loops_client_is_let_go_once_its_lifetime_ends(
    keep_on_a_stopped_loop: Callable[[LoopScopedClients[_Client]], "weakref.ref[_Client]"],
) -> None:
    clients, clock = _clients()
    stopped_loop_client: Final = keep_on_a_stopped_loop(clients)

    async def use_another_loop() -> None:
        clients.get("cluster")
        await _yield_to_the_loop()

    clock.return_value = LIFETIME_SECONDS - 1
    asyncio.run(use_another_loop())
    gc.collect()
    assert stopped_loop_client() is not None, "a stopped loop's client was let go before its lifetime ended"

    clock.return_value = LIFETIME_SECONDS
    asyncio.run(use_another_loop())
    gc.collect()

    assert stopped_loop_client() is None
