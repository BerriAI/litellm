import asyncio
from collections.abc import Iterable, Sequence
from typing import Final

import pytest

from litellm.integrations.custom_logger_v3.capabilities import (
    CapabilityBackends,
    CapabilityFailed,
    CapabilityHost,
    Counters,
    Http,
    InMemoryKvBackend,
    Kv,
    Lookup,
    RedisCounterBackend,
    RedisKvBackend,
    Secrets,
    Sink,
)
from litellm.integrations.custom_logger_v3.contract import FailPolicy
from tests.unit.integrations.custom_logger_v3.capabilities.conftest import CountingFakeRedis, bind


class _UnreachablePipeline:
    """An external store whose every pipeline fails, or never answers when ``hang`` is set."""

    def __init__(self, hang: asyncio.Event | None) -> None:
        self._hang: Final = hang

    def incrby(self, name: str, amount: int = 1) -> object:
        return self

    def decrby(self, name: str, amount: int = 1) -> object:
        return self

    def expire(self, name: str, time: int, nx: bool = False) -> object:
        return self

    def get(self, name: str) -> object:
        return self

    def set(self, name: str, value: str, ex: int | None = None) -> object:
        return self

    def mget(self, keys: Iterable[str]) -> object:
        return self

    async def execute(self, raise_on_error: bool = True) -> Sequence[object]:
        if self._hang is not None:
            await self._hang.wait()
        raise ConnectionError("store unreachable")


class _UnreachableRedis:
    def __init__(self, hang: asyncio.Event | None = None) -> None:
        self._hang: Final = hang

    def pipeline(self, transaction: bool = True) -> _UnreachablePipeline:
        return _UnreachablePipeline(self._hang)


async def test_two_callbacks_with_the_same_raw_key_do_not_collide(host: CapabilityHost) -> None:
    round_: Final = host.round()
    first: Final = bind(round_, "alpha", {"hits": Counters()}).hits.incr("k", 1)
    second: Final = bind(round_, "beta", {"hits": Counters()}).hits.incr("k", 10)
    await round_.flush()

    assert (first.outcome, second.outcome) == (1, 10)


async def test_two_callbacks_declaring_the_same_namespace_share_keys(host: CapabilityHost) -> None:
    round_: Final = host.round()
    first: Final = bind(round_, "alpha", {"team": Counters(namespace="team_daily")}).team.incr("k", 1)
    second: Final = bind(round_, "beta", {"spend": Counters(namespace="team_daily")}).spend.incr("k", 10)
    await round_.flush()

    assert (first.outcome, second.outcome) == (1, 11)


async def test_a_namespace_cannot_reach_into_another_by_embedding_the_separator(host: CapabilityHost) -> None:
    round_: Final = host.round()
    nested: Final = bind(round_, "alpha", {"hits": Counters(namespace="a:b")}).hits.incr("c", 1)
    flat: Final = bind(round_, "alpha", {"hits": Counters(namespace="a")}).hits.incr("b:c", 10)
    await round_.flush()

    assert (nested.outcome, flat.outcome) == (1, 10)


async def test_one_flush_sends_one_pipeline_per_client_across_callbacks_and_kinds() -> None:
    shared: Final = CountingFakeRedis()
    host: Final = CapabilityHost(CapabilityBackends(counters=RedisCounterBackend(shared), kv=RedisKvBackend(shared)))
    round_: Final = host.round()
    alpha: Final = bind(round_, "alpha", {"hits": Counters(), "state": Kv()})
    beta: Final = bind(round_, "beta", {"limits": Counters(), "state": Kv()})
    results: Final = (
        alpha.hits.incr("k", 2),
        alpha.state.set("k", "v"),
        beta.limits.reserve("k", 3, limit=10),
        beta.state.get("k"),
    )

    await round_.flush()

    assert shared.pipeline_executions == 1
    assert all(not isinstance(result.outcome, CapabilityFailed) for result in results)


async def test_each_backend_client_gets_its_own_pipeline() -> None:
    counters_client: Final = CountingFakeRedis()
    kv_client: Final = CountingFakeRedis()
    host: Final = CapabilityHost(
        CapabilityBackends(counters=RedisCounterBackend(counters_client), kv=RedisKvBackend(kv_client))
    )
    round_: Final = host.round()
    caps: Final = bind(round_, "alpha", {"hits": Counters(), "state": Kv()})
    caps.hits.incr("k")
    caps.state.get("k")

    await round_.flush()

    assert (counters_client.pipeline_executions, kv_client.pipeline_executions) == (1, 1)


async def test_a_denied_reservation_costs_one_compensating_pipeline_in_the_same_flush() -> None:
    client: Final = CountingFakeRedis()
    host: Final = CapabilityHost(CapabilityBackends(counters=RedisCounterBackend(client), kv=RedisKvBackend(client)))
    round_: Final = host.round()
    caps: Final = bind(round_, "alpha", {"hits": Counters()})
    caps.hits.reserve("k", 11, limit=10)

    await round_.flush()

    assert client.pipeline_executions == 2
    assert await client.get("litellm:cb3:counters:alpha:k") == b"0"


async def test_backend_errors_fail_closed_capabilities_and_hand_fail_open_ones_a_value() -> None:
    unreachable: Final = _UnreachableRedis()
    host: Final = CapabilityHost(
        CapabilityBackends(counters=RedisCounterBackend(unreachable), kv=RedisKvBackend(unreachable))
    )
    round_: Final = host.round()
    strict: Final = bind(round_, "strict", {"hits": Counters(fail_policy=FailPolicy.fail_closed)}).hits.incr("k")
    lenient: Final = bind(round_, "lenient", {"state": Kv(fail_policy=FailPolicy.fail_open)}).state.get("k")

    await round_.flush()

    assert isinstance(strict.outcome, CapabilityFailed)
    assert round_.failed_closed("strict") == strict.outcome
    assert isinstance(lenient.outcome, CapabilityFailed)
    assert not lenient.outcome.timed_out
    assert round_.failed_closed("lenient") is None


async def test_an_op_past_its_deadline_times_out_without_holding_other_clients() -> None:
    never: Final = asyncio.Event()
    host: Final = CapabilityHost(
        CapabilityBackends(counters=RedisCounterBackend(_UnreachableRedis(hang=never)), kv=InMemoryKvBackend())
    )
    round_: Final = host.round()
    caps: Final = bind(round_, "alpha", {"hits": Counters(deadline_ms=1), "state": Kv()})
    slow: Final = caps.hits.incr("k")
    fast: Final = caps.state.get("k")

    await round_.flush()

    assert slow.outcome == CapabilityFailed(reason="deadline of 1ms exceeded", timed_out=True)
    assert fast.outcome is None
    assert round_.failed_closed("alpha") == slow.outcome


@pytest.mark.parametrize(
    ("declaration", "call"),
    [
        pytest.param(Lookup(), lambda handle: handle.get("k"), id="lookup"),
        pytest.param(Sink(fail_policy=FailPolicy.fail_closed), lambda handle: handle.emit("{}"), id="sink"),
        pytest.param(Http(hosts=("example.com",)), lambda handle: handle.request("GET", "/"), id="http"),
        pytest.param(Secrets(), lambda handle: handle.get("token"), id="secrets"),
    ],
)
async def test_stubbed_kinds_resolve_every_op_to_a_failure(host: CapabilityHost, declaration, call) -> None:
    round_: Final = host.round()
    pending: Final = call(getattr(bind(round_, "alpha", {"stub": declaration}), "stub"))
    await round_.flush()

    assert pending.outcome == CapabilityFailed(reason="not implemented in the draft")
    assert round_.failed_closed("alpha") == pending.outcome


async def test_undeclared_capabilities_are_not_reachable(host: CapabilityHost) -> None:
    caps: Final = bind(host.round(), "alpha", {"hits": Counters()})

    with pytest.raises(AttributeError):
        caps.state  # noqa: B018  # the attribute access is the behavior under test
