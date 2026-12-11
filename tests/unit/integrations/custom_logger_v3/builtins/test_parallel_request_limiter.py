import asyncio
from collections.abc import Mapping
from types import MappingProxyType
from typing import Final

from litellm.integrations.custom_logger_v3.authoring import CallbackV3, hook
from litellm.integrations.custom_logger_v3.builtins.parallel_request_limiter import (
    STATUSES,
    ParallelRequestLimiter,
    RateLimitStatuses,
)
from litellm.integrations.custom_logger_v3.capabilities import (
    BoundCapabilities,
    CapabilityBackends,
    CapabilityHost,
    Counters,
    CountersHandle,
    RedisCounterBackend,
    RedisKvBackend,
    ReserveResult,
)
from litellm.integrations.custom_logger_v3.contract import Hook, Record
from litellm.integrations.custom_logger_v3.executor import HookOutcome
from litellm.integrations.custom_logger_v3.keys import Key, OutputKey, RecordKey
from litellm.integrations.custom_logger_v3.manifest import OutputDecl
from litellm.integrations.custom_logger_v3.outcomes import Abort, Ask, Patch
from litellm.integrations.custom_logger_v3.planner import InvalidManifest
from litellm.integrations.custom_logger_v3.registry import Registry, load_registry
from litellm.integrations.custom_logger_v3.view import MappingSource, View
from tests.unit.integrations.custom_logger_v3.capabilities.conftest import CountingFakeRedis

SPEND_RESERVED: Final = OutputKey("spend_guard", "reserved")


class SpendGuard(CallbackV3):
    name = "spend_guard"
    counters = Counters()
    outputs = (OutputDecl("reserved", "ReserveResult"),)

    @hook("pre_call", reads=(), writes=(SPEND_RESERVED,), may_abort=True)
    def check(self, view: View, caps: BoundCapabilities) -> Ask:
        counters: Final = caps.counters
        assert isinstance(counters, CountersHandle)
        return Ask(counters.reserve("team-a", 1, limit=100))

    @check.decide
    def decided(self, view: View, caps: BoundCapabilities, asked: Ask) -> Abort | Patch:
        result: Final = asked.outcomes[0]
        if not isinstance(result, ReserveResult) or not result.allowed:
            return Abort(402, "team budget exhausted")
        return Patch().set(SPEND_RESERVED, result)


def _source(rpm_limit: int | None, max_parallel_requests: int | None) -> MappingSource:
    limits: Final = MappingProxyType(
        {"key": "hashed-key", "rpm_limit": rpm_limit, "max_parallel_requests": max_parallel_requests}
    )
    return MappingSource(MappingProxyType({RecordKey(Record.key_limits): limits}))


def _registry(client: CountingFakeRedis, *callbacks: CallbackV3) -> Registry:
    host: Final = CapabilityHost(CapabilityBackends(counters=RedisCounterBackend(client), kv=RedisKvBackend(client)))
    registry: Final = load_registry(callbacks, host)
    assert not isinstance(registry, InvalidManifest), registry
    return registry


def _with_outputs(source: MappingSource, outcome: HookOutcome) -> MappingSource:
    carried: Final[Mapping[Key, object]] = {**source.values, **outcome.outputs}
    return MappingSource(MappingProxyType(carried))


async def test_the_limiter_and_a_budget_writer_share_one_stage_and_one_redis_pipeline() -> None:
    client: Final = CountingFakeRedis()
    registry: Final = _registry(client, ParallelRequestLimiter(), SpendGuard())

    outcome: Final = await registry.run(Hook.pre_call, _source(rpm_limit=10, max_parallel_requests=5))

    assert registry.plans.plans[Hook.pre_call].writer_stages == ((0, 1),)
    assert client.pipeline_executions == 1
    assert outcome.terminal is None
    statuses: Final = outcome.outputs[STATUSES]
    assert isinstance(statuses, RateLimitStatuses)
    assert [(status.limit_type, status.allowed, status.current) for status in statuses.statuses] == [
        ("rpm", True, 1),
        ("max_parallel_requests", True, 1),
    ]
    assert isinstance(outcome.outputs[SPEND_RESERVED], ReserveResult)


async def test_a_request_over_the_parallel_limit_is_refused_and_its_peers_reservation_released() -> None:
    client: Final = CountingFakeRedis()
    registry: Final = _registry(client, ParallelRequestLimiter(), SpendGuard())
    source: Final = _source(rpm_limit=None, max_parallel_requests=1)
    first: Final = await registry.run(Hook.pre_call, source)

    refused: Final = await registry.run(Hook.pre_call, source)

    assert first.terminal is None
    assert isinstance(refused.terminal, Abort) and refused.terminal.status == 429
    assert await client.get("litellm:cb3:counters:spend_guard:team-a") == b"1"


async def test_post_call_frees_the_parallel_slot_for_the_next_request() -> None:
    client: Final = CountingFakeRedis()
    registry: Final = _registry(client, ParallelRequestLimiter())
    source: Final = _source(rpm_limit=None, max_parallel_requests=1)
    first: Final = await registry.run(Hook.pre_call, source)

    released: Final = await registry.run(Hook.post_call, _with_outputs(source, first))
    await asyncio.gather(*released.background)
    second: Final = await registry.run(Hook.pre_call, source)

    assert second.terminal is None


async def test_a_key_without_limits_never_touches_the_store() -> None:
    client: Final = CountingFakeRedis()
    registry: Final = _registry(client, ParallelRequestLimiter())

    outcome: Final = await registry.run(Hook.pre_call, _source(rpm_limit=None, max_parallel_requests=None))

    assert (outcome.terminal, client.pipeline_executions) == (None, 0)
