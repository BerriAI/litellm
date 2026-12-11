from collections.abc import Mapping, Sequence
from typing import Final

import fakeredis
import pytest

from litellm.integrations.custom_logger_v3.capabilities import (
    BoundCapabilities,
    CapabilityBackends,
    CapabilityDeclaration,
    CapabilityHost,
    CapabilityRound,
    InMemoryCounterBackend,
    InMemoryKvBackend,
    InMemoryStore,
    RedisCounterBackend,
    RedisKvBackend,
)

START: Final = 1_700_000_000.0


class FakeClock:
    def __init__(self, now: float = START) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds

    def move_to(self, now: float) -> None:
        self.now = now


class CountingFakeRedis(fakeredis.FakeAsyncRedis):
    """A fakeredis server that counts how many pipelines were executed against it."""

    def __init__(self) -> None:
        super().__init__(server=fakeredis.FakeServer())
        self.pipeline_executions = 0

    def pipeline(self, transaction: bool = True, shard_hint: str | None = None):
        pipe: Final = super().pipeline(transaction, shard_hint)
        execute: Final = pipe.execute

        async def counted_execute(raise_on_error: bool = True) -> Sequence[object]:
            self.pipeline_executions += 1
            return await execute(raise_on_error)

        pipe.execute = counted_execute
        return pipe


def memory_backends(clock: FakeClock) -> CapabilityBackends:
    return CapabilityBackends(
        counters=InMemoryCounterBackend(InMemoryStore(clock)), kv=InMemoryKvBackend(InMemoryStore(clock))
    )


def redis_backends(client: CountingFakeRedis) -> CapabilityBackends:
    return CapabilityBackends(counters=RedisCounterBackend(client), kv=RedisKvBackend(client))


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture(params=["memory", "redis"])
def host(request: pytest.FixtureRequest, clock: FakeClock) -> CapabilityHost:
    backends: Final = memory_backends(clock) if request.param == "memory" else redis_backends(CountingFakeRedis())
    return CapabilityHost(backends, clock=clock)


def bind(
    round_: CapabilityRound, callback: str, declarations: Mapping[str, CapabilityDeclaration]
) -> BoundCapabilities:
    return round_.bind(callback, {name: declaration.decl(name) for name, declaration in declarations.items()})
