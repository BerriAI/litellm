import asyncio
import os
from collections.abc import Iterator
from datetime import datetime, timedelta, timezone
from typing import Final

import litellm
import pytest
from litellm.caching.dual_cache import DualCache
from litellm.caching.redis_cache import RedisCache
from litellm.router_strategy.budget_limiter import RouterBudgetLimiting
from litellm.types.caching import RedisPipelineIncrementOperation, RedisWindow
from litellm.types.utils import BudgetConfig
from redis import Redis

WINDOWS: Final = {"openai": ("1d", 86400), "vertex_ai": ("1h", 3600)}
SPEND_KEYS: Final = {provider: f"provider_spend:{provider}:{window}" for provider, (window, _) in WINDOWS.items()}
START_KEYS: Final = tuple(f"provider_budget_start_time:{provider}" for provider in WINDOWS)


@pytest.fixture
def redis_client(monkeypatch: pytest.MonkeyPatch) -> Iterator[Redis]:
    monkeypatch.setattr(litellm, "callbacks", [])
    with Redis(host=os.environ["REDIS_HOST"], port=int(os.environ["REDIS_PORT"]), decode_responses=True) as client:
        client.delete(*SPEND_KEYS.values(), *START_KEYS)
        yield client
        client.delete(*SPEND_KEYS.values(), *START_KEYS)


def _limiter() -> RouterBudgetLimiting:
    return RouterBudgetLimiting(
        dual_cache=DualCache(redis_cache=RedisCache(host=os.environ["REDIS_HOST"], port=int(os.environ["REDIS_PORT"]))),
        provider_budget_config={
            provider: BudgetConfig(budget_duration=window, max_budget=100) for provider, (window, _) in WINDOWS.items()
        },
    )


async def _windows_opened(redis_client: Redis) -> bool:
    for _ in range(100):
        if all(int(redis_client.ttl(key)) > 0 for key in SPEND_KEYS.values()):
            return True
        await asyncio.sleep(0.1)
    return False


@pytest.mark.asyncio
async def test_spend_written_to_redis_by_another_instance_is_pulled_into_memory(redis_client: Redis) -> None:
    limiter: Final = _limiter()
    assert await _windows_opened(redis_client)
    elsewhere: Final = {SPEND_KEYS["openai"]: 50.0, SPEND_KEYS["vertex_ai"]: 75.0}
    for key, value in elsewhere.items():
        redis_client.set(key, str(value), keepttl=True)
    await limiter._sync_in_memory_spend_with_redis()
    in_memory: Final = {key: await limiter.dual_cache.in_memory_cache.async_get_cache(key) for key in elsewhere}
    assert in_memory == elsewhere
    assert await limiter._get_current_provider_spend("openai") == 50.0


@pytest.mark.asyncio
async def test_budget_reset_time_follows_the_redis_window_expiry(redis_client: Redis) -> None:
    limiter: Final = _limiter()
    assert await _windows_opened(redis_client)
    assert await limiter._get_current_provider_budget_reset_at("anthropic") is None
    reset_times: Final = {
        provider: await limiter._get_current_provider_budget_reset_at(provider) for provider in WINDOWS
    }
    now: Final = datetime.now(timezone.utc)
    drift: Final = {
        provider: abs(
            (datetime.fromisoformat(str(reset_times[provider])) - (now + timedelta(seconds=seconds))).total_seconds()
        )
        for provider, (_, seconds) in WINDOWS.items()
    }
    assert all(seconds < 5 for seconds in drift.values()), (reset_times, drift)


SHORT_SPEND_KEY: Final = "provider_spend:openai:2s"


def _unconfigured_limiter() -> RouterBudgetLimiting:
    return RouterBudgetLimiting(
        dual_cache=DualCache(redis_cache=RedisCache(host=os.environ["REDIS_HOST"], port=int(os.environ["REDIS_PORT"]))),
        provider_budget_config=None,
    )


async def _charge(limiter: RouterBudgetLimiting, cost: float) -> None:
    await limiter._increment_spend_for_key(
        budget_config=BudgetConfig(budget_duration="2s", max_budget=100),
        spend_key=SHORT_SPEND_KEY,
        start_time_key="provider_budget_start_time:openai",
        response_cost=cost,
    )


@pytest.mark.asyncio
async def test_an_instance_that_starts_mid_window_keeps_the_window_it_finds(redis_client: Redis) -> None:
    redis_client.delete(SHORT_SPEND_KEY)
    await _charge(_unconfigured_limiter(), 1.0)
    opened_at: Final = redis_client.get(START_KEYS[0])
    await asyncio.sleep(0.5)

    await _charge(_unconfigured_limiter(), 1.0)

    assert redis_client.get(START_KEYS[0]) == opened_at
    assert int(redis_client.pttl(START_KEYS[0])) <= 1500


@pytest.mark.asyncio
async def test_a_window_start_that_outlives_its_window_is_replaced(redis_client: Redis) -> None:
    redis_client.delete(SHORT_SPEND_KEY)
    redis_client.set(START_KEYS[0], "1000.0", ex=60)
    limiter: Final = _unconfigured_limiter()

    await _charge(limiter, 1.0)

    assert abs(float(str(redis_client.get(START_KEYS[0]))) - datetime.now(timezone.utc).timestamp()) < 2
    assert 0 < int(redis_client.pttl(START_KEYS[0])) <= 2000


@pytest.mark.asyncio
async def test_instances_that_roll_over_together_share_one_window(redis_client: Redis) -> None:
    redis_client.delete(SHORT_SPEND_KEY)
    limiters: Final = tuple(_unconfigured_limiter() for _ in range(4))
    await asyncio.gather(*(_charge(limiter, 1.0) for limiter in limiters))
    await asyncio.sleep(2.1)
    await asyncio.gather(*(_charge(limiter, 0.25) for limiter in limiters for _ in range(5)))
    await asyncio.gather(*(limiter._push_in_memory_increments_to_redis() for limiter in limiters))

    assert float(str(redis_client.get(SHORT_SPEND_KEY))) == 5.0
    assert 0 < int(redis_client.pttl(SHORT_SPEND_KEY)) <= 2000


@pytest.mark.asyncio
async def test_an_instance_joining_a_window_ignores_the_counter_of_the_last_one(redis_client: Redis) -> None:
    opener: Final = _unconfigured_limiter()
    joiner: Final = _unconfigured_limiter()
    await _charge(opener, 0.25)
    redis_client.set(SHORT_SPEND_KEY, "9.0", px=100)

    await _charge(joiner, 0.5)

    assert await joiner.dual_cache.in_memory_cache.async_get_cache(SHORT_SPEND_KEY) == 0.5


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("held_ms", "remaining_ms", "spend", "expires_ms"),
    [
        pytest.param(None, 60_000, 2.0, 60_000, id="no counter yet"),
        pytest.param(40_000, 41_000, 9.0, 40_000, id="same window, clocks a second apart"),
        pytest.param(20_000, 55_000, 9.0, 20_000, id="window this instance opened on its own"),
        pytest.param(900, 59_000, 2.0, 59_000, id="counter left from the last window"),
        pytest.param(59_000, 50, 7.0, 59_000, id="increment left from the last window"),
    ],
)
async def test_an_increment_only_reaches_the_window_it_belongs_to(
    redis_client: Redis, held_ms: int | None, remaining_ms: int, spend: float, expires_ms: int
) -> None:
    redis_client.delete(SHORT_SPEND_KEY)
    if held_ms is not None:
        redis_client.set(SHORT_SPEND_KEY, "7.0", px=held_ms)

    await RedisCache(host=os.environ["REDIS_HOST"], port=int(os.environ["REDIS_PORT"])).async_increment_pipeline(
        [
            RedisPipelineIncrementOperation(
                key=SHORT_SPEND_KEY,
                increment_value=2.0,
                ttl=None,
                window=RedisWindow(remaining_ms=remaining_ms, length_ms=60_000),
            )
        ]
    )

    assert float(str(redis_client.get(SHORT_SPEND_KEY))) == spend
    assert abs(int(redis_client.pttl(SHORT_SPEND_KEY)) - expires_ms) < 500
