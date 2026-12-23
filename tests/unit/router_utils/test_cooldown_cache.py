import time
from typing import Final

import pytest

from litellm.redis.stores.connection import connect
from litellm.redis.stores.router_cooldowns import RouterCooldownStore
from litellm.router_utils.cooldown_cache import CooldownCache, CooldownCacheValue

@pytest.mark.parametrize("message", ("Short error", "Rate limit " + "secret" * 100))
@pytest.mark.parametrize("ttl", (None, 5.5, 30.0))
def test_cooldown_masks_exception_and_preserves_status_timestamp_and_ttl(message: str, ttl: float | None) -> None:
    now: Final = time.time()
    store: Final = RouterCooldownStore(connect(None).router_cooldowns())
    cache: Final = CooldownCache(store, default_cooldown_time=60.0, clock=lambda: now)
    cache.add_deployment_to_cooldown("dep", Exception(message), 429, ttl)
    expected_ttl: Final = 60.0 if ttl is None else ttl
    expected_message: Final = message if len(message) <= 50 else message[:50] + "*" * (len(message) - 50)
    assert cache.get_active_cooldowns(["dep"], None) == [
        (
            "dep",
            {
                "exception_received": expected_message,
                "status_code": "429",
                "timestamp": now,
                "cooldown_time": expected_ttl,
            },
        )
    ]


@pytest.mark.asyncio
async def test_sync_and_async_router_cooldown_surfaces_share_active_state() -> None:
    now: Final = time.time()
    store: Final = RouterCooldownStore(connect(None).router_cooldowns())
    cache: Final = CooldownCache(store, default_cooldown_time=60.0, clock=lambda: now)
    cache.add_deployment_to_cooldown("dep", Exception("unavailable"), 503, 30.0)
    expected: Final = [
        ("dep", {"exception_received": "unavailable", "status_code": "503", "timestamp": now, "cooldown_time": 30.0})
    ]
    assert cache.get_active_cooldowns(["absent", "dep"], None) == expected
    assert await cache.async_get_active_cooldowns(["absent", "dep"], None) == expected
    assert cache.get_min_cooldown(["dep"], None) == 30.0
    assert cache.get_min_cooldown(["absent"], None) == 60.0


@pytest.mark.parametrize(("elapsed", "left"), ((0.0, 600), (400.5, 200), (599.2, 1), (600.0, 1)))
def test_seconds_left_is_what_remains_of_the_cooldown_and_never_under_a_second(elapsed: float, left: int) -> None:
    cooled_at: Final = 1_700_000_000.0
    store: Final = RouterCooldownStore(connect(None).router_cooldowns())
    cache: Final = CooldownCache(store, default_cooldown_time=60.0, clock=lambda: cooled_at + elapsed)
    cooldown: Final = CooldownCacheValue(
        exception_received="rate limited", status_code="429", timestamp=cooled_at, cooldown_time=600.0
    )

    assert cache.seconds_left(cooldown) == left


def test_cooling_a_deployment_again_keeps_it_out_past_the_first_deadline() -> None:
    store: Final = RouterCooldownStore(connect(None).router_cooldowns())
    cache: Final = CooldownCache(store, default_cooldown_time=60.0)
    cache.add_deployment_to_cooldown("dep", Exception("first"), 429, 0.2)
    cache.add_deployment_to_cooldown("dep", Exception("second"), 429, 60.0)

    time.sleep(0.4)

    assert [
        (model_id, value["exception_received"]) for model_id, value in cache.get_active_cooldowns(["dep"], None)
    ] == [("dep", "second")]
