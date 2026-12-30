import asyncio
from collections.abc import AsyncIterator, Iterator
from pathlib import Path
from typing import Final
from uuid import uuid4

import pytest
import pytest_asyncio

from litellm.caching.redis_cache import RedisCache
from litellm.constants import KUBERNETES_POD_ATTEMPT_TTL_SECONDS, KUBERNETES_POD_SESSION_TTL_SECONDS
from litellm.redis.stores.router_pod_sessions import PodReservation, PodReservationFailure, RouterPodSessionStore
from tests.integration._support.redis_process import OwnedRedis, owned_redis

_PODS: Final = ("a", "b")


@pytest.fixture(scope="module")
def pod_redis(tmp_path_factory: pytest.TempPathFactory) -> Iterator[OwnedRedis]:
    directory: Final[Path] = tmp_path_factory.mktemp("router-pod-sessions-redis")
    with owned_redis(directory) as server:
        yield server


@pytest_asyncio.fixture(loop_scope="function")
async def caches(pod_redis: OwnedRedis) -> AsyncIterator[tuple[RedisCache, RedisCache]]:
    namespace: Final = uuid4().hex
    first: Final = RedisCache(host=pod_redis.host, port=pod_redis.port, namespace=namespace)
    second: Final = RedisCache(host=pod_redis.host, port=pod_redis.port, namespace=namespace)
    try:
        yield first, second
    finally:
        await first.disconnect()
        await second.disconnect()


def _reserved(result: PodReservation | PodReservationFailure) -> PodReservation:
    assert isinstance(result, PodReservation), result
    return result


@pytest.mark.asyncio
async def test_redis_pin_is_shared_its_ttl_slides_and_it_follows_the_retry(
    caches: tuple[RedisCache, RedisCache],
) -> None:
    first_cache, second_cache = caches
    first: Final = RouterPodSessionStore()
    second: Final = RouterPodSessionStore()
    original: Final = _reserved(first.reserve("pool", "session", _PODS, 0, "first", first_cache))
    (pin,) = first_cache.redis_client.keys(f"{first_cache.namespace}:router_pod:*:pin:*")
    assert first_cache.redis_client.expire(pin, KUBERNETES_POD_SESSION_TTL_SECONDS // 2)

    retry: Final = _reserved(await second.async_reserve("pool", "session", _PODS, 1, "retry", second_cache))
    followup: Final = _reserved(await first.async_reserve("pool", "session", _PODS, 0, "next", first_cache))
    second_retry: Final = _reserved(await second.async_reserve("pool", "session", _PODS, 1, "again", second_cache))

    assert (original.ip, retry.ip, followup.ip, second_retry.ip) == ("a", "b", "b", "a")
    assert (
        KUBERNETES_POD_SESSION_TTL_SECONDS // 2
        < first_cache.redis_client.ttl(pin)
        <= (KUBERNETES_POD_SESSION_TTL_SECONDS)
    )


@pytest.mark.asyncio
async def test_redis_overlapping_calls_that_failed_on_the_pinned_pod_all_retry_on_the_pod_the_first_retry_moved_to(
    caches: tuple[RedisCache, RedisCache],
) -> None:
    first_cache, second_cache = caches
    workers: Final = ((RouterPodSessionStore(), first_cache), (RouterPodSessionStore(), second_cache))
    first_attempts: Final = tuple(
        [
            _reserved(await store.async_reserve("pool", "session", _PODS, 0, f"first-{call}", cache)).ip
            for call, (store, cache) in enumerate((*workers, workers[0]))
        ]
    )
    retries: Final = tuple(
        [
            _reserved(await store.async_reserve("pool", "session", _PODS, 1, f"retry-{call}", cache, failed_ip="a")).ip
            for call, (store, cache) in enumerate((*workers, workers[0]))
        ]
    )
    second_retry: Final = _reserved(
        workers[1][0].reserve("pool", "session", _PODS, 2, "again", second_cache, failed_ip="b")
    )

    assert (first_attempts, retries, second_retry.ip) == (("a", "a", "a"), ("b", "b", "b"), "a")


@pytest.mark.asyncio
async def test_redis_retry_after_the_pinned_pod_left_the_candidates_lands_on_the_new_pin(
    caches: tuple[RedisCache, RedisCache],
) -> None:
    first_cache, second_cache = caches
    first: Final = RouterPodSessionStore()
    second: Final = RouterPodSessionStore()
    _ = _reserved(first.reserve("pool", "session", ("a", "b", "c"), 0, "first", first_cache))

    retry: Final = _reserved(await second.async_reserve("pool", "session", ("b", "c"), 1, "retry", second_cache))
    followup: Final = _reserved(await first.async_reserve("pool", "session", ("b", "c"), 0, "next", first_cache))

    assert followup.ip == retry.ip


@pytest.mark.asyncio
async def test_redis_retry_whose_pinned_pod_cooled_tries_the_untried_pod_even_when_it_is_the_busiest(
    caches: tuple[RedisCache, RedisCache],
) -> None:
    first_cache, second_cache = caches
    store: Final = RouterPodSessionStore()
    ranked: Final = ("a", "b", "c")
    for busy in range(3):
        assert _reserved(store.reserve("pool", f"busy-{busy}", ("c",), 0, f"busy-{busy}", first_cache)).ip == "c"
    cooled_before_each_attempt: Final = (frozenset[str](), frozenset[str](), frozenset({"b"}))

    tried: Final = [
        _reserved(
            await store.async_reserve(
                "pool",
                "session",
                ranked,
                retry,
                f"retry-{retry}",
                (first_cache, second_cache)[retry % 2],
                cooled,
            )
        ).ip
        for retry, cooled in enumerate(cooled_before_each_attempt)
    ]

    assert tried == ["a", "b", "c"]


@pytest.mark.asyncio
@pytest.mark.parametrize("pinned", ["a", "b", "c"])
@pytest.mark.parametrize(
    "cools", ["first", "second"], ids=["first failure cools its pod", "second failure cools its pod"]
)
async def test_redis_pinned_sessions_retries_try_all_three_pods_wherever_the_pin_sits(
    caches: tuple[RedisCache, RedisCache], pinned: str, cools: str
) -> None:
    first_cache, second_cache = caches
    store: Final = RouterPodSessionStore()
    ranked: Final = ("a", "b", "c")
    for busy, pod in enumerate(pod for pod in ranked if pod != pinned):
        assert _reserved(store.reserve("pool", f"busy-{busy}", (pod,), 0, f"busy-{busy}", first_cache)).ip == pod
    assert _reserved(store.reserve("pool", "session", ranked, 0, "earlier request", first_cache)).ip == pinned

    first: Final = _reserved(await store.async_reserve("pool", "session", ranked, 0, "attempt", second_cache)).ip
    cooled_after_first: Final = frozenset({first}) if cools == "first" else frozenset[str]()
    second: Final = _reserved(
        await store.async_reserve("pool", "session", ranked, 1, "retry-1", first_cache, cooled_after_first)
    ).ip
    cooled_after_second: Final = cooled_after_first if cools == "first" else frozenset({second})
    third: Final = _reserved(
        await store.async_reserve("pool", "session", ranked, 2, "retry-2", second_cache, cooled_after_second)
    ).ip

    assert (first, sorted((first, second, third))) == (pinned, ["a", "b", "c"])


@pytest.mark.asyncio
async def test_redis_concurrent_new_sessions_avoid_the_pod_reserved_by_the_other_worker(
    caches: tuple[RedisCache, RedisCache],
) -> None:
    first_cache, second_cache = caches
    first: Final = RouterPodSessionStore()
    second: Final = RouterPodSessionStore()

    placed: Final = await asyncio.gather(
        first.async_reserve("pool", "one", _PODS, 0, "first", first_cache),
        second.async_reserve("pool", "two", _PODS, 0, "second", second_cache),
    )

    assert tuple(sorted(_reserved(result).ip for result in placed)) == _PODS


@pytest.mark.asyncio
async def test_redis_ignores_an_expired_attempt_on_a_pod_that_stays_active(
    caches: tuple[RedisCache, RedisCache],
) -> None:
    first_cache, second_cache = caches
    first: Final = RouterPodSessionStore()
    second: Final = RouterPodSessionStore()
    crashed: Final = _reserved(first.reserve("pool", None, ("a",), 0, "crashed", first_cache))
    _ = _reserved(first.reserve("pool", None, ("a",), 0, "active-a", first_cache))
    _ = _reserved(first.reserve("pool", None, ("b",), 0, "active-b", first_cache))
    key: Final = first_cache.check_and_fix_namespace(crashed.key)
    assert 0 < first_cache.redis_client.ttl(key) <= KUBERNETES_POD_ATTEMPT_TTL_SECONDS
    _ = first_cache.redis_client.zadd(key, {crashed.attempt: 0}, xx=True)

    selected: Final = _reserved(await second.async_reserve("pool", "new", _PODS, 0, "new", second_cache))

    assert selected.ip == "a"
    assert first_cache.redis_client.zscore(key, crashed.attempt) is None


@pytest.mark.asyncio
async def test_redis_release_frees_only_the_released_attempt_for_other_workers(
    caches: tuple[RedisCache, RedisCache],
) -> None:
    first_cache, second_cache = caches
    first: Final = RouterPodSessionStore()
    second: Final = RouterPodSessionStore()
    held: Final = _reserved(await first.async_reserve("pool", None, ("a",), 0, "held", first_cache))
    released: Final = _reserved(await first.async_reserve("pool", None, ("a",), 0, "released", first_cache))
    _ = _reserved(second.reserve("pool", None, ("b",), 0, "active-b", second_cache))

    await first.async_release(released)
    await first.async_release(released)
    selected: Final = _reserved(second.reserve("pool", "new", _PODS, 0, "new", second_cache))

    assert selected.ip == "a"
    key: Final = first_cache.check_and_fix_namespace(held.key)
    assert first_cache.redis_client.zscore(key, held.attempt) is not None
    assert first_cache.redis_client.zscore(key, released.attempt) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("record", ("pin", "leases"))
async def test_redis_reservation_recovers_from_a_wrong_type_record(
    caches: tuple[RedisCache, RedisCache], record: str
) -> None:
    first_cache, second_cache = caches
    store: Final = RouterPodSessionStore()
    original: Final = _reserved(store.reserve("pool", "session", _PODS, 0, "original", first_cache))
    (pin,) = first_cache.redis_client.keys(f"{first_cache.namespace}:router_pod:*:pin:*")
    leases: Final = first_cache.check_and_fix_namespace(original.key)
    if record == "pin":
        _ = _reserved(store.reserve("pool", None, ("a",), 0, "other", first_cache))
        _ = first_cache.redis_client.delete(pin)
        _ = first_cache.redis_client.lpush(pin, "stale")
    else:
        _ = await first_cache.async_set_cache(original.key, {"response": "stale"})
        _ = _reserved(store.reserve("pool", None, ("b",), 0, "other", first_cache))

    recovered: Final = _reserved(await store.async_reserve("pool", "session", _PODS, 0, "recovered", second_cache))

    assert recovered.ip == ("b" if record == "pin" else "a")
    assert first_cache.redis_client.get(pin) == second_cache.check_and_fix_namespace(recovered.key).encode()
    assert first_cache.redis_client.type(leases) == b"zset"
    assert first_cache.redis_client.zscore(second_cache.check_and_fix_namespace(recovered.key), "recovered") is not None


@pytest.mark.asyncio
async def test_redis_release_discards_a_wrong_type_lease_record(caches: tuple[RedisCache, RedisCache]) -> None:
    first_cache, second_cache = caches
    store: Final = RouterPodSessionStore()
    held: Final = _reserved(store.reserve("pool", None, _PODS, 0, "held", first_cache))
    _ = await second_cache.async_set_cache(held.key, {"response": "stale"})

    await store.async_release(held)

    assert first_cache.redis_client.exists(first_cache.check_and_fix_namespace(held.key)) == 0
