import asyncio
import json
import random
import sys
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from typing import Final
from unittest.mock import MagicMock, patch

import httpx
import pytest
from pydantic import BaseModel
import respx
from fastapi.testclient import TestClient

from unittest.mock import AsyncMock

from litellm.caching import caching_handler
from litellm.caching import in_memory_cache as in_memory_cache_module
from litellm.caching.caching import Cache
from litellm.types.caching import LiteLLMCacheType
from litellm.caching.base_cache import BaseCache
from litellm.caching.in_memory_cache import DEFAULT_MAX_SIZE_IN_MEMORY, InMemoryCache


class _SlowInt(int):
    def __add__(self, value: int) -> "_SlowInt":
        time.sleep(0.05)
        return _SlowInt(int(self) + value)


def test_increment_cache_is_atomic_under_thread_concurrency():
    cache = InMemoryCache()
    seed = 1000
    cache.set_cache("counter", _SlowInt(seed))
    thread_count = 8
    barrier = threading.Barrier(thread_count)

    def increment(_: int) -> float:
        barrier.wait()
        return cache.increment_cache("counter", 1)

    with ThreadPoolExecutor(max_workers=thread_count) as executor:
        tuple(executor.map(increment, range(thread_count)))

    assert cache.get_cache("counter") == seed + thread_count


async def test_async_increment_delegates_to_locked_sync_path():
    cache = InMemoryCache()
    assert await cache.async_increment("counter", 2) == 2
    assert await cache.async_increment("counter", 3) == 5
    assert cache.get_cache("counter") == 5


class _AnotherReaderExpiresTheEntryFirstCache(InMemoryCache):
    other_reader_started = False
    other_reader_result: object = "not run"

    def evict_element_if_expired(self, key: str) -> bool:
        if not self.other_reader_started:
            self.other_reader_started = True
            self.other_reader_result = self.get_cache(key)
        return super().evict_element_if_expired(key)


def test_get_cache_reads_an_entry_another_reader_just_expired_as_a_miss() -> None:
    cache: Final = _AnotherReaderExpiresTheEntryFirstCache()
    cache.set_cache("tokenizer_failure", "HF unavailable", ttl=-1)

    assert cache.get_cache("tokenizer_failure") is None
    assert cache.other_reader_result is None


class _ClockThatLetsAnotherReaderRunFirst:
    cache: InMemoryCache | None = None
    other_reader_result: object = "not run"

    def __call__(self) -> float:
        cache: Final = self.cache
        if cache is not None:
            self.cache = None
            self.other_reader_result = cache.get_cache("tokenizer_failure")
        return 100.0


def test_get_cache_reads_an_entry_another_reader_expires_during_the_expiry_check_as_a_miss() -> None:
    clock: Final = _ClockThatLetsAnotherReaderRunFirst()
    cache: Final = InMemoryCache(clock=clock)
    cache.set_cache("tokenizer_failure", "HF unavailable", ttl=-1)
    clock.cache = cache

    assert cache.get_cache("tokenizer_failure") is None
    assert clock.other_reader_result is None


def test_in_memory_openai_obj_cache():
    from openai import OpenAI

    openai_obj = OpenAI(api_key="my-fake-key")

    in_memory_cache = InMemoryCache()

    in_memory_cache.set_cache(key="my-fake-key", value=openai_obj)

    cached_obj = in_memory_cache.get_cache(key="my-fake-key")

    assert cached_obj is not None

    assert cached_obj == openai_obj


def test_in_memory_cache_max_size_per_item():
    """
    Test that the cache will not store items larger than the max size per item
    """
    in_memory_cache = InMemoryCache(max_size_per_item=100)

    result = in_memory_cache.check_value_size("a" * 100000000)

    assert result is False


def _response_cache(monkeypatch: pytest.MonkeyPatch, max_size_per_item: int) -> BaseCache:
    monkeypatch.setattr(in_memory_cache_module, "MAX_SIZE_PER_ITEM_IN_MEMORY_CACHE_IN_KB", max_size_per_item)
    return Cache(type=LiteLLMCacheType.LOCAL).cache


@pytest.mark.parametrize(
    "wrap",
    [
        lambda payload: {"timestamp": 0.0, "response": payload},
        lambda payload: [payload],
        lambda payload: {("key", "key-hash"): (payload,)},
        lambda payload: {payload},
        lambda payload: {"response": _Reply(content=payload)},
        lambda payload: payload,
        lambda payload: {"response": _Opaque(payload)},
    ],
    ids=["dict", "list", "non_json_keys", "set", "nested_model", "string", "plain_object"],
)
def test_response_cache_max_size_per_item_counts_what_a_value_holds(
    monkeypatch: pytest.MonkeyPatch, wrap: Callable[[str], object]
) -> None:
    response_cache: Final = _response_cache(monkeypatch, max_size_per_item=8)
    within_limit: Final = wrap("\u754c" * 2000)

    response_cache.set_cache(key="oversized", value=wrap("\u754c" * 5000))
    response_cache.set_cache(key="within_limit", value=within_limit)

    assert response_cache.get_cache(key="oversized") is None
    assert response_cache.get_cache(key="within_limit") == within_limit


def test_response_cache_oversized_write_does_not_evict_existing_entries(monkeypatch: pytest.MonkeyPatch) -> None:
    response_cache: Final = _response_cache(monkeypatch, max_size_per_item=1)
    kept_keys: Final = [f"kept-{index}" for index in range(DEFAULT_MAX_SIZE_IN_MEMORY)]
    for key in kept_keys:
        response_cache.set_cache(key=key, value={"response": "ok"})

    response_cache.set_cache(key="oversized", value={"response": "a" * 5000})

    assert all(response_cache.get_cache(key=key) == {"response": "ok"} for key in kept_keys)
    assert response_cache.get_cache(key="oversized") is None


def test_response_cache_oversized_overwrite_drops_the_earlier_reply(monkeypatch: pytest.MonkeyPatch) -> None:
    response_cache: Final = _response_cache(monkeypatch, max_size_per_item=1)
    response_cache.set_cache(key="reply", value={"response": "ok"})

    response_cache.set_cache(key="reply", value={"response": "a" * 5000})

    assert response_cache.get_cache(key="reply") is None


def test_response_cache_counts_every_model_in_a_list(monkeypatch: pytest.MonkeyPatch) -> None:
    response_cache: Final = _response_cache(monkeypatch, max_size_per_item=8)

    response_cache.set_cache(key="replies", value=[_Reply(content="a" * 500) for _ in range(100)])

    assert response_cache.get_cache(key="replies") is None


def test_response_cache_measures_a_deeply_nested_reply(monkeypatch: pytest.MonkeyPatch) -> None:
    response_cache: Final = _response_cache(monkeypatch, max_size_per_item=1024)
    reply: Final[dict[str, object]] = {"content": "ok"}
    innermost = reply  # rebind-ok: advances through the nested reply while building the test input
    for _ in range(5000):
        nested: dict[str, object] = {"content": "ok"}
        innermost["next"] = nested
        innermost = nested  # rebind-ok: advances through the nested reply while building the test input

    response_cache.set_cache(key="reply", value=reply)

    assert response_cache.get_cache(key="reply") is reply


def test_response_cache_measures_a_value_shared_many_times_once(monkeypatch: pytest.MonkeyPatch) -> None:
    response_cache: Final = _response_cache(monkeypatch, max_size_per_item=1)
    shared: Final = {"content": "a" * 100}
    reply: Final = {"choices": [shared] * 1000}

    response_cache.set_cache(key="reply", value=reply)

    assert response_cache.get_cache(key="reply") == reply


def test_response_cache_keeps_a_large_response_under_a_raised_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    response_cache: Final = _response_cache(monkeypatch, max_size_per_item=4096)
    large: Final = {"timestamp": 0.0, "response": "a" * 1024 * 2048}

    response_cache.set_cache(key="large", value=large)

    assert response_cache.get_cache(key="large") == large


def test_redis_response_cache_in_memory_tier_does_not_keep_an_oversized_response() -> None:
    in_memory_tier: Final = caching_handler.in_memory_cache_obj
    oversized_kb: Final = in_memory_tier.max_size_per_item + 100

    in_memory_tier.set_cache(key="oversized-response", value={"timestamp": 0.0, "response": "a" * 1024 * oversized_kb})

    assert in_memory_tier.get_cache(key="oversized-response") is None


def test_response_cache_counts_a_quote_heavy_reply_at_its_real_size(monkeypatch: pytest.MonkeyPatch) -> None:
    response_cache: Final = _response_cache(monkeypatch, max_size_per_item=8)
    reply: Final = {"timestamp": 0.0, "response": json.dumps({"content": '"' * 3500})}

    response_cache.set_cache(key="reply", value=reply)

    assert response_cache.get_cache(key="reply") == reply


def test_in_memory_cache_outside_the_response_cache_keeps_the_old_value_on_a_rejected_overwrite() -> None:
    in_memory_cache: Final = InMemoryCache(max_size_per_item=1)
    in_memory_cache.set_cache(key="key", value="old")

    in_memory_cache.set_cache(key="key", value="a" * 1024 * 1100)

    assert in_memory_cache.get_cache(key="key") == "old"


class _Opaque:
    def __init__(self, payload: str) -> None:
        self.payload: Final = payload

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _Opaque) and other.payload == self.payload

    def __hash__(self) -> int:
        return hash(self.payload)


class _Reply(BaseModel, frozen=True):
    content: str


def test_in_memory_cache_still_holds_a_large_container_outside_the_response_cache() -> None:
    in_memory_cache: Final = InMemoryCache(max_size_per_item=1)
    team: Final = {"members": ["a" * 5000]}

    in_memory_cache.set_cache(key="team", value=team)

    assert in_memory_cache.get_cache(key="team") == team


def test_in_memory_cache_ttl():
    """
    Check that
    - if ttl is not set, it will be set to default ttl
    - if object expires, the ttl is also removed
    """
    in_memory_cache = InMemoryCache()

    in_memory_cache.set_cache(key="my-fake-key", value="my-fake-value", ttl=10)
    initial_ttl_time = in_memory_cache.ttl_dict["my-fake-key"]
    assert initial_ttl_time is not None

    in_memory_cache.set_cache(key="my-fake-key", value="my-fake-value-2", ttl=10)
    new_ttl_time = in_memory_cache.ttl_dict["my-fake-key"]
    assert new_ttl_time == initial_ttl_time  # ttl should not be updated

    ## On object expiration, the ttl should be removed
    in_memory_cache.set_cache(key="new-fake-key", value="new-fake-value", ttl=1)
    new_ttl_time = in_memory_cache.ttl_dict["new-fake-key"]
    assert new_ttl_time is not None
    time.sleep(1)
    cached_obj = in_memory_cache.get_cache(key="new-fake-key")
    new_ttl_time = in_memory_cache.ttl_dict.get("new-fake-key")
    assert new_ttl_time is None


def test_in_memory_cache_ttl_allow_override():
    """
    Check that
    - if ttl is not set, it will be set to default ttl
    - if object expires, the ttl is also removed
    """
    in_memory_cache = InMemoryCache()
    ## On object expiration, but no get_cache, the override should be allowed
    in_memory_cache.set_cache(key="new-fake-key", value="new-fake-value", ttl=1)
    initial_ttl_time = in_memory_cache.ttl_dict["new-fake-key"]
    assert initial_ttl_time is not None
    time.sleep(1)

    in_memory_cache.set_cache(key="new-fake-key", value="new-fake-value-2", ttl=1)
    new_ttl_time = in_memory_cache.ttl_dict["new-fake-key"]
    assert new_ttl_time is not None
    assert new_ttl_time != initial_ttl_time


def test_in_memory_cache_max_size_with_ttl():
    """
    Test that max_size_in_memory is respected even when all items have long TTLs.
    This tests the fix for the unbounded growth issue.
    """
    in_memory_cache = InMemoryCache(max_size_in_memory=3)
    long_ttl = 86400  # 1 day

    # Fill the cache to max capacity
    for i in range(3):
        in_memory_cache.set_cache(key=f"key_{i}", value=f"value_{i}", ttl=long_ttl)
        time.sleep(0.01)  # Small delay to ensure different timestamps

    assert len(in_memory_cache.cache_dict) == 3
    assert len(in_memory_cache.ttl_dict) == 3

    # Add another item - should evict the earliest item
    in_memory_cache.set_cache(key="key_3", value="value_3", ttl=long_ttl)

    # Cache should still be at max size, not larger
    assert len(in_memory_cache.cache_dict) == 3
    assert len(in_memory_cache.ttl_dict) == 3

    # key_0 should have been evicted (it was added first)
    assert "key_0" not in in_memory_cache.cache_dict
    assert "key_0" not in in_memory_cache.ttl_dict

    # Other keys should still be present
    assert "key_1" in in_memory_cache.cache_dict
    assert "key_2" in in_memory_cache.cache_dict
    assert "key_3" in in_memory_cache.cache_dict


def test_in_memory_cache_expired_items_evicted_first():
    """
    Test that expired items are evicted before non-expired items when cache is full.
    """
    in_memory_cache = InMemoryCache(max_size_in_memory=3)

    # Add items with short TTL that will expire
    in_memory_cache.set_cache(key="expired_1", value="value_1", ttl=1)
    in_memory_cache.set_cache(key="expired_2", value="value_2", ttl=1)

    # Add item with long TTL
    in_memory_cache.set_cache(key="long_lived", value="value_long", ttl=86400)

    assert len(in_memory_cache.cache_dict) == 3

    # Wait for short TTL items to expire
    time.sleep(2)

    # Add new item - should evict expired items first, not the long-lived one
    in_memory_cache.set_cache(key="new_item", value="new_value", ttl=86400)

    # Long-lived item should still be present
    assert "long_lived" in in_memory_cache.cache_dict
    assert "new_item" in in_memory_cache.cache_dict

    # Expired items should be gone
    assert "expired_1" not in in_memory_cache.cache_dict
    assert "expired_2" not in in_memory_cache.cache_dict
    assert "expired_1" not in in_memory_cache.ttl_dict
    assert "expired_2" not in in_memory_cache.ttl_dict


def test_in_memory_cache_eviction_order():
    """
    Test that when non-expired items need to be evicted, those with earliest expiration times are evicted first.
    """
    in_memory_cache = InMemoryCache(max_size_in_memory=2)

    # Add items with different TTLs
    now = time.time()
    in_memory_cache.set_cache(key="early_expire", value="value_1", ttl=100)  # expires in 100 seconds
    time.sleep(0.01)
    in_memory_cache.set_cache(key="late_expire", value="value_2", ttl=200)  # expires in 200 seconds

    # Verify TTL order
    early_ttl = in_memory_cache.ttl_dict["early_expire"]
    late_ttl = in_memory_cache.ttl_dict["late_expire"]
    assert early_ttl < late_ttl, "early_expire should have earlier expiration time"

    assert len(in_memory_cache.cache_dict) == 2

    # Add third item - should evict the one with earliest expiration time
    in_memory_cache.set_cache(key="new_item", value="value_3", ttl=300)

    assert len(in_memory_cache.cache_dict) == 2

    # Item with earliest expiration should be evicted
    assert "early_expire" not in in_memory_cache.cache_dict
    assert "early_expire" not in in_memory_cache.ttl_dict

    # Items with later expiration should remain
    assert "late_expire" in in_memory_cache.cache_dict
    assert "new_item" in in_memory_cache.cache_dict


def test_in_memory_cache_heap_size_staus_bounded():
    """
    Test that the expiration_heap does not grow unbounded when the same key is updated repeaatedly.
    """
    in_memory_cache = InMemoryCache(max_size_in_memory=10)

    for i in range(1_000):
        in_memory_cache.set_cache(key="hot_key", value=f"value_{i}", ttl=60)

    # Expiration heap should only have 1 entry
    assert len(in_memory_cache.expiration_heap) == 1


def test_in_memory_cache_heap_stays_bounded_when_a_live_key_is_rewritten_with_a_new_ttl() -> None:
    in_memory_cache = InMemoryCache(max_size_in_memory=10)
    in_memory_cache.set_cache(key="expires_first", value="pin", ttl=300)

    for i in range(1_000):
        in_memory_cache.delete_cache("hot_key")
        in_memory_cache.set_cache(key="hot_key", value=f"value_{i}", ttl=3600)

    assert in_memory_cache.get_cache("hot_key") == "value_999"
    assert len(in_memory_cache.expiration_heap) <= 2 * in_memory_cache.max_size_in_memory + 1


@pytest.fixture
def fine_grained_thread_switching() -> Iterator[None]:
    previous_interval: Final = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    yield
    sys.setswitchinterval(previous_interval)


def _keys_until(deadline: float, rng: random.Random) -> Iterator[str]:
    while time.monotonic() < deadline:
        yield f"hot_{rng.randrange(5)}" if rng.random() < 0.7 else f"cold_{rng.randrange(40)}"


def _rewrite_keys_until(cache: InMemoryCache, deadline: float, seed: int) -> None:
    rng: Final = random.Random(seed)
    for key in _keys_until(deadline, rng):
        cache.delete_cache(key)
        cache.set_cache(key, "pin", ttl=rng.choice((300, 3600)))


@pytest.mark.usefixtures("fine_grained_thread_switching")
def test_in_memory_cache_survives_threads_rewriting_keys_in_a_full_cache() -> None:
    cache: Final = InMemoryCache(max_size_in_memory=5)
    deadline: Final = time.monotonic() + 0.5
    thread_count: Final = 8

    with ThreadPoolExecutor(max_workers=thread_count) as executor:
        futures: Final = tuple(
            executor.submit(_rewrite_keys_until, cache, deadline, seed) for seed in range(thread_count)
        )

    assert [future.exception() for future in futures] == [None] * thread_count
    keys: Final = (*(f"hot_{i}" for i in range(5)), *(f"cold_{i}" for i in range(40)))
    assert sum(cache.get_cache(key) is not None for key in keys) <= cache.max_size_in_memory


def test_in_memory_cache_stays_bounded_when_entries_have_no_usable_expiry() -> None:
    cache: Final = InMemoryCache(max_size_in_memory=10)
    for i in range(30):
        cache.set_cache(key=f"nan_{i}", value="response", ttl="NaN")
    cache.set_cache(key="fresh", value="response", ttl=60)

    keys: Final = (*(f"nan_{i}" for i in range(30)), "fresh")
    retained: Final = tuple(key for key in keys if cache.get_cache(key) is not None)
    assert len(retained) <= cache.max_size_in_memory
    assert cache.get_cache("fresh") == "response"


def test_in_memory_cache_prunes_expired_heap_entries_below_capacity():
    """
    Re-inserting expired keys below capacity should not grow expiration_heap
    without bound.
    """
    in_memory_cache = InMemoryCache(max_size_in_memory=200, default_ttl=1)

    for cycle in range(3):
        for i in range(5):
            in_memory_cache.set_cache(key=f"key_{i}", value=f"value_{cycle}_{i}", ttl=1)
        time.sleep(1.1)

    for i in range(5):
        in_memory_cache.set_cache(key=f"key_{i}", value=f"value_final_{i}", ttl=1)

    assert len(in_memory_cache.cache_dict) == 5
    assert len(in_memory_cache.ttl_dict) == 5
    assert len(in_memory_cache.expiration_heap) == 5


def test_in_memory_cache_injected_clock_controls_expiry_and_eviction() -> None:
    class Clock:
        now = 0.0

        def __call__(self) -> float:
            return self.now

    clock = Clock()
    cache = InMemoryCache(max_size_in_memory=2, default_ttl=60, clock=clock)
    cache.set_cache("first", "original", ttl=10)
    clock.now = 9.0
    cache.set_cache("second", "survivor")
    assert cache.get_cache("first") == "original"
    clock.now = 10.001
    assert cache.get_cache("first") is None
    cache.set_cache("third", "replacement")
    assert cache.get_cache("second") == "survivor"
    clock.now = 69.001
    cache.set_cache("fourth", "new")
    assert cache.get_cache("second") is None
    assert cache.get_cache("third") == "replacement"
    assert cache.get_cache("fourth") == "new"


@pytest.mark.asyncio
async def test_async_increment_pipeline_keeps_each_key_for_its_own_ttl() -> None:
    now: Final = {"t": 1_000.0}
    cache: Final = InMemoryCache(default_ttl=600, clock=lambda: now["t"])

    await cache.async_increment_pipeline(
        increment_list=[
            {"key": "minute", "increment_value": 1, "ttl": 60},
            {"key": "day", "increment_value": 1, "ttl": 86400},
        ]
    )
    now["t"] += 601

    assert cache.get_cache("minute") is None
    assert cache.get_cache("day") == 1


@pytest.mark.parametrize(("ttl", "error"), [("abc", ValueError), ([1], TypeError)])
@pytest.mark.parametrize("replace_live_entry", [False, True])
def test_set_cache_with_unusable_ttl_still_raises_after_storing_the_value(
    ttl: object, error: type[Exception], replace_live_entry: bool
) -> None:
    now: Final = {"t": 1_000.0}
    cache: Final = InMemoryCache(clock=lambda: now["t"])
    if replace_live_entry:
        cache.set_cache("entry", "first", ttl=60)

    with pytest.raises(error):
        cache.set_cache("entry", "second", ttl=ttl, replace_ttl=replace_live_entry)

    now["t"] += 59
    assert cache.get_cache("entry") == "second"
    now["t"] += 2
    assert cache.get_cache("entry") == (None if replace_live_entry else "second")


@pytest.mark.parametrize("ttls", [(1e30,), (100, 200)])
def test_repeated_ttl_replacement_behind_an_earlier_entry_keeps_heap_bounded(ttls: tuple[float, ...]) -> None:
    cache: Final = InMemoryCache(max_size_in_memory=10, clock=lambda: 1_000_000.0)
    cache.set_cache("expires_first", "pin", ttl=5)

    for i in range(1_000):
        cache.set_cache("hot_key", f"value_{i}", ttl=ttls[i % len(ttls)], replace_ttl=True)

    assert cache.get_cache("expires_first") == "pin"
    assert cache.get_cache("hot_key") == "value_999"
    assert len(cache.expiration_heap) <= 2 * cache.max_size_in_memory + 1


@pytest.mark.asyncio
@pytest.mark.parametrize("write", ["increment_cache", "async_increment", "async_set_cache_sadd", "set_cache"])
async def test_counter_writes_keep_the_live_window_expiry(write: str) -> None:
    now: Final = {"t": 1_000.0}
    cache: Final = InMemoryCache(clock=lambda: now["t"])

    async def write_once() -> None:
        if write == "increment_cache":
            cache.increment_cache("window", 1, ttl=60)
        elif write == "async_increment":
            await cache.async_increment("window", 1, ttl=60)
        elif write == "async_set_cache_sadd":
            await cache.async_set_cache_sadd("window", [now["t"]], ttl=60)
        else:
            cache.set_cache("window", now["t"], ttl=60)

    await write_once()
    now["t"] += 30
    await write_once()
    now["t"] += 29
    assert cache.get_cache("window") is not None
    now["t"] += 2
    assert cache.get_cache("window") is None


@pytest.mark.asyncio
async def test_async_get_ttl_reports_seconds_left_until_the_key_expires() -> None:
    now: Final = {"t": 1_797_000_000.0}
    cache: Final = InMemoryCache(clock=lambda: now["t"])
    cache.set_cache("window", 1, ttl=60)
    cache.set_cache("gone", 1, ttl=10)

    now["t"] += 15

    assert await cache.async_get_ttl("window") == 45
    assert await cache.async_get_ttl("gone") is None
    assert await cache.async_get_ttl("never_set") is None


@pytest.mark.parametrize("ttl", [60, "NaN"])
def test_rewriting_a_key_in_a_full_cache_keeps_the_other_entries(ttl: float | str) -> None:
    cache: Final = InMemoryCache(max_size_in_memory=2, clock=lambda: 1_000.0)
    cache.set_cache("rewritten", 1, ttl=ttl)
    cache.set_cache("bystander", "kept", ttl=ttl)

    cache.set_cache("rewritten", 99, ttl=ttl)
    assert cache.increment_cache("rewritten", 1, ttl=ttl) == 100

    assert cache.get_cache("bystander") == "kept"

    cache.set_cache("new", "added", ttl=600)
    assert len(cache.cache_dict) == 2
    assert cache.get_cache("new") == "added"


@pytest.mark.parametrize(
    ("rewritten_key", "expected_keys"),
    [("expires_first", {"expires_first", "expires_last"}), ("expires_last", {"expires_second", "expires_last"})],
)
def test_rewriting_a_key_after_the_cache_was_shrunk_stays_within_the_new_size(
    rewritten_key: str, expected_keys: set[str]
) -> None:
    cache: Final = InMemoryCache(max_size_in_memory=3, clock=lambda: 1_000.0)
    cache.set_cache("expires_first", "a", ttl=10)
    cache.set_cache("expires_second", "b", ttl=20)
    cache.set_cache("expires_last", "c", ttl=30)
    cache.max_size_in_memory = 2

    cache.set_cache(rewritten_key, "rewritten", ttl=60)

    assert set(cache.cache_dict) == expected_keys
    assert cache.get_cache(rewritten_key) == "rewritten"


@pytest.mark.asyncio
async def test_async_set_cache_pipeline_replaces_live_expiry_with_default_ttl_when_ttl_is_omitted() -> None:
    now: Final = {"t": 1_000.0}
    cache: Final = InMemoryCache(default_ttl=60, clock=lambda: now["t"])
    cache.set_cache("entry", "initial", ttl=10)

    now["t"] += 5
    await cache.async_set_cache_pipeline([("entry", "refreshed")], replace_ttl=True)

    now["t"] += 10
    assert cache.get_cache("entry") == "refreshed"
    now["t"] += 51
    assert cache.get_cache("entry") is None


@pytest.mark.asyncio
@pytest.mark.parametrize("ttl", [None, 60])
async def test_async_set_cache_pipeline_preserves_newer_response_when_requested(ttl: int | None) -> None:
    now: Final = {"t": 1_000.0}
    cache: Final = InMemoryCache(default_ttl=60, clock=lambda: now["t"])
    cache.set_cache("entry", {"timestamp": 200.0, "body": "newer"}, ttl=60)

    await cache.async_set_cache_pipeline(
        [("entry", {"timestamp": 100.0, "body": "older"})],
        ttl=ttl,
        preserve_newer_response=True,
    )

    assert cache.get_cache("entry") == {"timestamp": 200.0, "body": "newer"}
