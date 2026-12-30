"""Tests for returning cache entry age on cache hits (SDK _hidden_params['cache_age'] and Proxy x-litellm-cache-age)."""

from __future__ import annotations

import asyncio
import json
from typing import Any, Final

import pytest

import litellm
from litellm.caching.caching import Cache, LiteLLMCacheType, cached_entry_timestamp
from litellm.caching.caching_handler import _PENDING_CACHE_WRITES, in_memory_cache_obj
from litellm.caching.dual_cache import DualCache
from litellm.caching.in_memory_cache import InMemoryCache
from litellm.caching.redis_cache import RedisCache
from litellm.constants import LITELLM_UI_ALLOW_HEADERS
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing
from litellm.types.caching import EMBEDDING_CACHE_FORMAT_VERSION
from litellm.types.utils import CachingDetails


class _ControlledClock:
    def __init__(self, start: float = 1_700_000_000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


@pytest.fixture
def controlled_clock(monkeypatch: pytest.MonkeyPatch) -> _ControlledClock:
    clock: Final = _ControlledClock()
    monkeypatch.setattr("litellm.caching.caching.time.time", clock)
    monkeypatch.setattr("litellm.caching.caching_handler.time.time", clock)
    monkeypatch.setattr("litellm.caching.base_cache.time.time", clock)
    return clock


@pytest.fixture
def isolated_local_cache(monkeypatch: pytest.MonkeyPatch) -> Cache:
    cache: Final = Cache(type=LiteLLMCacheType.LOCAL)
    monkeypatch.setattr(litellm, "cache", cache)
    in_memory_cache_obj.flush_cache()
    return cache


async def _drain_pending_cache_writes() -> None:
    if _PENDING_CACHE_WRITES:
        await asyncio.gather(*list(_PENDING_CACHE_WRITES))


def test_get_cache_logic_preserves_dict_equality_and_json_serialization(
    controlled_clock: _ControlledClock,
) -> None:
    cache: Final = Cache(type=LiteLLMCacheType.LOCAL)
    cache.add_cache({"answer": "sdk entry"}, cache_key="sdk-chosen-key")

    result: Final = cache.get_cache(cache_key="sdk-chosen-key")
    assert result == {"answer": "sdk entry"}
    assert json.loads(json.dumps(result)) == {"answer": "sdk entry"}
    assert cached_entry_timestamp(result) == pytest.approx(controlled_clock.now)


def test_sync_completion_cache_age_miss_then_hit(
    controlled_clock: _ControlledClock,
    isolated_local_cache: Cache,
) -> None:
    call_kwargs: Final[dict[str, Any]] = {
        "model": "gpt-4o-mini",
        "messages": [{"role": "user", "content": "What is the capital of France?"}],
        "mock_response": "Paris is the capital of France.",
    }

    miss_response: Final = litellm.completion(**call_kwargs)
    assert "cache_age" not in miss_response._hidden_params
    assert miss_response._hidden_params.get("cache_hit") is not True

    controlled_clock.advance(30.5)

    hit_response: Final = litellm.completion(**call_kwargs)
    assert hit_response._hidden_params.get("cache_hit") is True
    assert hit_response._hidden_params["cache_age"] == pytest.approx(30.5)


@pytest.mark.asyncio
async def test_async_completion_cache_age_miss_then_hit(
    controlled_clock: _ControlledClock,
    isolated_local_cache: Cache,
) -> None:
    call_kwargs: Final[dict[str, Any]] = {
        "model": "gpt-4o-mini",
        "messages": [{"role": "user", "content": "Async capital question"}],
        "mock_response": "Paris",
    }

    miss_response: Final = await litellm.acompletion(**call_kwargs)
    await _drain_pending_cache_writes()
    assert "cache_age" not in miss_response._hidden_params

    controlled_clock.advance(42.25)

    hit_response: Final = await litellm.acompletion(**call_kwargs)
    assert hit_response._hidden_params.get("cache_hit") is True
    assert hit_response._hidden_params["cache_age"] == pytest.approx(42.25)


@pytest.mark.asyncio
async def test_async_embedding_cache_age_single_and_multi_input(
    controlled_clock: _ControlledClock,
    isolated_local_cache: Cache,
) -> None:
    miss_a: Final = await litellm.aembedding(
        model="text-embedding-3-small",
        input="alpha",
        mock_response=[0.1, 0.2, 0.3],
    )
    await _drain_pending_cache_writes()
    assert "cache_age" not in miss_a._hidden_params

    controlled_clock.advance(40.0)

    miss_b: Final = await litellm.aembedding(
        model="text-embedding-3-small",
        input="beta",
        mock_response=[0.4, 0.5, 0.6],
    )
    await _drain_pending_cache_writes()
    assert "cache_age" not in miss_b._hidden_params

    controlled_clock.advance(10.0)

    # Single-input hit: beta is 10s old
    hit_b: Final = await litellm.aembedding(
        model="text-embedding-3-small",
        input="beta",
        mock_response=[0.4, 0.5, 0.6],
    )
    assert hit_b._hidden_params.get("cache_hit") is True
    assert hit_b._hidden_params["cache_age"] == pytest.approx(10.0)

    # Multi-input all-hit: alpha is 50s old, beta is 10s old -> oldest entry age (50s)
    hit_both: Final = await litellm.aembedding(
        model="text-embedding-3-small",
        input=["alpha", "beta"],
        mock_response=[0.9, 0.9, 0.9],
    )
    assert hit_both._hidden_params.get("cache_hit") is True
    assert hit_both._hidden_params["cache_age"] == pytest.approx(50.0)


@pytest.mark.asyncio
async def test_sync_embedding_hitting_per_input_cached_entry_sets_cache_age(
    controlled_clock: _ControlledClock,
    isolated_local_cache: Cache,
) -> None:
    await litellm.aembedding(
        model="text-embedding-3-small",
        input="shared-input",
        mock_response=[0.1, 0.2, 0.3],
    )
    await _drain_pending_cache_writes()

    controlled_clock.advance(25.0)

    sync_hit: Final = litellm.embedding(
        model="text-embedding-3-small",
        input="shared-input",
        mock_response=[0.1, 0.2, 0.3],
    )
    assert sync_hit._hidden_params.get("cache_hit") is True
    assert sync_hit._hidden_params["cache_age"] == pytest.approx(25.0)


class _StubRedisCache(RedisCache):
    """Minimal in-memory RedisCache stand-in to test DualCache Redis -> local backfill."""

    def __init__(self) -> None:
        self._store: dict[str, Any] = {}

    def get_cache(self, key: str, **kwargs: object) -> object:
        return self._store.get(key)

    async def async_get_cache(self, key: str, **kwargs: object) -> object:
        return self._store.get(key)

    def set_cache(self, key: str, value: object, **kwargs: object) -> None:
        self._store[key] = value

    async def async_set_cache(self, key: str, value: object, **kwargs: object) -> None:
        self._store[key] = value

    async def async_set_cache_pipeline(self, cache_list: list[tuple[str, object]], **kwargs: object) -> None:
        for key, value in cache_list:
            self._store[key] = value


@pytest.mark.asyncio
async def test_dual_cache_redis_to_local_backfill_preserves_original_timestamp(
    controlled_clock: _ControlledClock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stub_redis: Final = _StubRedisCache()
    cache: Final = Cache(type=LiteLLMCacheType.LOCAL)
    cache.cache = stub_redis
    monkeypatch.setattr(litellm, "cache", cache)
    in_memory_cache_obj.flush_cache()

    # Step 1: Write embedding to Redis at t=0, then clear local memory to simulate another worker.
    await litellm.aembedding(
        model="text-embedding-3-small",
        input="backfill-vector",
        mock_response=[0.1, 0.2, 0.3],
    )
    await _drain_pending_cache_writes()
    in_memory_cache_obj.flush_cache()

    # Step 2: 50s later, hit Redis and backfill into in_memory_cache_obj.
    controlled_clock.advance(50.0)
    redis_hit: Final = await litellm.aembedding(
        model="text-embedding-3-small",
        input="backfill-vector",
        mock_response=[0.1, 0.2, 0.3],
    )
    assert redis_hit._hidden_params.get("cache_hit") is True
    assert redis_hit._hidden_params["cache_age"] == pytest.approx(50.0)

    # Clear Redis to prove the next hit is served exclusively from the local backfilled copy.
    stub_redis._store.clear()

    # Step 3: 2s later, hit the promoted local copy -> age must be ~52s, NOT 2s.
    controlled_clock.advance(2.0)
    local_hit: Final = await litellm.aembedding(
        model="text-embedding-3-small",
        input="backfill-vector",
        mock_response=[0.1, 0.2, 0.3],
    )
    assert local_hit._hidden_params.get("cache_hit") is True
    assert local_hit._hidden_params["cache_age"] == pytest.approx(52.0)


@pytest.mark.asyncio
async def test_legacy_entries_without_timestamp_leave_cache_age_unset(
    controlled_clock: _ControlledClock,
    isolated_local_cache: Cache,
) -> None:
    # 1. Legacy chat completion entry stored directly without an outer timestamp wrapper
    chat_kwargs: Final[dict[str, Any]] = {
        "model": "gpt-4o-mini",
        "messages": [{"role": "user", "content": "legacy chat"}],
    }
    chat_key: Final = isolated_local_cache.get_cache_key(**chat_kwargs)
    legacy_chat_payload: Final = {
        "id": "chatcmpl-legacy",
        "object": "chat.completion",
        "created": 1_700_000_000,
        "model": "gpt-4o-mini",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "legacy answer"},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 2, "completion_tokens": 2, "total_tokens": 4},
    }
    isolated_local_cache.cache.set_cache(chat_key, legacy_chat_payload)

    chat_hit: Final = await litellm.acompletion(**chat_kwargs, mock_response="fresh")
    assert chat_hit._hidden_params.get("cache_hit") is True
    assert "cache_age" not in chat_hit._hidden_params

    # 2. Legacy per-input embedding entry stored without an outer timestamp wrapper or timestamp field
    emb_kwargs: Final[dict[str, Any]] = {
        "model": "text-embedding-3-small",
        "input": "legacy-embedding",
    }
    emb_key: Final = isolated_local_cache.get_cache_key(**emb_kwargs)
    legacy_emb_payload: Final = {
        "embedding": [0.1, 0.2, 0.3],
        "index": 0,
        "object": "embedding",
        "model": "text-embedding-3-small",
        "prompt_tokens": 2,
        "prompt_tokens_details": None,
        "format_version": EMBEDDING_CACHE_FORMAT_VERSION,
        "litellm_model_prefix": None,
    }
    isolated_local_cache.cache.set_cache(emb_key, legacy_emb_payload)

    emb_hit: Final = await litellm.aembedding(**emb_kwargs, mock_response=[0.9, 0.9, 0.9])
    assert emb_hit._hidden_params.get("cache_hit") is True
    assert "cache_age" not in emb_hit._hidden_params


def test_clock_skew_clamps_cache_age_to_zero(
    controlled_clock: _ControlledClock,
    isolated_local_cache: Cache,
) -> None:
    call_kwargs: Final[dict[str, Any]] = {
        "model": "gpt-4o-mini",
        "messages": [{"role": "user", "content": "clock skew"}],
        "mock_response": "ok",
    }
    litellm.completion(**call_kwargs)
    controlled_clock.advance(-5.0)

    hit_response: Final = litellm.completion(**call_kwargs)
    assert hit_response._hidden_params.get("cache_hit") is True
    assert hit_response._hidden_params["cache_age"] == pytest.approx(0.0)


def test_proxy_custom_headers_include_x_litellm_cache_age_on_hit_only() -> None:
    user_auth: Final = UserAPIKeyAuth(api_key="sk-test")

    hit_headers: Final = ProxyBaseLLMRequestProcessing.get_custom_headers(
        user_api_key_dict=user_auth,
        cache_key="cache-key-123",
        hidden_params={"cache_hit": True, "cache_age": 30.5},
    )
    assert hit_headers["x-litellm-cache-key"] == "cache-key-123"
    assert hit_headers["x-litellm-cache-age"] == "30.5"

    # Zero-second hit must still emit header (0.0 is not falsy-dropped)
    zero_age_headers: Final = ProxyBaseLLMRequestProcessing.get_custom_headers(
        user_api_key_dict=user_auth,
        cache_key="cache-key-zero",
        hidden_params={"cache_hit": True, "cache_age": 0.0},
    )
    assert zero_age_headers["x-litellm-cache-age"] == "0.0"

    # Embeddings hit without cache_key still emits x-litellm-cache-age
    embedding_hit_headers: Final = ProxyBaseLLMRequestProcessing.get_custom_headers(
        user_api_key_dict=user_auth,
        cache_key="",
        hidden_params={"cache_hit": True, "cache_age": 12.25},
    )
    assert "x-litellm-cache-key" not in embedding_hit_headers
    assert embedding_hit_headers["x-litellm-cache-age"] == "12.25"

    # Dict-style response (e.g. Anthropic /v1/messages) falls back to logging_obj.caching_details
    logging_obj: Final = LiteLLMLoggingObj(
        model="claude-3-5-sonnet",
        messages=[],
        stream=False,
        call_type="aanthropic_messages",
        start_time=None,
        litellm_call_id="call-1",
        function_id="fn-1",
    )
    logging_obj.caching_details = CachingDetails(cache_hit=True, cache_duration_ms=1.0, cache_age=7.5)
    logging_fallback_headers: Final = ProxyBaseLLMRequestProcessing.get_custom_headers(
        user_api_key_dict=user_auth,
        hidden_params={},
        litellm_logging_obj=logging_obj,
    )
    assert logging_fallback_headers["x-litellm-cache-age"] == "7.5"

    # Cache miss or legacy entry without cache_age omits the header
    miss_headers: Final = ProxyBaseLLMRequestProcessing.get_custom_headers(
        user_api_key_dict=user_auth,
        hidden_params={},
    )
    assert "x-litellm-cache-age" not in miss_headers

    assert "x-litellm-cache-age" in LITELLM_UI_ALLOW_HEADERS


def test_dual_cache_sync_backfill_preserves_original_timestamp(
    controlled_clock: _ControlledClock,
) -> None:
    stub_redis: Final = _StubRedisCache()
    local_mem: Final = InMemoryCache()
    dual: Final = DualCache(in_memory_cache=local_mem, redis_cache=stub_redis)
    cache: Final = Cache(type=LiteLLMCacheType.LOCAL)
    cache.cache = dual

    cache.add_cache({"answer": "cached"}, cache_key="k-dual")
    local_mem.flush_cache()

    controlled_clock.advance(50.0)
    first_hit: Final = cache.get_cache(cache_key="k-dual")
    assert first_hit == {"answer": "cached"}
    assert cached_entry_timestamp(first_hit) == pytest.approx(controlled_clock.now - 50.0)

    stub_redis._store.clear()
    controlled_clock.advance(2.0)
    second_hit: Final = cache.get_cache(cache_key="k-dual")
    assert second_hit == {"answer": "cached"}
    assert cached_entry_timestamp(second_hit) == pytest.approx(controlled_clock.now - 52.0)
