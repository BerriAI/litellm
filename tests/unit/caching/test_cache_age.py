"""Tests for returning cache entry age on cache hits (SDK _hidden_params['cache_age'] and Proxy x-litellm-cache-age)."""

from __future__ import annotations

import asyncio
import datetime
import json
from typing import Any, Final

import pytest

import litellm
from litellm.caching.caching import Cache, LiteLLMCacheType, SerializedResponse, cached_entry_timestamp
from litellm.caching.caching_handler import (
    _PENDING_CACHE_WRITES,
    LLMCachingHandler,
    _current_format_embedding_entry,
    in_memory_cache_obj,
)
from litellm.caching.dual_cache import DualCache
from litellm.caching.in_memory_cache import InMemoryCache
from litellm.caching.redis_cache import RedisCache
from litellm.constants import LITELLM_MODEL_PREFIX_HIDDEN_PARAM, LITELLM_UI_ALLOW_HEADERS
from litellm.litellm_core_utils.add_retry_fallback_headers import get_hidden_params_dict
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.llms.anthropic.messages.native.response_cache import CachedAnthropicMessagesStreamIterator
from litellm.messages.dispatch import anthropic_messages
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing
from litellm.responses.streaming_iterator import CachedResponsesAPIStreamingIterator
from litellm.rust_bridge.host import cache as rust_host_cache
from litellm.types.caching import CACHED_STREAM_EVENTS_KEY, EMBEDDING_CACHE_FORMAT_VERSION
from litellm.types.llms.openai import ResponsesAPIResponse
from litellm.types.utils import CachingDetails, CallTypes, ModelResponse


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


async def _wait_for_cached_key(cache: Cache, cache_key: str, *, timeout: float = 2.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        await _drain_pending_cache_writes()
        if cache.cache.get_cache(cache_key) is not None:
            return
        await asyncio.sleep(0.01)
    raise AssertionError(f"Cache key {cache_key!r} was not written within {timeout}s")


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


class _StubLoggingWithoutCachingDetails:
    def __init__(self) -> None:
        self.litellm_params: dict[str, Any] = {"metadata": {"deployment": "openai/gpt-4o-mini"}}
        self.litellm_call_id: str = "stub-call-id"


class _StubLoggingWithNonMappingCachingDetails:
    def __init__(self) -> None:
        self.litellm_params: dict[str, Any] = {"metadata": {"deployment": "openai/gpt-4o-mini"}}
        self.litellm_call_id: str = "stub-call-id"
        self.caching_details: object = "not-a-mapping"


def test_get_custom_headers_tolerates_stub_without_or_non_mapping_caching_details() -> None:
    user_auth: Final = UserAPIKeyAuth(api_key="sk-test")

    for stub in (_StubLoggingWithoutCachingDetails(), _StubLoggingWithNonMappingCachingDetails()):
        headers = ProxyBaseLLMRequestProcessing.get_custom_headers(
            user_api_key_dict=user_auth,
            model_id="deployment-uuid",
            hidden_params={},
            litellm_logging_obj=stub,  # type: ignore[arg-type]
        )
        assert "x-litellm-cache-age" not in headers
        assert headers["x-litellm-model-id"] == "deployment-uuid"
        assert headers["x-litellm-model-name"] == "openai/gpt-4o-mini"


def test_get_custom_headers_error_path_does_not_leak_cache_age_from_logging_obj() -> None:
    user_auth: Final = UserAPIKeyAuth(api_key="sk-test")
    logging_obj: Final = LiteLLMLoggingObj(
        model="gpt-4o-mini",
        messages=[],
        stream=False,
        call_type="acompletion",
        start_time=None,
        litellm_call_id="call-err",
        function_id="fn-err",
    )
    logging_obj.caching_details = CachingDetails(cache_hit=True, cache_duration_ms=1.0, cache_age=15.0)

    error_headers: Final = ProxyBaseLLMRequestProcessing.get_custom_headers(
        user_api_key_dict=user_auth,
        hidden_params={},
        litellm_logging_obj=logging_obj,
        read_timing_from_logging_obj=False,
    )
    assert "x-litellm-cache-age" not in error_headers

    success_headers: Final = ProxyBaseLLMRequestProcessing.get_custom_headers(
        user_api_key_dict=user_auth,
        hidden_params={},
        litellm_logging_obj=logging_obj,
        read_timing_from_logging_obj=True,
    )
    assert success_headers["x-litellm-cache-age"] == "15.0"


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), float("-inf")])
async def test_non_finite_timestamps_and_cache_age_leave_cache_age_unset(
    bad_value: float,
    controlled_clock: _ControlledClock,
    isolated_local_cache: Cache,
) -> None:
    # 1. Completion entry with non-finite outer timestamp
    chat_kwargs: Final[dict[str, Any]] = {
        "model": "gpt-4o-mini",
        "messages": [{"role": "user", "content": f"non-finite-{bad_value}"}],
    }
    chat_key: Final = isolated_local_cache.get_cache_key(**chat_kwargs)
    chat_payload: Final = {
        "id": "chatcmpl-nonfinite",
        "object": "chat.completion",
        "created": 1_700_000_000,
        "model": "gpt-4o-mini",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "cached"},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 2, "completion_tokens": 2, "total_tokens": 4},
    }
    isolated_local_cache.cache.set_cache(chat_key, {"response": chat_payload, "timestamp": bad_value})

    raw_entry: Final = isolated_local_cache.get_cache(cache_key=chat_key)
    assert cached_entry_timestamp(raw_entry) is None

    chat_hit: Final = await litellm.acompletion(**chat_kwargs, mock_response="fresh")
    assert chat_hit._hidden_params.get("cache_hit") is True
    assert "cache_age" not in chat_hit._hidden_params

    # 2. Embedding entry with non-finite outer timestamp or inner timestamp
    emb_kwargs: Final[dict[str, Any]] = {
        "model": "text-embedding-3-small",
        "input": f"non-finite-emb-{bad_value}",
    }
    emb_key: Final = isolated_local_cache.get_cache_key(**emb_kwargs)
    emb_payload: Final = {
        "embedding": [0.1, 0.2, 0.3],
        "index": 0,
        "object": "embedding",
        "model": "text-embedding-3-small",
        "prompt_tokens": 2,
        "prompt_tokens_details": None,
        "format_version": EMBEDDING_CACHE_FORMAT_VERSION,
        "litellm_model_prefix": None,
    }
    isolated_local_cache.cache.set_cache(emb_key, {"response": emb_payload, "timestamp": bad_value})

    emb_hit: Final = await litellm.aembedding(**emb_kwargs, mock_response=[0.9, 0.9, 0.9])
    assert emb_hit._hidden_params.get("cache_hit") is True
    assert "cache_age" not in emb_hit._hidden_params

    normalized_emb: Final = _current_format_embedding_entry({**emb_payload, "timestamp": bad_value})
    assert normalized_emb is not None
    assert "timestamp" not in normalized_emb

    # 3. Proxy header helper rejects non-finite cache_age from hidden_params or logging_obj
    user_auth: Final = UserAPIKeyAuth(api_key="sk-test")
    headers_from_hidden: Final = ProxyBaseLLMRequestProcessing.get_custom_headers(
        user_api_key_dict=user_auth,
        hidden_params={"cache_hit": True, "cache_age": bad_value},
    )
    assert "x-litellm-cache-age" not in headers_from_hidden

    logging_obj: Final = LiteLLMLoggingObj(
        model="gpt-4o-mini",
        messages=[],
        stream=False,
        call_type="acompletion",
        start_time=None,
        litellm_call_id="call-nonfinite",
        function_id="fn-nonfinite",
    )
    logging_obj.caching_details = CachingDetails(cache_hit=True, cache_duration_ms=1.0, cache_age=bad_value)
    headers_from_logging: Final = ProxyBaseLLMRequestProcessing.get_custom_headers(
        user_api_key_dict=user_auth,
        hidden_params={},
        litellm_logging_obj=logging_obj,
    )
    assert "x-litellm-cache-age" not in headers_from_logging


@pytest.mark.asyncio
async def test_async_embedding_partial_hit_and_mixed_legacy_timestamp_cache_age(
    controlled_clock: _ControlledClock,
    isolated_local_cache: Cache,
) -> None:
    await litellm.aembedding(
        model="text-embedding-3-small",
        input="cached-old",
        mock_response=[0.1, 0.2, 0.3],
    )
    await _drain_pending_cache_writes()

    controlled_clock.advance(30.0)

    await litellm.aembedding(
        model="text-embedding-3-small",
        input="cached-new",
        mock_response=[0.4, 0.5, 0.6],
    )
    await _drain_pending_cache_writes()

    controlled_clock.advance(15.0)

    # Partial hit: 2 cached (ages 45s and 15s) + 1 uncached -> oldest cached input age (45s)
    partial_hit: Final = await litellm.aembedding(
        model="text-embedding-3-small",
        input=["cached-old", "cached-new", "uncached-fresh"],
        mock_response=[0.7, 0.8, 0.9],
    )
    await _drain_pending_cache_writes()
    assert partial_hit._hidden_params.get("cache_hit") is True
    assert partial_hit._hidden_params["cache_age"] == pytest.approx(45.0)

    user_auth: Final = UserAPIKeyAuth(api_key="sk-test")
    partial_headers: Final = ProxyBaseLLMRequestProcessing.get_custom_headers(
        user_api_key_dict=user_auth,
        hidden_params=partial_hit._hidden_params,
    )
    assert partial_headers["x-litellm-cache-age"] == "45.0"

    # Seed a legacy per-input embedding entry without a timestamp
    legacy_key: Final = isolated_local_cache.get_cache_key(
        model="text-embedding-3-small",
        input="legacy-no-ts",
    )
    isolated_local_cache.cache.set_cache(
        legacy_key,
        {
            "embedding": [0.2, 0.2, 0.2],
            "index": 0,
            "object": "embedding",
            "model": "text-embedding-3-small",
            "prompt_tokens": 2,
            "prompt_tokens_details": None,
            "format_version": EMBEDDING_CACHE_FORMAT_VERSION,
            "litellm_model_prefix": None,
        },
    )

    # Mixed timestamped + legacy full hit -> cache_age must remain unset
    mixed_full: Final = await litellm.aembedding(
        model="text-embedding-3-small",
        input=["cached-old", "legacy-no-ts"],
        mock_response=[0.9, 0.9, 0.9],
    )
    assert mixed_full._hidden_params.get("cache_hit") is True
    assert "cache_age" not in mixed_full._hidden_params

    # Mixed timestamped + legacy partial hit -> cache_age must remain unset
    mixed_partial: Final = await litellm.aembedding(
        model="text-embedding-3-small",
        input=["cached-old", "legacy-no-ts", "brand-new-uncached"],
        mock_response=[0.9, 0.9, 0.9],
    )
    assert mixed_partial._hidden_params.get("cache_hit") is True
    assert "cache_age" not in mixed_partial._hidden_params


@pytest.mark.asyncio
async def test_streaming_completion_cache_hits_set_cache_age(
    controlled_clock: _ControlledClock,
    isolated_local_cache: Cache,
) -> None:
    sync_kwargs: Final[dict[str, Any]] = {
        "model": "gpt-4o-mini",
        "messages": [{"role": "user", "content": "sync stream cache age"}],
        "stream": True,
        "mock_response": "hello sync stream",
    }
    sync_miss: Final = litellm.completion(**sync_kwargs)
    _ = list(sync_miss)
    assert "cache_age" not in sync_miss._hidden_params

    controlled_clock.advance(18.5)

    sync_hit: Final = litellm.completion(**sync_kwargs)
    _ = list(sync_hit)
    assert sync_hit._hidden_params.get("cache_hit") is True
    assert sync_hit._hidden_params["cache_age"] == pytest.approx(18.5)

    async_kwargs: Final[dict[str, Any]] = {
        "model": "gpt-4o-mini",
        "messages": [{"role": "user", "content": "async stream cache age"}],
        "stream": True,
        "mock_response": "hello async stream",
    }
    async_cache_key: Final = isolated_local_cache.get_cache_key(
        model=async_kwargs["model"],
        messages=async_kwargs["messages"],
        stream=True,
    )
    async_miss: Final = await litellm.acompletion(**async_kwargs)
    _ = [chunk async for chunk in async_miss]
    await _wait_for_cached_key(isolated_local_cache, async_cache_key)
    assert "cache_age" not in async_miss._hidden_params

    controlled_clock.advance(27.25)

    async_hit: Final = await litellm.acompletion(**async_kwargs)
    _ = [chunk async for chunk in async_hit]
    assert async_hit._hidden_params.get("cache_hit") is True
    assert async_hit._hidden_params["cache_age"] == pytest.approx(27.25)


@pytest.mark.asyncio
async def test_rust_bridge_restore_hit_and_stream_hit_cache_age(
    controlled_clock: _ControlledClock,
    isolated_local_cache: Cache,
) -> None:
    def _new_logger(call_id: str, *, stream: bool) -> LiteLLMLoggingObj:
        return LiteLLMLoggingObj(
            model="anthropic/claude-3-5-sonnet-20241022",
            messages=[{"role": "user", "content": "hi"}],
            stream=stream,
            call_type=CallTypes.aanthropic_messages.value,
            start_time=datetime.datetime.now(),
            litellm_call_id=call_id,
            function_id=f"fn-{call_id}",
        )

    msg_payload: Final[dict[str, Any]] = {
        "id": "msg_01",
        "type": "message",
        "role": "assistant",
        "model": "claude-3-5-sonnet-20241022",
        "content": [{"type": "text", "text": "hello from rust cache"}],
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 5, "output_tokens": 4},
    }

    # 1. restore_hit with timestamped entry stamps cache_age onto _hidden_params
    ts_kwargs: Final[dict[str, Any]] = {
        "model": "anthropic/claude-3-5-sonnet-20241022",
        "messages": [{"role": "user", "content": "rust restore timestamped"}],
        "max_tokens": 64,
        "stream": False,
    }
    isolated_local_cache.add_cache(msg_payload, **ts_kwargs)
    controlled_clock.advance(23.5)

    logger_ts: Final = _new_logger("rust-restore-ts", stream=False)
    hit_raw: Final = await rust_host_cache.lookup(
        isolated_local_cache,
        anthropic_messages,
        litellm_logging_obj=logger_ts,
        **ts_kwargs,
    )
    assert hit_raw is not None
    restored_model: Final = ModelResponse()
    rust_host_cache.restore_hit(restored_model, logger_ts)
    assert restored_model._hidden_params.get("cache_hit") is True
    assert restored_model._hidden_params["cache_age"] == pytest.approx(23.5)

    # 2. restore_hit with legacy entry without timestamp leaves cache_age unset
    legacy_kwargs: Final[dict[str, Any]] = {
        "model": "anthropic/claude-3-5-sonnet-20241022",
        "messages": [{"role": "user", "content": "rust restore legacy"}],
        "max_tokens": 64,
        "stream": False,
    }
    legacy_key: Final = isolated_local_cache.get_cache_key(**legacy_kwargs)
    isolated_local_cache.cache.set_cache(legacy_key, msg_payload)

    logger_legacy: Final = _new_logger("rust-restore-legacy", stream=False)
    legacy_hit_raw: Final = await rust_host_cache.lookup(
        isolated_local_cache,
        anthropic_messages,
        litellm_logging_obj=logger_legacy,
        **legacy_kwargs,
    )
    assert legacy_hit_raw is not None
    restored_legacy: Final = ModelResponse()
    rust_host_cache.restore_hit(restored_legacy, logger_legacy)
    assert restored_legacy._hidden_params.get("cache_hit") is True
    assert "cache_age" not in restored_legacy._hidden_params

    # 3. stream_hit with timestamped entry stamps cache_age onto CachedAnthropicMessagesStreamIterator
    sse_events: Final[tuple[str, ...]] = (
        'event: message_start\ndata: {"type":"message_start","message":{"id":"msg_s1","type":"message","role":"assistant","content":[],"model":"claude-3-5-sonnet-20241022","usage":{"input_tokens":5,"output_tokens":0}}}\n\n',
        'event: content_block_start\ndata: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}\n\n',
        'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"hi"}}\n\n',
        'event: message_stop\ndata: {"type":"message_stop"}\n\n',
    )
    stream_payload: Final[dict[str, Any]] = {CACHED_STREAM_EVENTS_KEY: list(sse_events)}
    stream_ts_kwargs: Final[dict[str, Any]] = {
        "model": "anthropic/claude-3-5-sonnet-20241022",
        "messages": [{"role": "user", "content": "rust stream timestamped"}],
        "max_tokens": 64,
        "stream": True,
    }
    isolated_local_cache.add_cache(stream_payload, **stream_ts_kwargs)
    controlled_clock.advance(19.25)

    logger_stream_ts: Final = _new_logger("rust-stream-ts", stream=True)
    stream_raw: Final = await rust_host_cache.lookup(
        isolated_local_cache,
        anthropic_messages,
        litellm_logging_obj=logger_stream_ts,
        **stream_ts_kwargs,
    )
    assert stream_raw is not None
    stream_obj: Final = rust_host_cache.stream_hit(logger_stream_ts)
    assert isinstance(stream_obj, CachedAnthropicMessagesStreamIterator)
    assert stream_obj._hidden_params.get("cache_hit") is True
    assert stream_obj._hidden_params["cache_age"] == pytest.approx(19.25)

    # 4. stream_hit with legacy entry without timestamp leaves cache_age unset
    stream_legacy_kwargs: Final[dict[str, Any]] = {
        "model": "anthropic/claude-3-5-sonnet-20241022",
        "messages": [{"role": "user", "content": "rust stream legacy"}],
        "max_tokens": 64,
        "stream": True,
    }
    stream_legacy_key: Final = isolated_local_cache.get_cache_key(**stream_legacy_kwargs)
    isolated_local_cache.cache.set_cache(stream_legacy_key, stream_payload)

    logger_stream_legacy: Final = _new_logger("rust-stream-legacy", stream=True)
    stream_legacy_raw: Final = await rust_host_cache.lookup(
        isolated_local_cache,
        anthropic_messages,
        litellm_logging_obj=logger_stream_legacy,
        **stream_legacy_kwargs,
    )
    assert stream_legacy_raw is not None
    stream_legacy_obj: Final = rust_host_cache.stream_hit(logger_stream_legacy)
    assert isinstance(stream_legacy_obj, CachedAnthropicMessagesStreamIterator)
    assert stream_legacy_obj._hidden_params.get("cache_hit") is True
    assert "cache_age" not in stream_legacy_obj._hidden_params


@pytest.mark.parametrize("bad_age", [-0.01, -5.0, True, False])
def test_negative_and_boolean_cache_age_headers_are_omitted(bad_age: float | bool) -> None:
    user_auth: Final = UserAPIKeyAuth(api_key="sk-test")

    headers_from_hidden: Final = ProxyBaseLLMRequestProcessing.get_custom_headers(
        user_api_key_dict=user_auth,
        hidden_params={"cache_hit": True, "cache_age": bad_age},
    )
    assert "x-litellm-cache-age" not in headers_from_hidden

    logging_obj: Final = LiteLLMLoggingObj(
        model="gpt-4o-mini",
        messages=[],
        stream=False,
        call_type="acompletion",
        start_time=None,
        litellm_call_id="call-bad-age",
        function_id="fn-bad-age",
    )
    logging_obj.caching_details = CachingDetails(
        cache_hit=True,
        cache_duration_ms=1.0,
        cache_age=bad_age,  # type: ignore[typeddict-item]
    )
    headers_from_logging: Final = ProxyBaseLLMRequestProcessing.get_custom_headers(
        user_api_key_dict=user_auth,
        hidden_params={},
        litellm_logging_obj=logging_obj,
    )
    assert "x-litellm-cache-age" not in headers_from_logging


@pytest.mark.asyncio
async def test_text_completion_sync_and_async_cache_age(
    controlled_clock: _ControlledClock,
    isolated_local_cache: Cache,
) -> None:
    sync_kwargs: Final[dict[str, Any]] = {
        "model": "gpt-3.5-turbo-instruct",
        "prompt": "sync text cache age",
        "mock_response": "sync text reply",
    }
    sync_miss: Final = litellm.text_completion(**sync_kwargs)
    assert "cache_age" not in get_hidden_params_dict(sync_miss)

    controlled_clock.advance(14.5)

    sync_hit: Final = litellm.text_completion(**sync_kwargs)
    sync_hidden: Final = get_hidden_params_dict(sync_hit)
    assert sync_hidden.get("cache_hit") is True
    assert sync_hidden["cache_age"] == pytest.approx(14.5)

    async_kwargs: Final[dict[str, Any]] = {
        "model": "gpt-3.5-turbo-instruct",
        "prompt": "async text cache age",
        "mock_response": "async text reply",
    }
    async_miss: Final = await litellm.atext_completion(**async_kwargs)
    await _drain_pending_cache_writes()
    assert "cache_age" not in get_hidden_params_dict(async_miss)

    controlled_clock.advance(21.75)

    async_hit: Final = await litellm.atext_completion(**async_kwargs)
    async_hidden: Final = get_hidden_params_dict(async_hit)
    assert async_hidden.get("cache_hit") is True
    assert async_hidden["cache_age"] == pytest.approx(21.75)


@pytest.mark.asyncio
async def test_responses_and_aresponses_non_streaming_and_streaming_cache_age(
    controlled_clock: _ControlledClock,
    isolated_local_cache: Cache,
) -> None:
    sample_response: Final = ResponsesAPIResponse(
        id="resp_cache_age_1",
        created_at=int(controlled_clock.now),
        status="completed",
        model="gpt-4o",
        object="response",
        output=[
            {
                "type": "message",
                "id": "msg_resp_1",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "cached responses reply", "annotations": []}],
            }
        ],
    )

    # 1. Async non-streaming and streaming (CachedResponsesAPIStreamingIterator)
    async_handler: Final = LLMCachingHandler(
        original_function=litellm.aresponses,
        request_kwargs={},
        start_time=datetime.datetime.now(),
    )
    base_kwargs: Final[dict[str, Any]] = {
        "model": "gpt-4o",
        "input": "Tell me about cache age",
        "caching": True,
    }
    await async_handler.async_set_cache(
        result=sample_response,
        original_function=litellm.aresponses,
        kwargs=base_kwargs,
    )
    await _drain_pending_cache_writes()

    stream_kwargs: Final[dict[str, Any]] = {**base_kwargs, "stream": True}
    await async_handler.async_set_cache(
        result=sample_response,
        original_function=litellm.aresponses,
        kwargs=stream_kwargs,
    )
    await _drain_pending_cache_writes()

    controlled_clock.advance(33.5)

    non_stream_logger: Final = LiteLLMLoggingObj(
        litellm_call_id="resp-async-nonstream",
        call_type=CallTypes.aresponses.value,
        model="gpt-4o",
        messages=[],
        function_id="fn-resp-1",
        stream=False,
        start_time=datetime.datetime.now(),
    )
    non_stream_hit: Final = await async_handler.async_get_cache(
        model="gpt-4o",
        original_function=litellm.aresponses,
        logging_obj=non_stream_logger,
        start_time=datetime.datetime.now(),
        call_type=CallTypes.aresponses.value,
        kwargs=dict(base_kwargs),
    )
    assert non_stream_hit is not None
    assert isinstance(non_stream_hit.cached_result, ResponsesAPIResponse)
    assert non_stream_hit.cached_result._hidden_params.get("cache_hit") is True
    assert non_stream_hit.cached_result._hidden_params["cache_age"] == pytest.approx(33.5)
    assert non_stream_logger.caching_details is not None
    assert non_stream_logger.caching_details.get("cache_age") == pytest.approx(33.5)

    stream_logger: Final = LiteLLMLoggingObj(
        litellm_call_id="resp-async-stream",
        call_type=CallTypes.aresponses.value,
        model="gpt-4o",
        messages=[],
        function_id="fn-resp-2",
        stream=True,
        start_time=datetime.datetime.now(),
    )
    stream_hit: Final = await async_handler.async_get_cache(
        model="gpt-4o",
        original_function=litellm.aresponses,
        logging_obj=stream_logger,
        start_time=datetime.datetime.now(),
        call_type=CallTypes.aresponses.value,
        kwargs=dict(stream_kwargs),
    )
    assert stream_hit is not None
    assert isinstance(stream_hit.cached_result, CachedResponsesAPIStreamingIterator)
    assert stream_hit.cached_result._hidden_params.get("cache_hit") is True
    assert stream_hit.cached_result._hidden_params["cache_age"] == pytest.approx(33.5)
    events: Final = [evt async for evt in stream_hit.cached_result]
    assert len(events) > 0

    # 2. Sync responses (non-streaming and streaming)
    controlled_clock.advance(4.5)
    sync_handler: Final = LLMCachingHandler(
        original_function=litellm.responses,
        request_kwargs={},
        start_time=datetime.datetime.now(),
    )
    sync_logger: Final = LiteLLMLoggingObj(
        litellm_call_id="resp-sync-nonstream",
        call_type=CallTypes.responses.value,
        model="gpt-4o",
        messages=[],
        function_id="fn-resp-3",
        stream=False,
        start_time=datetime.datetime.now(),
    )
    sync_hit: Final = sync_handler.sync_get_cache(
        model="gpt-4o",
        original_function=litellm.responses,
        logging_obj=sync_logger,
        start_time=datetime.datetime.now(),
        call_type=CallTypes.responses.value,
        kwargs=dict(base_kwargs),
    )
    assert isinstance(sync_hit.cached_result, ResponsesAPIResponse)
    assert sync_hit.cached_result._hidden_params.get("cache_hit") is True
    assert sync_hit.cached_result._hidden_params["cache_age"] == pytest.approx(38.0)

    sync_stream_logger: Final = LiteLLMLoggingObj(
        litellm_call_id="resp-sync-stream",
        call_type=CallTypes.responses.value,
        model="gpt-4o",
        messages=[],
        function_id="fn-resp-4",
        stream=True,
        start_time=datetime.datetime.now(),
    )
    sync_stream_hit: Final = sync_handler.sync_get_cache(
        model="gpt-4o",
        original_function=litellm.responses,
        logging_obj=sync_stream_logger,
        start_time=datetime.datetime.now(),
        call_type=CallTypes.responses.value,
        kwargs=dict(stream_kwargs),
    )
    assert isinstance(sync_stream_hit.cached_result, CachedResponsesAPIStreamingIterator)
    assert sync_stream_hit.cached_result._hidden_params.get("cache_hit") is True
    assert sync_stream_hit.cached_result._hidden_params["cache_age"] == pytest.approx(38.0)


@pytest.mark.asyncio
@pytest.mark.parametrize("bool_ts", [True, False])
async def test_boolean_timestamps_leave_cache_age_unset(
    bool_ts: bool,
    controlled_clock: _ControlledClock,
    isolated_local_cache: Cache,
) -> None:
    chat_kwargs: Final[dict[str, Any]] = {
        "model": "gpt-4o-mini",
        "messages": [{"role": "user", "content": f"bool-ts-{bool_ts}"}],
    }
    chat_key: Final = isolated_local_cache.get_cache_key(**chat_kwargs)
    chat_payload: Final = {
        "id": "chatcmpl-boolts",
        "object": "chat.completion",
        "created": 1_700_000_000,
        "model": "gpt-4o-mini",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "cached"},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 2, "completion_tokens": 2, "total_tokens": 4},
    }
    isolated_local_cache.cache.set_cache(chat_key, {"response": chat_payload, "timestamp": bool_ts})

    raw_entry: Final = isolated_local_cache.get_cache(cache_key=chat_key)
    assert cached_entry_timestamp(raw_entry) is None

    chat_hit: Final = await litellm.acompletion(**chat_kwargs, mock_response="fresh")
    assert chat_hit._hidden_params.get("cache_hit") is True
    assert "cache_age" not in chat_hit._hidden_params

    emb_payload: Final[dict[str, Any]] = {
        "embedding": [0.1, 0.2, 0.3],
        "index": 0,
        "object": "embedding",
        "model": "text-embedding-3-small",
        "prompt_tokens": 2,
        "prompt_tokens_details": None,
        "format_version": EMBEDDING_CACHE_FORMAT_VERSION,
        "litellm_model_prefix": None,
    }
    normalized: Final = _current_format_embedding_entry({**emb_payload, "timestamp": bool_ts})
    assert normalized is not None
    assert "timestamp" not in normalized

    emb_kwargs: Final[dict[str, Any]] = {
        "model": "text-embedding-3-small",
        "input": f"bool-ts-emb-{bool_ts}",
    }
    emb_key: Final = isolated_local_cache.get_cache_key(**emb_kwargs)
    isolated_local_cache.cache.set_cache(
        emb_key,
        {"response": {**emb_payload, "timestamp": bool_ts}, "timestamp": bool_ts},
    )

    emb_hit: Final = await litellm.aembedding(**emb_kwargs, mock_response=[0.9, 0.9, 0.9])
    assert emb_hit._hidden_params.get("cache_hit") is True
    assert "cache_age" not in emb_hit._hidden_params


@pytest.mark.asyncio
async def test_serialized_response_with_model_prefix_preserves_model_prefix_and_cache_age(
    controlled_clock: _ControlledClock,
    isolated_local_cache: Cache,
) -> None:
    chat_kwargs: Final[dict[str, Any]] = {
        "model": "gpt-4o-mini",
        "messages": [{"role": "user", "content": "serialized-prefix-cache-age"}],
    }
    chat_payload: Final = {
        "id": "chatcmpl-prefix",
        "object": "chat.completion",
        "created": 1_700_000_000,
        "model": "gpt-4o-mini",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "prefixed answer"},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 2, "completion_tokens": 2, "total_tokens": 4},
    }
    serialized: Final = SerializedResponse(
        response=json.dumps(chat_payload),
        model_prefix="openai/",
    )
    isolated_local_cache.add_cache(serialized, **chat_kwargs)

    raw_entry: Final = isolated_local_cache.get_cache(**chat_kwargs)
    assert isinstance(raw_entry, dict)
    assert raw_entry.get(LITELLM_MODEL_PREFIX_HIDDEN_PARAM) == "openai/"
    assert cached_entry_timestamp(raw_entry) == pytest.approx(controlled_clock.now)

    controlled_clock.advance(16.25)

    hit: Final = await litellm.acompletion(**chat_kwargs, mock_response="fresh")
    assert hit._hidden_params.get("cache_hit") is True
    assert hit._hidden_params.get(LITELLM_MODEL_PREFIX_HIDDEN_PARAM) == "openai/"
    assert hit._hidden_params["cache_age"] == pytest.approx(16.25)


@pytest.mark.asyncio
@pytest.mark.parametrize("corrupt_payload", [b"not-valid-json", b"\xff\xfe", 123, None])
async def test_corrupt_bytes_and_scalar_timestamped_cache_entries_fail_closed_to_miss(
    corrupt_payload: object,
    controlled_clock: _ControlledClock,
    isolated_local_cache: Cache,
) -> None:
    # Direct Cache.get_cache / async_get_cache must treat corrupt payloads as a miss (None)
    direct_key: Final = f"corrupt-direct-{type(corrupt_payload).__name__}-{corrupt_payload!r}"
    isolated_local_cache.cache.set_cache(
        direct_key,
        {"timestamp": controlled_clock.now, "response": corrupt_payload},
    )
    assert isolated_local_cache.get_cache(cache_key=direct_key) is None
    assert await isolated_local_cache.async_get_cache(cache_key=direct_key) is None

    # Sync completion falls back cleanly to a fresh ModelResponse without crashing
    sync_kwargs: Final[dict[str, Any]] = {
        "model": "gpt-4o-mini",
        "messages": [{"role": "user", "content": f"corrupt-sync-{corrupt_payload!r}"}],
    }
    sync_key: Final = isolated_local_cache.get_cache_key(**sync_kwargs)
    isolated_local_cache.cache.set_cache(
        sync_key,
        {"timestamp": controlled_clock.now, "response": corrupt_payload},
    )
    sync_res: Final = litellm.completion(**sync_kwargs, mock_response="fresh-sync-fallback")
    assert isinstance(sync_res, ModelResponse)
    assert sync_res.choices[0].message.content == "fresh-sync-fallback"
    assert sync_res._hidden_params.get("cache_hit") is not True
    assert "cache_age" not in sync_res._hidden_params

    # Async completion falls back cleanly to a fresh ModelResponse instead of returning raw payload
    async_kwargs: Final[dict[str, Any]] = {
        "model": "gpt-4o-mini",
        "messages": [{"role": "user", "content": f"corrupt-async-{corrupt_payload!r}"}],
    }
    async_key: Final = isolated_local_cache.get_cache_key(**async_kwargs)
    isolated_local_cache.cache.set_cache(
        async_key,
        {"timestamp": controlled_clock.now, "response": corrupt_payload},
    )
    async_res: Final = await litellm.acompletion(**async_kwargs, mock_response="fresh-async-fallback")
    await _drain_pending_cache_writes()
    assert isinstance(async_res, ModelResponse)
    assert async_res.choices[0].message.content == "fresh-async-fallback"
    assert async_res._hidden_params.get("cache_hit") is not True
    assert "cache_age" not in async_res._hidden_params


def test_python_literal_bytes_and_non_numeric_embedding_timestamp_behavior(
    controlled_clock: _ControlledClock,
    isolated_local_cache: Cache,
) -> None:
    # Valid UTF-8 Python literal bytes still decode cleanly and preserve timestamp
    isolated_local_cache.cache.set_cache(
        "literal-bytes-key",
        {"timestamp": controlled_clock.now, "response": b"{'answer': 'ok'}"},
    )
    decoded: Final = isolated_local_cache.get_cache(cache_key="literal-bytes-key")
    assert decoded == {"answer": "ok"}
    assert cached_entry_timestamp(decoded) == pytest.approx(controlled_clock.now)

    # Externally written per-input embedding with non-numeric string timestamp remains a valid entry without timestamp
    emb_payload: Final[dict[str, Any]] = {
        "embedding": [0.1, 0.2, 0.3],
        "index": 0,
        "object": "embedding",
        "model": "text-embedding-3-small",
        "prompt_tokens": 2,
        "prompt_tokens_details": None,
        "format_version": EMBEDDING_CACHE_FORMAT_VERSION,
        "litellm_model_prefix": None,
        "timestamp": "2025-01-01T00:00:00Z",
    }
    normalized: Final = _current_format_embedding_entry(emb_payload)
    assert normalized is not None
    assert "timestamp" not in normalized
