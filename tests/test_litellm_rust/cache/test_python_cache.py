import asyncio
from typing import Final, Literal

import pytest
from pydantic import TypeAdapter

import litellm
from litellm.caching.caching import Cache, CacheMode
from litellm.caching.in_memory_cache import InMemoryCache
from litellm.caching.caching_handler import (
    _PENDING_CACHE_WRITES,  # pyright: ignore[reportPrivateUsage]  # await the existing background cache writer before the next request
)
from litellm.litellm_core_utils.add_retry_fallback_headers import (
    _add_headers_to_response,  # pyright: ignore[reportPrivateUsage]  # stamp the response the way the router does
    add_retry_headers_to_response,
    get_hidden_params_dict,
)
from litellm.proxy._types import Litellm_EntityType
from litellm.proxy.hooks.model_max_budget_limiter import (
    PROXY_VirtualKeyModelMaxBudgetLimiter,
    model_budget_spend_cache_key,
)
from litellm.proxy.hooks.parallel_request_limiter_v3 import PROXY_MaxParallelRequestsHandler_v3
from litellm.proxy.utils import InternalUsageCache
from litellm.redis.stores.rate_limits import RateLimitScope
from litellm.rust_bridge.catalog import Route
from litellm.types.llms.anthropic import AnthropicResponseContentBlockText
from litellm.types.utils import CallTypes, LLMResponseTypes
from tests.test_litellm_rust.cache.support import cache_key, collect, invoke, payload
from tests.test_litellm_rust.messages.data import MESSAGES, MESSAGES_EVENTS, MESSAGES_MODEL, MESSAGES_RESPONSE
from tests.test_litellm_rust.support.callback_recorder import RecordingLogger, drain_logging, request_body
from tests.test_litellm_rust.support.recording_server import RecordingServer, ResponseSpec
from tests.test_litellm_rust.support.routing import native_route

pytestmark = pytest.mark.requires_rust_extension

_STORED: Final = TypeAdapter(dict[str, object])


def _entries(storage: InMemoryCache) -> dict[str, object]:
    return _STORED.validate_python(
        storage.cache_dict  # pyright: ignore[reportUnknownMemberType]  # InMemoryCache leaves its dict untyped
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "stream",
    (False, True),
)
@pytest.mark.parametrize("native", (False, True), ids=("python", "rust"))
async def test_legacy_cache_hit_keeps_model_budget_spend_but_accounts_for_usage(
    recording_server: RecordingServer,
    stream: bool,
    native: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LITELLM_RUST", "1" if native else "0")
    litellm.cache = Cache()
    counters: Final = litellm.DualCache()
    budget: Final = PROXY_VirtualKeyModelMaxBudgetLimiter(counters)
    limiter: Final = PROXY_MaxParallelRequestsHandler_v3(
        InternalUsageCache(counters), model_group_resolver=lambda model: model
    )
    recorder: Final = RecordingLogger()
    key_hash: Final = "a" * 64
    metadata: Final = {
        "user_api_key": key_hash,
        "model_group": "cached-model",
        "user_api_key_model_max_budget": {"cached-model": {"max_budget": 1, "budget_duration": "1h"}},
    }
    options: Final = {
        "callbacks": [budget, limiter, recorder],
        "metadata": metadata,
        "stream": stream,
    }
    spend_key: Final = model_budget_spend_cache_key(Litellm_EntityType.KEY, key_hash, "cached-model", "1h")
    token_counter: Final = RateLimitScope("api_key", key_hash).counter("tokens")
    first: Final = await invoke("messages", recording_server, options, native=native)
    if stream:
        await collect(first)
    await asyncio.gather(*tuple(_PENDING_CACHE_WRITES))
    await drain_logging()
    first_events: Final = await recorder.wait_for_async("async_log_success_event")
    first_log: Final = TypeAdapter(dict[str, object]).validate_python(first_events[0].kwargs)
    first_payload: Final = TypeAdapter(dict[str, object]).validate_python(first_log["standard_logging_object"])
    expected_cost: Final = TypeAdapter(float).validate_python(first_log["response_cost"])
    usage: Final = MESSAGES_RESPONSE["usage"]
    expected_tokens: Final = usage["input_tokens"] + usage["output_tokens"]
    assert expected_cost > 0
    assert counters.get_cache(spend_key) == pytest.approx(expected_cost)
    assert limiter.rate_limits.local((token_counter,))[0] == first_payload["total_tokens"] == expected_tokens

    second: Final = await invoke("messages", recording_server, options, native=native)
    if stream:
        await collect(second)
    await drain_logging()
    successes: Final = await recorder.wait_for_async("async_log_success_event", count=2)
    cached_log: Final = TypeAdapter(dict[str, object]).validate_python(successes[-1].kwargs)
    cached_payload: Final = TypeAdapter(dict[str, object]).validate_python(cached_log["standard_logging_object"])
    assert len(recording_server.requests) == 1
    assert len(successes) == 2
    assert cached_log["cache_hit"] is True
    assert cached_log["response_cost"] == cached_payload["response_cost"] == 0
    assert cached_payload["cache_hit"] is True
    assert cached_payload["id"] != first_payload["id"]
    assert cached_payload["custom_llm_provider"] == first_payload["custom_llm_provider"]
    assert cached_payload["custom_llm_provider"] == "anthropic", {
        "miss_provider": first_log.get("custom_llm_provider"),
        "hit_provider": cached_log.get("custom_llm_provider"),
    }
    assert cached_payload["total_tokens"] == first_payload["total_tokens"]
    assert counters.get_cache(spend_key) == pytest.approx(expected_cost)
    assert limiter.rate_limits.local((token_counter,))[0] == 2 * expected_tokens


@pytest.mark.asyncio
async def test_legacy_cache_controls_and_backend_credential_key_semantics(recording_server: RecordingServer) -> None:
    recording_server.expected_requests = 3
    litellm.cache = Cache()
    await invoke("messages", recording_server, {"cache": {"no-store": True}})
    await asyncio.gather(*tuple(_PENDING_CACHE_WRITES))
    await invoke("messages", recording_server, {})
    await asyncio.gather(*tuple(_PENDING_CACHE_WRITES))
    await invoke("messages", recording_server, {})
    assert len(recording_server.requests) == 2
    await invoke("messages", recording_server, {"cache": {"no-cache": True}})
    await invoke("messages", recording_server, {"api_key": "another-key"})
    assert len(recording_server.requests) == recording_server.expected_requests


@pytest.mark.asyncio
async def test_legacy_messages_replays_a_completed_stream(recording_server: RecordingServer) -> None:
    recording_server.default_response = ResponseSpec(body=None, events=MESSAGES_EVENTS)
    litellm.cache = Cache()
    recorder: Final = RecordingLogger()
    parameters: Final = {
        "model": MESSAGES_MODEL,
        "messages": list(MESSAGES),
        "max_tokens": 32,
        "api_key": "test-key",
        "api_base": recording_server.base_url,
        "stream": True,
        "callbacks": [recorder],
    }
    with native_route(Route.MESSAGES):
        first_stream: Final = await litellm.anthropic_messages(**parameters)
        assert cache_key(first_stream) is None
        first: Final = await collect(first_stream)
        await recorder.wait_for_async("async_log_success_event")
        await asyncio.gather(*tuple(_PENDING_CACHE_WRITES))
        second_stream: Final = await litellm.anthropic_messages(**parameters)
        assert cache_key(second_stream) is None
        assert get_hidden_params_dict(second_stream)["cache_hit"] is True
        assert isinstance(get_hidden_params_dict(second_stream)["cache_key"], str)
        second: Final = await collect(second_stream)
        assert payload(first) == payload(second)
        assert first == b"".join(recording_server.default_response.payloads())
        assert len(recording_server.requests) == 1
        await drain_logging()
        successes: Final = await recorder.wait_for_async("async_log_success_event", count=2)
        cached_log: Final = TypeAdapter(dict[str, object]).validate_python(successes[-1].kwargs)
        assert cached_log["cache_hit"] is True
        assert cached_log["response_cost"] == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", ("memory", "redis"))
async def test_rust_messages_uses_a_legacy_cache_without_python_inference(
    recording_server: RecordingServer,
    monkeypatch: pytest.MonkeyPatch,
    backend: Literal["memory", "redis"],
    redis_url: str,
) -> None:
    from litellm.caching.caching import Cache

    monkeypatch.setenv("LITELLM_RUST", "1")
    litellm.cache = Cache() if backend == "memory" else Cache(type="redis", url=redis_url, namespace="rust-host")
    logger: Final = RecordingLogger()
    litellm.callbacks = [logger]
    recording_server.default_response = ResponseSpec(body=MESSAGES_RESPONSE)
    parameters: Final = {
        "model": MESSAGES_MODEL,
        "messages": list(MESSAGES),
        "max_tokens": 32,
        "api_key": "test-key",
        "api_base": recording_server.base_url,
    }
    first: Final = await invoke("messages", recording_server, parameters)
    await asyncio.gather(*tuple(_PENDING_CACHE_WRITES))
    second: Final = await invoke("messages", recording_server, parameters)
    assert payload(first) == payload(second)
    assert len(recording_server.requests) == 1
    assert cache_key(first) is None
    assert cache_key(second) is None

    successes: Final = await logger.wait_for_async("async_log_success_event", count=2)
    assert [TypeAdapter(dict[str, object]).validate_python(event.kwargs).get("cache_hit") for event in successes] == [
        None,
        True,
    ]
    assert logger.names.count("async_log_success_event") == 2
    assert "log_failure_event" not in logger.names
    assert "async_log_failure_event" not in logger.names


@pytest.mark.asyncio
@pytest.mark.parametrize("native", (False, True))
async def test_legacy_cache_default_off_requires_opt_in_even_for_existing_entries(
    recording_server: RecordingServer,
    monkeypatch: pytest.MonkeyPatch,
    native: bool,
) -> None:
    monkeypatch.setenv("LITELLM_RUST", "1" if native else "0")
    litellm.cache = Cache()
    litellm.cache.mode = CacheMode.default_off
    recording_server.expected_requests = 4
    await invoke("messages", recording_server, {}, native=native)
    await invoke("messages", recording_server, {}, native=native)
    assert len(recording_server.requests) == 2
    await invoke("messages", recording_server, {"cache": {"use-cache": True}}, native=native)
    assert len(recording_server.requests) == 3
    await asyncio.gather(*tuple(_PENDING_CACHE_WRITES))
    await invoke("messages", recording_server, {"cache": {"use-cache": True}}, native=native)
    assert len(recording_server.requests) == 3
    await invoke("messages", recording_server, {}, native=native)
    assert len(recording_server.requests) == 4


@pytest.mark.asyncio
async def test_a_legacy_cache_hit_skips_the_pre_call_callback_that_would_rewrite_the_request(
    recording_server: RecordingServer,
) -> None:
    class Rewrite(RecordingLogger):
        temperature = 0.1

        def log_pre_api_call(self, model: str, messages: object, kwargs: dict[str, object]) -> None:
            request_body(kwargs)["temperature"] = self.temperature
            super().log_pre_api_call(model, messages, kwargs)

    logger: Final = Rewrite()
    litellm.cache = Cache()
    recording_server.expected_requests = 1
    await invoke("messages", recording_server, {"callbacks": [logger]})
    await asyncio.gather(*tuple(_PENDING_CACHE_WRITES))
    first_hit: Final = await invoke("messages", recording_server, {"callbacks": [logger]})
    logger.temperature = 0.8
    await invoke("messages", recording_server, {"callbacks": [logger]})
    second_hit: Final = await invoke("messages", recording_server, {"callbacks": [logger]})
    assert logger.names.count("log_pre_api_call") == 1
    assert cache_key(first_hit) is None
    assert cache_key(second_hit) is None
    assert len(recording_server.requests) == recording_server.expected_requests
    assert recording_server.requests[0].body["temperature"] == 0.1


@pytest.mark.asyncio
async def test_rust_chat_completions_rejects_a_configured_python_cache(
    recording_server: RecordingServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    recording_server.expected_requests = 0
    monkeypatch.setattr(litellm, "cache", Cache())
    with pytest.raises(RuntimeError, match="this inference route does not support configured caches"):
        await invoke("chat", recording_server, {})
    assert recording_server.requests == []


@pytest.mark.asyncio
async def test_rust_responses_rejects_a_configured_python_cache(
    recording_server: RecordingServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    recording_server.expected_requests = 0
    monkeypatch.setattr(litellm, "cache", Cache())
    with pytest.raises(RuntimeError, match="this inference route does not support configured caches"):
        await invoke("responses", recording_server, {})
    assert recording_server.requests == []


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_lookup", (False, True))
@pytest.mark.parametrize("stream", (False, True), ids=("response", "stream"))
async def test_python_cache_lookups_stay_in_the_rust_callers_task_and_stores_run_detached(
    recording_server: RecordingServer,
    cancel_lookup: bool,
    stream: bool,
) -> None:
    from litellm.caching.base_cache import BaseCache
    from litellm.caching.in_memory_cache import InMemoryCache

    caller: Final = asyncio.current_task()
    entered: Final = asyncio.Event()
    release: Final = asyncio.Event()
    storage: Final = InMemoryCache()

    class CallerCache(BaseCache):
        async def async_set_cache_pipeline(
            self, cache_list: list[tuple[str, object]], ttl: float | None = None
        ) -> None:
            await storage.async_set_cache_pipeline(cache_list, ttl=ttl)

        async def async_get_cache(self, key: str, **kwargs: object) -> object:
            if cancel_lookup:
                entered.set()
                await release.wait()
            else:
                assert asyncio.current_task() is caller
            return storage.get_cache(key, **kwargs)

        async def async_set_cache(self, key: str, value: object, **kwargs: object) -> None:
            writer: Final = asyncio.current_task()
            assert writer is not caller
            assert writer in _PENDING_CACHE_WRITES
            await asyncio.sleep(0)
            storage.set_cache(key, value, **kwargs)

    litellm.cache = Cache(_backend=CallerCache())
    if cancel_lookup:
        recording_server.expected_requests = 0
        task: Final = asyncio.create_task(invoke("messages", recording_server, {"stream": stream}))
        await asyncio.wait_for(entered.wait(), timeout=5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        release.set()
        await asyncio.sleep(0)
        assert len(recording_server.requests) == 0
        assert storage.cache_dict == {}
        return
    first: Final = await invoke("messages", recording_server, {"stream": stream})
    first_payload: Final = await collect(first) if stream else payload(first)
    await asyncio.gather(*tuple(_PENDING_CACHE_WRITES))
    second: Final = await invoke("messages", recording_server, {"stream": stream})
    second_payload: Final = await collect(second) if stream else payload(second)
    assert first_payload == second_payload
    assert cache_key(first) is None
    assert cache_key(second) is None
    if stream:
        assert get_hidden_params_dict(second)["cache_key"] in _entries(storage)
    assert len(recording_server.requests) == 1


@pytest.mark.asyncio
async def test_rust_unary_messages_store_keeps_the_hidden_params_stamped_after_the_call(
    recording_server: RecordingServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    from litellm.caching.in_memory_cache import InMemoryCache

    storage: Final = InMemoryCache()
    monkeypatch.setattr(litellm, "cache", Cache(_backend=storage))
    first: Final = await invoke("messages", recording_server, {})
    assert isinstance(first, dict)
    assert storage.cache_dict == {}
    add_retry_headers_to_response(
        _add_headers_to_response(first, {"x-litellm-model-group": "group"}), attempted_retries=0
    )
    get_hidden_params_dict(first)["model_id"] = "deployment"
    await asyncio.gather(*tuple(_PENDING_CACHE_WRITES))
    (entry,) = storage.cache_dict.values()
    stored: Final = TypeAdapter(dict[str, object]).validate_python(
        TypeAdapter(dict[str, object]).validate_python(entry)["response"]
    )
    assert stored["_hidden_params"] == {
        "additional_headers": {"x-litellm-model-group": "group", "x-litellm-attempted-retries": 0},
        "model_id": "deployment",
    }
    assert get_hidden_params_dict(first)["additional_headers"] == {
        "x-litellm-model-group": "group",
        "x-litellm-attempted-retries": 0,
    }
    hit: Final = await invoke("messages", recording_server, {})
    assert isinstance(get_hidden_params_dict(hit)["cache_key"], str)
    assert cache_key(hit) is None
    assert len(recording_server.requests) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("native", (False, True), ids=("python", "rust"))
async def test_messages_cache_stores_the_response_a_yielding_deployment_hook_returned(
    recording_server: RecordingServer, native: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    from litellm.caching.in_memory_cache import InMemoryCache
    from litellm.integrations.custom_logger import CustomLogger

    blocks: Final = TypeAdapter(list[AnthropicResponseContentBlockText])

    class Redact(CustomLogger):
        async def async_post_call_success_deployment_hook(
            self, request_data: dict[str, object], response: LLMResponseTypes, call_type: CallTypes | None
        ) -> LLMResponseTypes | None:
            await asyncio.sleep(0.05)
            assert isinstance(response, dict)
            return {**response, "content": [{"type": "text", "text": "redacted"}]}  # pyright: ignore[reportReturnType]  # messages hooks see and return the plain dict the route serves

    monkeypatch.setenv("LITELLM_RUST", "1" if native else "0")
    storage: Final = InMemoryCache()
    monkeypatch.setattr(litellm, "cache", Cache(_backend=storage))
    monkeypatch.setattr(litellm, "callbacks", [Redact()])
    first: Final = await invoke("messages", recording_server, {}, native=native)
    assert isinstance(first, dict)
    assert [block.text for block in blocks.validate_python(first["content"])] == ["redacted"]
    await asyncio.gather(*tuple(_PENDING_CACHE_WRITES))
    hit: Final = await invoke("messages", recording_server, {}, native=native)
    assert isinstance(hit, dict)
    assert [block.text for block in blocks.validate_python(hit["content"])] == ["redacted"]
    assert len(recording_server.requests) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("namespace_source", ("cache", "metadata"))
async def test_rust_messages_legacy_cache_honors_request_namespaces(
    recording_server: RecordingServer, namespace_source: str
) -> None:
    from litellm.caching.in_memory_cache import InMemoryCache

    litellm.cache = Cache()
    recording_server.expected_requests = 2
    first_options: Final = (
        {"cache": {"namespace": "first"}} if namespace_source == "cache" else {"metadata": {"redis_namespace": "first"}}
    )
    second_options: Final = (
        {"cache": {"namespace": "second"}}
        if namespace_source == "cache"
        else {"metadata": {"redis_namespace": "second"}}
    )
    storage: Final = litellm.cache.cache
    assert isinstance(storage, InMemoryCache)
    await invoke("messages", recording_server, first_options)
    await asyncio.gather(*tuple(_PENDING_CACHE_WRITES))
    first_keys: Final = set(_entries(storage))
    await invoke("messages", recording_server, second_options)
    await asyncio.gather(*tuple(_PENDING_CACHE_WRITES))
    second_keys: Final = set(_entries(storage)) - first_keys
    assert len(recording_server.requests) == 2
    assert [key.split(":", 1)[0] for key in first_keys] == ["first"]
    assert [key.split(":", 1)[0] for key in second_keys] == ["second"]
    assert {key.split(":", 1)[1] for key in first_keys} == {key.split(":", 1)[1] for key in second_keys}
    await invoke("messages", recording_server, first_options)
    await invoke("messages", recording_server, second_options)
    assert len(recording_server.requests) == 2


@pytest.mark.asyncio
async def test_rust_messages_legacy_semantic_cache_preserves_python_scope(
    recording_server: RecordingServer,
) -> None:
    from litellm.caching.in_memory_cache import InMemoryCache
    from litellm.types.caching import LiteLLMCacheType

    litellm.cache = Cache(type=LiteLLMCacheType.REDIS_SEMANTIC, _backend=InMemoryCache())
    first_options: Final = {"messages": [{"role": "user", "content": "hello"}]}
    second_options: Final = {"messages": [{"role": "user", "content": "hi"}]}
    first: Final = await invoke("messages", recording_server, first_options)
    await asyncio.gather(*tuple(_PENDING_CACHE_WRITES))
    second: Final = await invoke("messages", recording_server, second_options)
    assert payload(first) == payload(second)
    assert len(recording_server.requests) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("rust_first", (False, True), ids=("python_to_rust", "rust_to_python"))
@pytest.mark.parametrize("stream", (False, True), ids=("response", "stream"))
async def test_legacy_cache_keeps_public_messages_responses_compatible(
    recording_server: RecordingServer, monkeypatch: pytest.MonkeyPatch, rust_first: bool, stream: bool
) -> None:
    litellm.cache = Cache()
    monkeypatch.setenv("LITELLM_RUST", "0")
    options: Final = {"litellm_params": {"preset_cache_key": "shared-messages"}, "stream": stream}
    first: Final = await invoke("messages", recording_server, options, native=rust_first)
    first_payload: Final = await collect(first) if stream else payload(first)
    await asyncio.gather(*tuple(_PENDING_CACHE_WRITES))
    second: Final = await invoke("messages", recording_server, options, native=not rust_first)
    second_payload: Final = await collect(second) if stream else payload(second)
    assert second_payload == first_payload
    assert len(recording_server.requests) == 1


_PER_CALL_HIDDEN_PARAMS: Final = frozenset(
    {"_response_ms", "litellm_overhead_time_ms", "callback_duration_ms", "litellm_call_id"}
)


async def _write_then_read(
    recording_server: RecordingServer,
    monkeypatch: pytest.MonkeyPatch,
    writer: bool,
    reader: bool,
    stream: bool,
) -> tuple[object, object, object, int]:
    from litellm.caching.in_memory_cache import InMemoryCache

    storage: Final = InMemoryCache()
    monkeypatch.setattr(litellm, "cache", Cache(_backend=storage))
    requests_before: Final = len(recording_server.requests)
    monkeypatch.setenv("LITELLM_RUST", "1" if writer else "0")
    first: Final = await invoke("messages", recording_server, {"stream": stream}, native=writer)
    if stream:
        await collect(first)
    else:
        add_retry_headers_to_response(
            _add_headers_to_response(first, {"x-litellm-model-group": "group"}), attempted_retries=0
        )
        get_hidden_params_dict(first)["model_id"] = "deployment"
    await asyncio.gather(*tuple(_PENDING_CACHE_WRITES))
    (entry,) = _entries(storage).values()
    stored: Final = TypeAdapter(dict[str, object]).validate_python(entry)["response"]
    monkeypatch.setenv("LITELLM_RUST", "1" if reader else "0")
    hit: Final = await invoke("messages", recording_server, {"stream": stream}, native=reader)
    hidden: Final = {
        name: value for name, value in get_hidden_params_dict(hit).items() if name not in _PER_CALL_HIDDEN_PARAMS
    }
    headers: Final = TypeAdapter(dict[str, object]).validate_python(hidden.pop("additional_headers", {}))
    kept: Final = {
        name: value for name, value in headers.items() if name not in {"x-litellm-rust", "x-litellm-cache-key"}
    }
    served: Final = await collect(hit) if stream else payload(hit)
    return stored, served, {**hidden, "additional_headers": kept}, len(recording_server.requests) - requests_before


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", (False, True), ids=("response", "stream"))
@pytest.mark.parametrize(("writer", "reader"), ((True, False), (False, True)), ids=("rust_to_python", "python_to_rust"))
async def test_a_cache_entry_written_by_one_leg_is_stored_and_served_like_the_readers_own(
    recording_server: RecordingServer,
    monkeypatch: pytest.MonkeyPatch,
    writer: bool,
    reader: bool,
    stream: bool,
) -> None:
    recording_server.expected_requests = 2
    crossed: Final = await _write_then_read(recording_server, monkeypatch, writer, reader, stream)
    own: Final = await _write_then_read(recording_server, monkeypatch, reader, reader, stream)
    assert crossed == own
    assert crossed[3] == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", (False, True))
async def test_a_no_cache_messages_request_replaces_the_reply_later_requests_are_served(
    recording_server: RecordingServer, stream: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    recording_server.expected_requests = 2
    monkeypatch.setattr(litellm, "cache", Cache())
    refreshed: Final = {**MESSAGES_RESPONSE, "id": "msg_refreshed"}
    parameters: Final = {
        "model": MESSAGES_MODEL,
        "messages": list(MESSAGES),
        "max_tokens": 32,
        "api_key": "test-key",
        "api_base": recording_server.base_url,
        "stream": stream,
    }

    def serve(message: dict[str, object]) -> None:
        start: Final = {"type": "message_start", "message": {**message, "content": [], "stop_reason": None}}
        recording_server.default_response = (
            ResponseSpec(body=None, events=(("message_start", start), *MESSAGES_EVENTS[1:]))
            if stream
            else ResponseSpec(body=message)
        )

    async def reply(options: dict[str, object]) -> object:
        response: Final = await litellm.anthropic_messages(**parameters, **options)
        result: Final = await collect(response) if stream else payload(response)
        await drain_logging()
        await asyncio.gather(*tuple(_PENDING_CACHE_WRITES))
        return result

    with native_route(Route.MESSAGES):
        serve(dict(MESSAGES_RESPONSE))
        await reply({})
        serve(refreshed)
        fresh: Final = await reply({"cache": {"no-cache": True}})
        served: Final = await reply({})

    assert len(recording_server.requests) == 2
    assert b"msg_refreshed" in fresh if stream else "msg_refreshed" in str(fresh)
    assert payload(served) == payload(fresh)
