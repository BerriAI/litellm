import time
import traceback
from litellm._uuid import uuid

from dotenv import load_dotenv

load_dotenv()
import asyncio
import contextlib
import copy
import hashlib
import threading
import random

import pytest
from pydantic import TypeAdapter

import litellm
from litellm import aembedding, completion, embedding, aresponses, responses, text_completion
from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
from litellm.caching.caching import Cache
from litellm.integrations.custom_guardrail import CustomGuardrail
from litellm.exceptions import MidStreamFallbackError
from litellm.responses.streaming_iterator import CachedResponsesAPIStreamingIterator, drain_logging_tasks

from unittest.mock import AsyncMock, patch, MagicMock
from litellm.caching.caching_handler import (
    LLMCachingHandler,
    CachingHandlerResponse,
    _is_chat_completion_cached_dict,
    _should_defer_streaming_cache_hit_callbacks,
)
from litellm.caching import DualCache, InMemoryCache
from litellm.caching.in_memory_cache import content_size_kb
from litellm.caching.caching import LiteLLMCacheType
from litellm.types.caching import CACHED_STREAM_EVENTS_KEY
from litellm.types.utils import CallTypes
from litellm.types.rerank import RerankResponse
from litellm.types.utils import (
    Delta,
    ModelResponse,
    ModelResponseStream,
    StreamingChoices,
    EmbeddingResponse,
    TextCompletionResponse,
    TranscriptionResponse,
    Embedding,
)
from litellm.types.llms.openai import ResponsesAPIResponse
from collections import Counter, OrderedDict, UserDict
from collections.abc import Awaitable, Callable, Iterator, Mapping, Sequence
from itertools import chain
from datetime import timedelta, datetime
from typing import Final, cast
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLogging
from litellm.litellm_core_utils.streaming_handler import CustomStreamWrapper
from litellm._logging import verbose_logger
from litellm.proxy.utils import model_dump_with_preserved_fields
import logging
import json
import httpx
import respx
from fastapi.testclient import TestClient
from contextlib import nullcontext
from litellm._internal_context import current_service_target, in_post_response_phase, internal_sub_call
from litellm.caching.caching_handler import _PENDING_CACHE_WRITES
from litellm import CustomLLM
from litellm.integrations.custom_logger import CustomLogger
from litellm.types.caching import EMBEDDING_CACHE_FORMAT_VERSION
from litellm.types.utils import ChatCompletionTokenLogprob, Choices, Message, PromptTokensDetailsWrapper, RebuiltStreamLogprobs
from litellm.utils import token_counter
from types import MappingProxyType
from litellm.litellm_core_utils.hidden_params import served_from_cache
from litellm.caching.llm_caching_handler import LLMClientCache
from litellm.llms.anthropic.messages.native.handler import anthropic_messages as python_anthropic_messages
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, HTTPHandler


def setup_cache():
    # Set up the cache
    cache = Cache(type=LiteLLMCacheType.LOCAL)
    litellm.cache = cache
    return cache


@pytest.mark.parametrize(
    ("call", "request_kwargs"),
    [
        (
            completion,
            {"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "hi"}], "mock_response": "x"},
        ),
        (embedding, {"model": "text-embedding-3-small", "input": ["hi"], "mock_response": [0.1, 0.2]}),
        (litellm.text_completion, {"model": "gpt-3.5-turbo-instruct", "prompt": "hi", "mock_response": "x"}),
    ],
)
def test_sync_cache_hits_reach_sync_custom_logger(
    monkeypatch: pytest.MonkeyPatch, call: Callable[..., object], request_kwargs: dict[str, object]
) -> None:
    from litellm.integrations.custom_logger import CustomLogger

    logged_cache_hits: Final[list[object]] = []
    all_logged: Final = threading.Event()

    class SyncRecorder(CustomLogger):
        def log_success_event(
            self, kwargs: dict[str, object], response_obj: object, start_time: object, end_time: object
        ) -> None:
            logged_cache_hits.append(kwargs.get("cache_hit"))
            if len(logged_cache_hits) == 3:
                all_logged.set()

    monkeypatch.setattr(litellm, "success_callback", [])
    monkeypatch.setattr(litellm, "_async_success_callback", [])
    monkeypatch.setattr(litellm, "input_callback", [])
    monkeypatch.setattr(litellm, "callbacks", [SyncRecorder()])
    monkeypatch.setattr(litellm, "cache", Cache(type=LiteLLMCacheType.LOCAL))

    for _ in range(3):
        call(**request_kwargs)

    assert all_logged.wait(timeout=10)
    assert Counter(logged_cache_hits) == Counter({None: 1, True: 2}), logged_cache_hits


@pytest.fixture
def copilot_response_cache(monkeypatch: pytest.MonkeyPatch) -> Cache:
    cache: Final = Cache(type=LiteLLMCacheType.LOCAL)
    monkeypatch.setattr(litellm, "cache", cache)
    return cache


class _CopilotCacheAsyncTransport(httpx.AsyncBaseTransport):
    def __init__(self, responder: Callable[[httpx.Request], httpx.Response]) -> None:
        self._responder = responder

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        return self._responder(request)


def _copilot_cache_responder(requests: list[httpx.Request]) -> Callable[[httpx.Request], httpx.Response]:
    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.path == "/beta/copilot/conversations":
            return httpx.Response(status_code=201, json={"id": "cache-conversation"}, request=request)
        if request.url.path.endswith("/chat"):
            return httpx.Response(
                status_code=200,
                json={"messages": [{"text": "cache reply"}]},
                request=request,
            )
        return httpx.Response(status_code=404, json={}, request=request)

    return respond


def _sync_copilot_cache_client(
    requests: list[httpx.Request],
) -> HTTPHandler:
    return HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(_copilot_cache_responder(requests))))


def _async_copilot_cache_client(
    requests: list[httpx.Request],
) -> AsyncHTTPHandler:
    return AsyncHTTPHandler(transport=_CopilotCacheAsyncTransport(_copilot_cache_responder(requests)))


def _assert_copilot_cache_empty(cache: Cache) -> None:
    cache_backend: Final = cache.cache
    assert isinstance(cache_backend, InMemoryCache)
    cache_contents: Final[Mapping[str, object]] = cast(  # cast-ok: in-memory cache exposes an untyped mapping
        Mapping[str, object],
        cache_backend.cache_dict,
    )
    assert cache_contents == {}


def _sync_copilot_cache_call(client: HTTPHandler, stream: bool) -> None:
    response: Final = litellm.completion(
        model="microsoft_365_copilot/chat",
        messages=[{"role": "user", "content": "cache isolation prompt"}],
        api_key="delegated-cache-token",
        client=client,
        stream=stream,
        caching=True,
    )
    if stream:
        assert isinstance(response, CustomStreamWrapper)
        tuple(response)


async def _async_copilot_cache_call(client: AsyncHTTPHandler, stream: bool) -> None:
    response: Final = await litellm.acompletion(
        model="microsoft_365_copilot/chat",
        messages=[{"role": "user", "content": "cache isolation prompt"}],
        api_key="delegated-cache-token",
        client=client,
        stream=stream,
        caching=True,
    )
    if stream:
        assert isinstance(response, CustomStreamWrapper)
        tuple([chunk async for chunk in response])


@pytest.mark.parametrize("stream", [False, True])
def test_sync_copilot_requests_bypass_response_cache(copilot_response_cache: Cache, stream: bool) -> None:
    requests: Final[list[httpx.Request]] = []
    client: Final = _sync_copilot_cache_client(requests)
    for _ in range(2):
        _sync_copilot_cache_call(client=client, stream=stream)

    graph_chat_requests: Final = tuple(request for request in requests if request.url.path.endswith("/chat"))
    assert len(graph_chat_requests) == 2
    _assert_copilot_cache_empty(copilot_response_cache)


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_async_copilot_requests_bypass_response_cache(copilot_response_cache: Cache, stream: bool) -> None:
    requests: Final[list[httpx.Request]] = []
    client: Final = _async_copilot_cache_client(requests)
    async with client.client:
        for _ in range(2):
            await _async_copilot_cache_call(client=client, stream=stream)
        await asyncio.gather(*_PENDING_CACHE_WRITES)

    graph_chat_requests: Final = tuple(request for request in requests if request.url.path.endswith("/chat"))
    assert len(graph_chat_requests) == 2
    _assert_copilot_cache_empty(copilot_response_cache)


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_databricks_agent_replies_are_never_served_from_the_response_cache(
    copilot_response_cache: Cache, stream: bool
) -> None:
    workspace: Final = "https://adb-cache.azuredatabricks.net"
    replies: Final = iter(("first agent answer", "second agent answer"))
    requests: Final[list[httpx.Request]] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        text: Final = next(replies)
        if json.loads(request.content).get("stream"):
            frame: Final = {"type": "response.output_text.delta", "item_id": "m", "delta": text}
            return httpx.Response(200, content=f"data: {json.dumps(frame)}\n\n".encode(), request=request)
        message: Final = {"type": "message", "id": "m", "content": [{"type": "output_text", "text": text}]}
        return httpx.Response(200, json={"output": [message]}, request=request)

    async def answer() -> str:
        response: Final = await litellm.acompletion(
            model="databricks_agent/support-agent",
            messages=[{"role": "user", "content": "same question"}],
            api_base=workspace,
            api_key="dbx-pat",
            client=client,
            stream=stream,
            caching=True,
        )
        if isinstance(response, CustomStreamWrapper):
            return "".join([chunk.choices[0].delta.content or "" async for chunk in response])
        return cast(str, response.choices[0].message.content)  # cast-ok: a ModelResponse's message content

    client: Final = AsyncHTTPHandler(transport=_CopilotCacheAsyncTransport(respond))
    async with client.client:
        first: Final = await answer()
        await asyncio.gather(*_PENDING_CACHE_WRITES)
        second: Final = await answer()
        await asyncio.gather(*_PENDING_CACHE_WRITES)

    assert (first, second) == ("first agent answer", "second agent answer")
    assert len(requests) == 2
    _assert_copilot_cache_empty(copilot_response_cache)


@pytest.mark.asyncio
async def test_existing_provider_response_cache_still_hits(copilot_response_cache: Cache) -> None:
    messages: Final = [{"role": "user", "content": "cached provider control"}]
    first: Final = await litellm.acompletion(
        model="gpt-4o",
        messages=messages,
        mock_response="first cached response",
        caching=True,
    )
    await asyncio.gather(*_PENDING_CACHE_WRITES)

    second: Final = await litellm.acompletion(
        model="gpt-4o",
        messages=messages,
        mock_response="second response should not be used",
        caching=True,
    )

    assert isinstance(first, ModelResponse)
    assert isinstance(second, ModelResponse)
    hidden_params_value: Final[object] = cast(  # cast-ok: validate the response's dynamic metadata
        object,
        second.hidden_params,
    )
    hidden_params: Final[Mapping[str, object]] = TypeAdapter(Mapping[str, object]).validate_python(hidden_params_value)
    assert second.choices[0].message.content == first.choices[0].message.content
    assert hidden_params.get("cache_hit") is True


@pytest.mark.asyncio
async def test_cache_hit_logs_the_vertex_location_the_deployment_is_configured_with(
    monkeypatch: pytest.MonkeyPatch, copilot_response_cache: Cache
) -> None:
    from litellm.integrations.custom_logger import CustomLogger

    logged_locations: Final[list[tuple[object, object]]] = []
    both_logged: Final = asyncio.Event()

    class LocationRecorder(CustomLogger):
        async def async_log_success_event(
            self, kwargs: dict[str, object], response_obj: object, start_time: object, end_time: object
        ) -> None:
            payload: Final = TypeAdapter(Mapping[str, object]).validate_python(kwargs["standard_logging_object"])
            breakdown: Final = TypeAdapter(Mapping[str, object]).validate_python(payload["cost_breakdown"])
            logged_locations.append((payload["cache_hit"], breakdown.get("vertex_location")))
            if len(logged_locations) == 2:
                both_logged.set()

    monkeypatch.delenv("VERTEXAI_LOCATION", raising=False)
    monkeypatch.delenv("VERTEX_LOCATION", raising=False)
    monkeypatch.setattr(litellm, "vertex_location", None)
    monkeypatch.setattr(litellm, "success_callback", [])
    monkeypatch.setattr(litellm, "_async_success_callback", [])
    monkeypatch.setattr(litellm, "input_callback", [])
    monkeypatch.setattr(litellm, "callbacks", [LocationRecorder()])

    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "global-gemini",
                "litellm_params": {
                    "model": "vertex_ai/gemini-2.5-flash",
                    "vertex_location": "global",
                    "mock_response": "ok",
                },
            }
        ]
    )
    for _ in range(2):
        request: Final[dict[str, object]] = {
            "model": "global-gemini",
            "messages": [{"role": "user", "content": "cache hit location"}],
            "caching": True,
            "litellm_call_id": str(uuid.uuid4()),
        }
        logging_obj, _ = litellm.utils.function_setup(
            original_function="acompletion", rules_obj=litellm.utils.Rules(), start_time=datetime(2026, 1, 1), **request
        )
        await router.acompletion(**request, litellm_logging_obj=logging_obj)
        await asyncio.gather(*_PENDING_CACHE_WRITES)

    await asyncio.wait_for(both_logged.wait(), timeout=10)
    assert sorted(logged_locations, key=str) == [(None, "global"), (True, "global")], logged_locations


@pytest.mark.asyncio
async def test_cache_hit_reports_zero_response_cost(copilot_response_cache: Cache) -> None:
    messages: Final = [{"role": "user", "content": "cache cost repro"}]
    first: Final = await litellm.acompletion(
        model="gpt-4o-mini", messages=messages, mock_response="hi there " * 50, caching=True
    )
    await asyncio.gather(*_PENDING_CACHE_WRITES)
    second: Final = await litellm.acompletion(
        model="gpt-4o-mini", messages=messages, mock_response="hi there " * 50, caching=True
    )

    assert first._hidden_params["response_cost"] > 0
    assert second._hidden_params["cache_hit"] is True
    assert second._hidden_params["response_cost"] == 0


@pytest.mark.asyncio
async def test_async_cache_hits_never_use_up_a_deployment_tpm_limit(copilot_response_cache: Cache) -> None:
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "tpm-limited",
                "litellm_params": {
                    "model": "openai/gpt-4o-mini",
                    "api_key": "sk-test",
                    "mock_response": "cached answer",
                    "tpm": 100,
                },
            }
        ],
        routing_strategy="usage-based-routing-v2",
        num_retries=0,
    )
    messages: Final = [{"role": "user", "content": "tpm limit and cache hits"}]

    async def call_and_settle() -> litellm.ModelResponse:
        response: Final = await router.acompletion(model="tpm-limited", messages=messages, caching=True)
        await asyncio.gather(*_PENDING_CACHE_WRITES)
        await asyncio.wait_for(GLOBAL_LOGGING_WORKER.flush(), timeout=10)
        return response

    first: Final = await call_and_settle()
    hits: Final = [await call_and_settle() for _ in range(8)]

    assert first.usage.total_tokens * len(hits) > 100
    assert all(hit._hidden_params["cache_hit"] is True for hit in hits)


def _logging_obj_left_with_a_cache_hit(messages: list[dict[str, str]]) -> LiteLLMLogging:
    logging_obj: Final = LiteLLMLogging(
        litellm_call_id=str(uuid.uuid4()),
        call_type=CallTypes.acompletion.value,
        model="gpt-4o-mini",
        messages=messages,
        function_id=str(uuid.uuid4()),
        stream=False,
        start_time=datetime.now(),
    )
    logging_obj.caching_details = {"cache_hit": True, "cache_duration_ms": 1.0}
    return logging_obj


@pytest.mark.asyncio
async def test_async_cache_miss_clears_the_hit_an_earlier_lookup_left_on_the_call(
    copilot_response_cache: Cache,
) -> None:
    messages: Final = [{"role": "user", "content": f"never cached {uuid.uuid4()}"}]
    logging_obj: Final = _logging_obj_left_with_a_cache_hit(messages)
    handler: Final = LLMCachingHandler(
        original_function=litellm.acompletion, request_kwargs={}, start_time=datetime.now()
    )

    response: Final = await handler.async_get_cache(
        model="gpt-4o-mini",
        original_function=litellm.acompletion,
        logging_obj=logging_obj,
        start_time=datetime.now(),
        call_type=CallTypes.acompletion.value,
        kwargs={"model": "gpt-4o-mini", "messages": messages, "caching": True},
    )

    assert response is not None and response.cached_result is None
    assert logging_obj.caching_details is None


def test_sync_cache_miss_clears_the_hit_an_earlier_lookup_left_on_the_call(copilot_response_cache: Cache) -> None:
    messages: Final = [{"role": "user", "content": f"never cached {uuid.uuid4()}"}]
    logging_obj: Final = _logging_obj_left_with_a_cache_hit(messages)
    handler: Final = LLMCachingHandler(original_function=completion, request_kwargs={}, start_time=datetime.now())

    response: Final = handler.sync_get_cache(
        model="gpt-4o-mini",
        original_function=completion,
        logging_obj=logging_obj,
        start_time=datetime.now(),
        call_type=CallTypes.completion.value,
        kwargs={"model": "gpt-4o-mini", "messages": messages, "caching": True},
    )

    assert response.cached_result is None
    assert logging_obj.caching_details is None


chat_completion_response = litellm.ModelResponse(
    id=str(uuid.uuid4()),
    choices=[litellm.Choices(message=litellm.Message(role="assistant", content="Hello, how can I help you today?"))],
)

text_completion_response = litellm.TextCompletionResponse(
    id=str(uuid.uuid4()),
    choices=[litellm.utils.TextChoices(text="Hello, how can I help you today?")],
)


@pytest.mark.asyncio
@pytest.mark.parametrize("response", [chat_completion_response, text_completion_response])
async def test_async_set_get_cache(response):
    litellm.set_verbose = True
    setup_cache()
    verbose_logger.setLevel(logging.DEBUG)
    caching_handler = LLMCachingHandler(original_function=completion, request_kwargs={}, start_time=datetime.now())

    messages = [{"role": "user", "content": f"Unique message {datetime.now()}"}]

    logging_obj = LiteLLMLogging(
        litellm_call_id=str(datetime.now()),
        call_type=CallTypes.completion.value,
        model="gpt-3.5-turbo",
        messages=messages,
        function_id=str(uuid.uuid4()),
        stream=False,
        start_time=datetime.now(),
    )

    result = response
    print("result", result)

    original_function = litellm.acompletion if isinstance(response, litellm.ModelResponse) else litellm.atext_completion
    if isinstance(response, litellm.ModelResponse):
        kwargs = {"messages": messages}
        call_type = CallTypes.acompletion.value
    else:
        kwargs = {"prompt": f"Hello, how can I help you today? {datetime.now()}"}
        call_type = CallTypes.atext_completion.value

    await caching_handler.async_set_cache(result=result, original_function=original_function, kwargs=kwargs)

    await asyncio.sleep(2)

    # Verify the result was cached
    cached_response = await caching_handler.async_get_cache(
        model="gpt-3.5-turbo",
        original_function=original_function,
        logging_obj=logging_obj,
        start_time=datetime.now(),
        call_type=call_type,
        kwargs=kwargs,
    )

    assert cached_response.cached_result is not None
    assert cached_response.cached_result.id == result.id


@pytest.mark.asyncio
async def test_async_log_cache_hit_on_callbacks():
    """
    Assert logging callbacks are called after a cache hit
    """
    # Setup
    caching_handler = LLMCachingHandler(original_function=completion, request_kwargs={}, start_time=datetime.now())

    mock_logging_obj = MagicMock()
    mock_logging_obj.async_success_handler = AsyncMock()
    mock_logging_obj.success_handler = MagicMock()
    mock_logging_obj.handle_sync_success_callbacks_for_async_calls = MagicMock()

    cached_result = "Mocked cached result"
    start_time = datetime.now()
    end_time = start_time + timedelta(seconds=1)
    cache_hit = True

    # Call the method
    caching_handler._async_log_cache_hit_on_callbacks(
        logging_obj=mock_logging_obj,
        cached_result=cached_result,
        start_time=start_time,
        end_time=end_time,
        cache_hit=cache_hit,
    )

    # Wait for the async task to complete
    await asyncio.sleep(0.5)

    print("mock logging obj methods called", mock_logging_obj.mock_calls)

    # Assertions
    mock_logging_obj.async_success_handler.assert_called_once_with(
        result=cached_result,
        start_time=start_time,
        end_time=end_time,
        cache_hit=cache_hit,
    )

    # Wait for the thread to complete
    await asyncio.sleep(0.5)

    mock_logging_obj.handle_sync_success_callbacks_for_async_calls.assert_called_once_with(
        result=cached_result,
        start_time=start_time,
        end_time=end_time,
        cache_hit=cache_hit,
    )


@pytest.mark.asyncio
async def test_a_responses_cache_hit_on_a_chat_only_provider_logs_once(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm import CustomLLM
    from litellm.integrations.custom_logger import CustomLogger
    from litellm.responses.streaming_iterator import drain_logging_tasks

    class ChatOnlyProvider(CustomLLM):
        async def acompletion(self, *args: object, **kwargs: object) -> ModelResponse:
            return ModelResponse(
                choices=[{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "hi"}}],
                usage={"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
            )

    logged_cache_hits: Final[list[object]] = []

    class Recorder(CustomLogger):
        async def async_log_success_event(
            self, kwargs: dict[str, object], response_obj: object, start_time: object, end_time: object
        ) -> None:
            logged_cache_hits.append(kwargs.get("cache_hit"))

    monkeypatch.setattr(
        litellm, "custom_provider_map", [{"provider": "chat-only", "custom_handler": ChatOnlyProvider()}]
    )
    monkeypatch.setattr(litellm, "provider_list", [*litellm.provider_list])
    monkeypatch.setattr(litellm, "_custom_providers", [*litellm._custom_providers])
    monkeypatch.setattr(litellm, "success_callback", [])
    monkeypatch.setattr(litellm, "_async_success_callback", [])
    monkeypatch.setattr(litellm, "callbacks", [Recorder()])
    monkeypatch.setattr(
        litellm, "cache", Cache(type=LiteLLMCacheType.LOCAL, supported_call_types=[CallTypes.acompletion.value])
    )
    large_image_prompt: Final = "describe data:image/png;base64," + "A" * (2 * 1024 * 1024)

    for _ in range(2):
        await aresponses(model="chat-only/model", input=large_image_prompt)
        await asyncio.gather(*_PENDING_CACHE_WRITES)
        await drain_logging_tasks()
        await GLOBAL_LOGGING_WORKER.flush()

    assert logged_cache_hits[1:] == [True], logged_cache_hits


def _sent_with_both_metadata_buckets(call: str) -> Callable[..., Awaitable[object]]:
    buckets: Final = {
        "metadata": {"spend_logs_metadata": {"source": "metadata"}, "team_id": "metadata-team"},
        "litellm_metadata": {"spend_logs_metadata": {"source": "litellm_metadata"}, "team_id": "litellm-team"},
        "caching": True,
    }
    if call == "aresponses":
        return lambda: aresponses(
            model="openai/gpt-6.3-astra", input="cache hit metadata", mock_response="ok", **buckets
        )
    if call == "anthropic_messages":
        return lambda: litellm.anthropic_messages(
            model="anthropic/claude-sonnet-5-6",
            messages=[{"role": "user", "content": "cache hit metadata"}],
            max_tokens=16,
            mock_response="ok",
            **buckets,
        )
    return lambda: litellm.acompletion(
        model="openai/gpt-6.3-astra",
        messages=[{"role": "user", "content": "cache hit metadata"}],
        mock_response="ok",
        **buckets,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("call", "logged_bucket"),
    [
        ("aresponses", "litellm_metadata"),
        ("anthropic_messages", "litellm_metadata"),
        ("acompletion", "metadata"),
    ],
)
async def test_a_cache_hit_logs_the_same_litellm_metadata_as_the_miss(
    monkeypatch: pytest.MonkeyPatch, copilot_response_cache: Cache, call: str, logged_bucket: str
) -> None:
    logged: Final[list[tuple[object, object, object]]] = []

    class Recorder(CustomLogger):
        async def async_log_success_event(
            self, kwargs: dict[str, object], response_obj: object, start_time: object, end_time: object
        ) -> None:
            payload: Final = TypeAdapter(Mapping[str, object]).validate_python(kwargs["standard_logging_object"])
            metadata: Final = TypeAdapter(Mapping[str, object]).validate_python(payload["metadata"])
            logged.append((payload["cache_hit"], metadata["spend_logs_metadata"], metadata["team_id"]))

    monkeypatch.setattr(litellm, "success_callback", [])
    monkeypatch.setattr(litellm, "_async_success_callback", [])
    monkeypatch.setattr(litellm, "callbacks", [Recorder()])
    send: Final = _sent_with_both_metadata_buckets(call)

    for _ in range(2):
        await send()
        await asyncio.gather(*_PENDING_CACHE_WRITES)
        await drain_logging_tasks()
        await GLOBAL_LOGGING_WORKER.flush()

    expected: Final = ({"source": logged_bucket}, f"{logged_bucket.removesuffix('_metadata')}-team")
    assert logged == [(None, *expected), (True, *expected)], logged


class _LoggedMetadataRecorder(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.logged: Final[list[tuple[object, object, object, object]]] = []

    async def async_log_success_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        payload: Final = TypeAdapter(Mapping[str, object]).validate_python(kwargs["standard_logging_object"])
        payload_metadata: Final = TypeAdapter(Mapping[str, object]).validate_python(payload["metadata"])
        params: Final = TypeAdapter(Mapping[str, object]).validate_python(kwargs["litellm_params"])
        logged_metadata: Final = TypeAdapter(Mapping[str, object]).validate_python(params["metadata"])
        self.logged.append(
            (
                payload["cache_hit"],
                payload_metadata["spend_logs_metadata"],
                payload_metadata["user_api_key_hash"],
                {key: logged_metadata[key] for key in ("user_id", "order") if key in logged_metadata},
            )
        )


async def _send_twice_to_a_provider(
    monkeypatch: pytest.MonkeyPatch, send: Callable[[], Awaitable[object]]
) -> _LoggedMetadataRecorder:
    recorder: Final = _LoggedMetadataRecorder()
    monkeypatch.setattr(litellm, "success_callback", [])
    monkeypatch.setattr(litellm, "_async_success_callback", [])
    monkeypatch.setattr(litellm, "callbacks", [recorder])
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    for _ in range(2):
        await send()
        await asyncio.gather(*_PENDING_CACHE_WRITES)
        await drain_logging_tasks()
        await GLOBAL_LOGGING_WORKER.flush()
    return recorder


_RESPONSES_PROVIDER_ANSWER: Final = MappingProxyType(
    {
        "id": "resp_provider",
        "object": "response",
        "created_at": 1,
        "status": "completed",
        "model": "gpt-6.3-astra",
        "output": [
            {
                "type": "message",
                "id": "msg_provider",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "ok", "annotations": []}],
            }
        ],
        "usage": {"input_tokens": 3, "output_tokens": 1, "total_tokens": 4},
    }
)
_MESSAGES_PROVIDER_ANSWER: Final = MappingProxyType(
    {
        "id": "msg_provider",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-5-6",
        "content": [{"type": "text", "text": "ok"}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": 3, "output_tokens": 1},
    }
)
_SENT_IN_BOTH_METADATA_BUCKETS: Final = MappingProxyType(
    {
        "metadata": {"spend_logs_metadata": {"source": "metadata"}, "user_api_key_hash": "body-key", "order": "o-1"},
        "litellm_metadata": {"spend_logs_metadata": {"source": "litellm_metadata"}},
    }
)


@pytest.mark.asyncio
async def test_a_responses_cache_hit_logs_only_the_metadata_a_provider_answered_miss_logged(
    monkeypatch: pytest.MonkeyPatch, copilot_response_cache: Cache, respx_mock: respx.MockRouter
) -> None:
    provider: Final = respx_mock.post("https://api.openai.com/v1/responses").mock(
        return_value=httpx.Response(200, json=dict(_RESPONSES_PROVIDER_ANSWER))
    )

    recorder: Final = await _send_twice_to_a_provider(
        monkeypatch,
        lambda: aresponses(
            model="openai/gpt-6.3-astra",
            input="provider answered miss",
            api_key="test-key",
            caching=True,
            **copy.deepcopy(dict(_SENT_IN_BOTH_METADATA_BUCKETS)),
        ),
    )

    assert provider.call_count == 1
    logged_by_the_miss: Final = ({"source": "litellm_metadata"}, None, {})
    assert recorder.logged == [(None, *logged_by_the_miss), (True, *logged_by_the_miss)], recorder.logged


@pytest.mark.asyncio
async def test_a_messages_cache_hit_logs_the_user_id_and_spend_logs_metadata_a_provider_answered_miss_logged(
    monkeypatch: pytest.MonkeyPatch, copilot_response_cache: Cache, respx_mock: respx.MockRouter
) -> None:
    provider: Final = respx_mock.post("https://api.anthropic.com/v1/messages").mock(
        return_value=httpx.Response(200, json=dict(_MESSAGES_PROVIDER_ANSWER))
    )
    sent: Final = copy.deepcopy(dict(_SENT_IN_BOTH_METADATA_BUCKETS))

    recorder: Final = await _send_twice_to_a_provider(
        monkeypatch,
        lambda: python_anthropic_messages(
            model="anthropic/claude-sonnet-5-6",
            messages=[{"role": "user", "content": "provider answered miss"}],
            max_tokens=16,
            api_key="test-key",
            caching=True,
            metadata={**sent["metadata"], "user_id": "claude-code-user"},
            litellm_metadata=sent["litellm_metadata"],
        ),
    )

    assert provider.call_count == 1
    logged_by_the_miss: Final = ({"source": "litellm_metadata"}, None, {"user_id": "claude-code-user"})
    assert recorder.logged == [(None, *logged_by_the_miss), (True, *logged_by_the_miss)], recorder.logged


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("sent_metadata", "logged_by_the_miss"),
    [
        pytest.param(
            {"user_id": "claude-code-user", "spend_logs_metadata": {"source": "metadata"}},
            (None, None, {"user_id": "claude-code-user"}),
            id="with_a_user_id",
        ),
        pytest.param(
            {"spend_logs_metadata": {"source": "metadata"}},
            ({"source": "metadata"}, None, {}),
            id="without_a_user_id",
        ),
    ],
)
async def test_a_messages_cache_hit_without_litellm_metadata_logs_the_metadata_its_miss_logged(
    monkeypatch: pytest.MonkeyPatch,
    copilot_response_cache: Cache,
    respx_mock: respx.MockRouter,
    sent_metadata: dict[str, object],
    logged_by_the_miss: tuple[object, object, dict[str, object]],
) -> None:
    provider: Final = respx_mock.post("https://api.anthropic.com/v1/messages").mock(
        return_value=httpx.Response(200, json=dict(_MESSAGES_PROVIDER_ANSWER))
    )

    recorder: Final = await _send_twice_to_a_provider(
        monkeypatch,
        lambda: python_anthropic_messages(
            model="anthropic/claude-sonnet-5-6",
            messages=[{"role": "user", "content": "provider answered miss"}],
            max_tokens=16,
            api_key="test-key",
            caching=True,
            metadata=copy.deepcopy(sent_metadata),
        ),
    )

    assert provider.call_count == 1
    assert recorder.logged == [(None, *logged_by_the_miss), (True, *logged_by_the_miss)], recorder.logged


@pytest.mark.asyncio
async def test_a_responses_cache_hit_without_litellm_metadata_logs_the_metadata_its_miss_logged(
    monkeypatch: pytest.MonkeyPatch, copilot_response_cache: Cache, respx_mock: respx.MockRouter
) -> None:
    provider: Final = respx_mock.post("https://api.openai.com/v1/responses").mock(
        return_value=httpx.Response(200, json=dict(_RESPONSES_PROVIDER_ANSWER))
    )

    recorder: Final = await _send_twice_to_a_provider(
        monkeypatch,
        lambda: aresponses(
            model="openai/gpt-6.3-astra",
            input="provider answered miss",
            api_key="test-key",
            caching=True,
            metadata={"spend_logs_metadata": {"source": "metadata"}, "order": "o-1"},
        ),
    )

    assert provider.call_count == 1
    logged_by_the_miss: Final = ({"source": "metadata"}, None, {"order": "o-1"})
    assert recorder.logged == [(None, *logged_by_the_miss), (True, *logged_by_the_miss)], recorder.logged


@pytest.mark.parametrize(
    "send",
    [
        pytest.param(lambda: responses(model="chat-only/model", input="describe this"), id="responses"),
        pytest.param(lambda: text_completion(model="chat-only/model", prompt="describe this"), id="text_completion"),
    ],
)
def test_a_sync_bridged_call_on_a_chat_only_provider_logs_once_with_and_without_a_cache_hit(
    monkeypatch: pytest.MonkeyPatch, send: Callable[[], object]
) -> None:
    from litellm import CustomLLM
    from litellm.integrations.custom_logger import CustomLogger

    class ChatOnlyProvider(CustomLLM):
        def completion(self, *args: object, **kwargs: object) -> ModelResponse:
            return ModelResponse(
                choices=[{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "hi"}}],
                usage={"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
            )

    class ConcurrentLoggingExecutor:
        def __init__(self) -> None:
            self.jobs: Final[list[Callable[[], object]]] = []
            self.every_job_in_logging_hook = threading.Barrier(1)

        def submit(self, fn: Callable[..., object], /, *args: object, **kwargs: object) -> None:
            self.jobs.append(lambda: fn(*args, **kwargs))

        def run_queued_jobs_at_once(self) -> None:
            self.every_job_in_logging_hook = threading.Barrier(len(self.jobs), timeout=5)
            workers: Final = tuple(threading.Thread(target=job) for job in self.jobs)
            for worker in workers:
                worker.start()
            for worker in workers:
                worker.join()
            self.jobs.clear()

    logging_executor: Final = ConcurrentLoggingExecutor()
    logged_cache_hits: Final[list[object]] = []

    class Recorder(CustomLogger):
        def logging_hook(
            self, kwargs: dict[str, object], result: object, call_type: str
        ) -> tuple[dict[str, object], object]:
            with contextlib.suppress(threading.BrokenBarrierError):
                logging_executor.every_job_in_logging_hook.wait()
            return kwargs, result

        def log_success_event(
            self, kwargs: dict[str, object], response_obj: object, start_time: object, end_time: object
        ) -> None:
            logged_cache_hits.append(kwargs.get("cache_hit"))

    monkeypatch.setattr(litellm.utils, "executor", logging_executor)
    monkeypatch.setattr(litellm.litellm_core_utils.litellm_logging, "executor", logging_executor)
    monkeypatch.setattr(
        litellm, "custom_provider_map", [{"provider": "chat-only", "custom_handler": ChatOnlyProvider()}]
    )
    monkeypatch.setattr(litellm, "provider_list", [*litellm.provider_list])
    monkeypatch.setattr(litellm, "_custom_providers", [*litellm._custom_providers])
    monkeypatch.setattr(litellm, "success_callback", [])
    monkeypatch.setattr(litellm, "_async_success_callback", [])
    monkeypatch.setattr(litellm, "callbacks", [Recorder()])
    monkeypatch.setattr(
        litellm, "cache", Cache(type=LiteLLMCacheType.LOCAL, supported_call_types=[CallTypes.completion.value])
    )

    send()
    logging_executor.run_queued_jobs_at_once()
    assert logged_cache_hits == [None], logged_cache_hits

    send()
    logging_executor.run_queued_jobs_at_once()
    assert logged_cache_hits == [None, True], logged_cache_hits


@pytest.mark.parametrize(
    "call_type, cached_result, expected_type",
    [
        (
            CallTypes.completion.value,
            {
                "id": "test",
                "choices": [{"message": {"role": "assistant", "content": "Hello"}}],
            },
            ModelResponse,
        ),
        (
            CallTypes.text_completion.value,
            {"id": "test", "choices": [{"text": "Hello"}]},
            TextCompletionResponse,
        ),
        (
            CallTypes.embedding.value,
            {"data": [{"embedding": [0.1, 0.2, 0.3]}]},
            EmbeddingResponse,
        ),
        (
            CallTypes.rerank.value,
            {"id": "test", "results": [{"index": 0, "relevance_score": 0.9}]},
            RerankResponse,
        ),
        (
            CallTypes.transcription.value,
            {"text": "Hello, world!"},
            TranscriptionResponse,
        ),
    ],
)
def test_convert_cached_result_to_model_response(call_type, cached_result, expected_type):
    """
    Assert that the cached result is converted to the correct type
    """
    caching_handler = LLMCachingHandler(original_function=lambda: None, request_kwargs={}, start_time=datetime.now())
    logging_obj = LiteLLMLogging(
        litellm_call_id=str(datetime.now()),
        call_type=call_type,
        model="gpt-3.5-turbo",
        messages=[{"role": "user", "content": "Hello, how can I help you today?"}],
        function_id=str(uuid.uuid4()),
        stream=False,
        start_time=datetime.now(),
    )

    result = caching_handler._convert_cached_result_to_model_response(
        cached_result=cached_result,
        call_type=call_type,
        kwargs={},
        logging_obj=logging_obj,
        model="test-model",
        args=(),
    )

    assert isinstance(result, expected_type)
    assert result is not None


def test_combine_cached_embedding_response_with_api_result():
    """
    If the cached response has [cache_hit, None, cache_hit]
    result should be [cache_hit, api_result, cache_hit]
    """
    # Setup
    caching_handler = LLMCachingHandler(original_function=lambda: None, request_kwargs={}, start_time=datetime.now())

    start_time = datetime.now()
    end_time = start_time + timedelta(seconds=1)

    # Create a CachingHandlerResponse with some cached and some None values
    cached_response = EmbeddingResponse(
        data=[
            Embedding(embedding=[0.1, 0.2, 0.3], index=0, object="embedding"),
            None,
            Embedding(embedding=[0.7, 0.8, 0.9], index=2, object="embedding"),
        ]
    )
    caching_handler_response = CachingHandlerResponse(final_embedding_cached_response=cached_response)

    # Create an API EmbeddingResponse for the missing value
    api_response = EmbeddingResponse(data=[Embedding(embedding=[0.4, 0.5, 0.6], index=1, object="embedding")])

    # Call the method
    result = caching_handler.combine_cached_embedding_response_with_api_result(
        _caching_handler_response=caching_handler_response,
        embedding_response=api_response,
        start_time=start_time,
        end_time=end_time,
    )

    # Assertions
    assert isinstance(result, EmbeddingResponse)
    assert len(result.data) == 3
    assert result.data[0].embedding == [0.1, 0.2, 0.3]
    assert result.data[1].embedding == [0.4, 0.5, 0.6]
    assert result.data[2].embedding == [0.7, 0.8, 0.9]
    assert result._hidden_params["cache_hit"] == True
    assert isinstance(result._response_ms, float)
    assert result._response_ms > 0


def test_combine_cached_embedding_response_multiple_missing_values():
    """
    If the cached response has [cache_hit, None, None, cache_hit, None]
    result should be            [cache_hit, api_result, api_result, cache_hit, api_result]
    """

    # Setup
    caching_handler = LLMCachingHandler(original_function=lambda: None, request_kwargs={}, start_time=datetime.now())

    start_time = datetime.now()
    end_time = start_time + timedelta(seconds=1)

    # Create a CachingHandlerResponse with some cached and some None values
    cached_response = EmbeddingResponse(
        data=[
            Embedding(embedding=[0.1, 0.2, 0.3], index=0, object="embedding"),
            None,
            None,
            Embedding(embedding=[0.7, 0.8, 0.9], index=3, object="embedding"),
            None,
        ]
    )

    caching_handler_response = CachingHandlerResponse(final_embedding_cached_response=cached_response)

    # Create an API EmbeddingResponse for the missing values
    api_response = EmbeddingResponse(
        data=[
            Embedding(embedding=[0.4, 0.5, 0.6], index=1, object="embedding"),
            Embedding(embedding=[0.4, 0.5, 0.6], index=2, object="embedding"),
            Embedding(embedding=[0.4, 0.5, 0.6], index=4, object="embedding"),
        ]
    )

    # Call the method
    result = caching_handler.combine_cached_embedding_response_with_api_result(
        _caching_handler_response=caching_handler_response,
        embedding_response=api_response,
        start_time=start_time,
        end_time=end_time,
    )

    # Assertions
    assert isinstance(result, EmbeddingResponse)
    assert len(result.data) == 5
    assert result.data[0].embedding == [0.1, 0.2, 0.3]
    assert result.data[1].embedding == [0.4, 0.5, 0.6]
    assert result.data[2].embedding == [0.4, 0.5, 0.6]
    assert result.data[3].embedding == [0.7, 0.8, 0.9]


@pytest.mark.asyncio
async def test_embedding_cache_model_field_consistency():
    """
    Test that the model field is consistently preserved in cached embedding responses.
    This ensures that cache hits return the same model field as the original API response.
    """
    # Setup cache
    setup_cache()

    caching_handler = LLMCachingHandler(original_function=aembedding, request_kwargs={}, start_time=datetime.now())

    # Create a mock embedding response with a specific model
    original_model = "text-embedding-005"
    embedding_response = EmbeddingResponse(
        model=original_model,
        data=[
            Embedding(embedding=[0.1, 0.2, 0.3], index=0, object="embedding"),
            Embedding(embedding=[0.4, 0.5, 0.6], index=1, object="embedding"),
        ],
    )

    # Mock logging object
    logging_obj = LiteLLMLogging(
        litellm_call_id=str(datetime.now()),
        call_type=CallTypes.aembedding.value,
        model=original_model,
        messages=[],  # Not used for embeddings
        function_id=str(uuid.uuid4()),
        stream=False,
        start_time=datetime.now(),
    )

    # Test parameters
    kwargs = {
        "model": original_model,
        "input": ["test input 1", "test input 2"],
        "caching": True,
    }

    # Step 1: Cache the embedding response
    await caching_handler.async_set_cache(result=embedding_response, original_function=aembedding, kwargs=kwargs)

    # Step 2: Retrieve from cache
    cached_response = await caching_handler.async_get_cache(
        model=original_model,
        original_function=aembedding,
        logging_obj=logging_obj,
        start_time=datetime.now(),
        call_type=CallTypes.aembedding.value,
        kwargs=kwargs,
    )

    # Step 3: Verify the model field is preserved
    assert cached_response.final_embedding_cached_response is not None
    assert cached_response.final_embedding_cached_response.model == original_model
    assert len(cached_response.final_embedding_cached_response.data) == 2
    assert cached_response.final_embedding_cached_response.data[0].embedding == [
        0.1,
        0.2,
        0.3,
    ]
    assert cached_response.final_embedding_cached_response.data[0].index == 0
    assert cached_response.final_embedding_cached_response.data[1].embedding == [
        0.4,
        0.5,
        0.6,
    ]
    assert cached_response.final_embedding_cached_response.data[1].index == 1

    # Verify cache hit flag is set
    assert cached_response.final_embedding_cached_response._hidden_params["cache_hit"] == True


@pytest.mark.asyncio
async def test_embedding_cache_model_field_with_vendor_prefix():
    """
    Test that the model field is preserved even when using vendor-prefixed model names.
    This simulates the real-world scenario where models might be prefixed with vendor names.
    """
    # Setup cache
    setup_cache()

    caching_handler = LLMCachingHandler(original_function=aembedding, request_kwargs={}, start_time=datetime.now())

    # Test with vendor-prefixed model name (like vertex_ai/text-embedding-005)
    vendor_model = "vertex_ai/text-embedding-005"
    actual_model = "text-embedding-005"  # What the provider actually returns

    # Create embedding response with the actual model name (as returned by provider)
    embedding_response = EmbeddingResponse(
        model=actual_model,  # Provider returns this
        data=[
            Embedding(embedding=[0.1, 0.2, 0.3], index=0, object="embedding"),
        ],
    )

    # Mock logging object
    logging_obj = LiteLLMLogging(
        litellm_call_id=str(datetime.now()),
        call_type=CallTypes.aembedding.value,
        model=vendor_model,
        messages=[],
        function_id=str(uuid.uuid4()),
        stream=False,
        start_time=datetime.now(),
    )

    # Test parameters with vendor-prefixed model
    kwargs = {
        "model": vendor_model,  # Request uses vendor prefix
        "input": ["test input"],
        "caching": True,
    }

    # Cache the response
    await caching_handler.async_set_cache(result=embedding_response, original_function=aembedding, kwargs=kwargs)

    # Retrieve from cache
    cached_response = await caching_handler.async_get_cache(
        model=vendor_model,
        original_function=aembedding,
        logging_obj=logging_obj,
        start_time=datetime.now(),
        call_type=CallTypes.aembedding.value,
        kwargs=kwargs,
    )

    # Verify the model field matches the original provider response, not the request
    assert cached_response.final_embedding_cached_response is not None
    assert cached_response.final_embedding_cached_response.model == actual_model  # Should be the provider's model name
    assert (
        cached_response.final_embedding_cached_response.model != vendor_model
    )  # Should NOT be the vendor-prefixed name


def test_extract_model_from_cached_results():
    """
    Test the helper method that extracts model names from cached results.
    """
    caching_handler = LLMCachingHandler(original_function=aembedding, request_kwargs={}, start_time=datetime.now())

    # Test with valid cached results
    non_null_list = [
        (
            0,
            {
                "embedding": [0.1, 0.2],
                "index": 0,
                "object": "embedding",
                "model": "text-embedding-005",
            },
        ),
        (
            1,
            {
                "embedding": [0.3, 0.4],
                "index": 1,
                "object": "embedding",
                "model": "text-embedding-005",
            },
        ),
    ]

    model_name = caching_handler._extract_model_from_cached_results(non_null_list)
    assert model_name == "text-embedding-005"

    # Test with missing model field
    non_null_list_no_model = [
        (0, {"embedding": [0.1, 0.2], "index": 0, "object": "embedding"}),
        (1, {"embedding": [0.3, 0.4], "index": 1, "object": "embedding"}),
    ]

    model_name = caching_handler._extract_model_from_cached_results(non_null_list_no_model)
    assert model_name is None

    # Test with empty list
    model_name = caching_handler._extract_model_from_cached_results([])
    assert model_name is None


@pytest.mark.asyncio
async def test_async_responses_api_caching():
    """
    Test that responses API calls are properly cached and retrieved.
    This verifies the full cache lifecycle for ResponsesAPIResponse objects.
    """
    # Setup cache
    setup_cache()

    caching_handler = LLMCachingHandler(original_function=aresponses, request_kwargs={}, start_time=datetime.now())

    # Create a mock ResponsesAPIResponse
    original_model = "gpt-4o"
    responses_api_response = ResponsesAPIResponse(
        id="resp_test123",
        created_at=int(time.time()),
        status="completed",
        model=original_model,
        object="response",
        output=[
            {
                "type": "message",
                "id": "msg_123",
                "status": "completed",
                "role": "assistant",
                "content": [
                    {
                        "type": "output_text",
                        "text": "This is a test response from the responses API.",
                        "annotations": [],
                    }
                ],
            }
        ],
    )

    # Mock logging object
    logging_obj = LiteLLMLogging(
        litellm_call_id=str(datetime.now()),
        call_type=CallTypes.aresponses.value,
        model=original_model,
        messages=[],  # Responses API uses input, not messages
        function_id=str(uuid.uuid4()),
        stream=False,
        start_time=datetime.now(),
    )

    # Test parameters
    kwargs = {
        "model": original_model,
        "input": "Tell me a short story",
        "max_output_tokens": 100,
        "caching": True,
    }

    # Step 1: Cache the responses API response
    await caching_handler.async_set_cache(result=responses_api_response, original_function=aresponses, kwargs=kwargs)

    await asyncio.sleep(0.5)

    # Step 2: Retrieve from cache
    cached_response = await caching_handler.async_get_cache(
        model=original_model,
        original_function=aresponses,
        logging_obj=logging_obj,
        start_time=datetime.now(),
        call_type=CallTypes.aresponses.value,
        kwargs=kwargs,
    )

    # Step 3: Verify the response is properly cached and retrieved
    assert cached_response.cached_result is not None
    assert isinstance(cached_response.cached_result, ResponsesAPIResponse)
    assert cached_response.cached_result.id == responses_api_response.id
    assert cached_response.cached_result.model == original_model
    assert cached_response.cached_result.status == "completed"
    assert len(cached_response.cached_result.output) == 1

    # Verify cache hit flag is set
    assert cached_response.cached_result._hidden_params["cache_hit"] == True


@pytest.mark.asyncio
async def test_async_get_cache_updates_request_kwargs_for_streaming_responses():
    """
    Ensure streamed responses retain the normalized lookup kwargs so a later
    cache write can reuse the exact cache key from the read path.
    """
    setup_cache()

    caching_handler = LLMCachingHandler(
        original_function=aresponses,
        request_kwargs={"stale": True},
        start_time=datetime.now(),
    )

    logging_obj = LiteLLMLogging(
        litellm_call_id=str(datetime.now()),
        call_type=CallTypes.aresponses.value,
        model="gpt-4o",
        messages=[],
        function_id=str(uuid.uuid4()),
        stream=True,
        start_time=datetime.now(),
    )

    kwargs = {
        "model": "gpt-4o",
        "input": "hello",
        "stream": True,
        "caching": True,
    }

    await caching_handler.async_get_cache(
        model="gpt-4o",
        original_function=aresponses,
        logging_obj=logging_obj,
        start_time=datetime.now(),
        call_type=CallTypes.aresponses.value,
        kwargs=kwargs,
    )

    assert "stale" not in caching_handler.request_kwargs
    assert caching_handler.request_kwargs["model"] == "gpt-4o"
    assert caching_handler.request_kwargs["input"] == "hello"
    assert caching_handler.request_kwargs["stream"] is True
    assert caching_handler.request_kwargs["cache_key"] == litellm.cache.get_cache_key(**caching_handler.request_kwargs)


def test_sync_responses_api_caching():
    """
    Test that synchronous responses API calls are properly cached and retrieved.
    """
    # Setup cache
    setup_cache()

    caching_handler = LLMCachingHandler(original_function=responses, request_kwargs={}, start_time=datetime.now())

    # Create a mock ResponsesAPIResponse
    original_model = "gpt-4o"
    responses_api_response = ResponsesAPIResponse(
        id="resp_sync_test456",
        created_at=int(time.time()),
        status="completed",
        model=original_model,
        object="response",
        output=[
            {
                "type": "message",
                "id": "msg_456",
                "status": "completed",
                "role": "assistant",
                "content": [
                    {
                        "type": "output_text",
                        "text": "Sync response test.",
                        "annotations": [],
                    }
                ],
            }
        ],
    )

    # Mock logging object
    logging_obj = LiteLLMLogging(
        litellm_call_id=str(datetime.now()),
        call_type=CallTypes.responses.value,
        model=original_model,
        messages=[],
        function_id=str(uuid.uuid4()),
        stream=False,
        start_time=datetime.now(),
    )

    # Test parameters
    kwargs = {
        "model": original_model,
        "input": "Tell me another story",
        "max_output_tokens": 100,
        "caching": True,
    }

    # Step 1: Cache the responses API response
    caching_handler.sync_set_cache(result=responses_api_response, kwargs=kwargs)

    # Step 2: Retrieve from cache
    cached_response = caching_handler.sync_get_cache(
        model=original_model,
        original_function=responses,
        logging_obj=logging_obj,
        start_time=datetime.now(),
        call_type=CallTypes.responses.value,
        kwargs=kwargs,
    )

    # Step 3: Verify the response is properly cached and retrieved
    assert cached_response.cached_result is not None
    assert isinstance(cached_response.cached_result, ResponsesAPIResponse)
    assert cached_response.cached_result.id == responses_api_response.id
    assert cached_response.cached_result.model == original_model
    assert cached_response.cached_result.status == "completed"

    # Verify cache hit flag is set
    assert cached_response.cached_result._hidden_params["cache_hit"] == True


def test_convert_cached_responses_api_result_to_model_response():
    """
    Test that cached ResponsesAPIResponse results are properly converted back
    to ResponsesAPIResponse objects with correct structure.
    """
    caching_handler = LLMCachingHandler(original_function=responses, request_kwargs={}, start_time=datetime.now())

    logging_obj = LiteLLMLogging(
        litellm_call_id=str(datetime.now()),
        call_type=CallTypes.responses.value,
        model="gpt-4o",
        messages=[],
        function_id=str(uuid.uuid4()),
        stream=False,
        start_time=datetime.now(),
    )

    # Simulate cached result as a dictionary
    cached_result = {
        "id": "resp_convert_test789",
        "created_at": int(time.time()),
        "status": "completed",
        "model": "gpt-4o",
        "object": "response",
        "output": [
            {
                "type": "message",
                "id": "msg_789",
                "status": "completed",
                "role": "assistant",
                "content": [
                    {
                        "type": "output_text",
                        "text": "Conversion test response.",
                        "annotations": [],
                    }
                ],
            }
        ],
    }

    # Convert cached result to ResponsesAPIResponse
    result = caching_handler._convert_cached_result_to_model_response(
        cached_result=cached_result,
        call_type=CallTypes.responses.value,
        kwargs={"model": "gpt-4o", "input": "test"},
        logging_obj=logging_obj,
        model="gpt-4o",
        args=(),
    )

    # Verify conversion
    assert isinstance(result, ResponsesAPIResponse)
    assert result.id == "resp_convert_test789"
    assert result.model == "gpt-4o"
    assert result.status == "completed"
    assert len(result.output) == 1


def test_sync_get_cache_does_not_eagerly_log_streaming_responses_hits():
    litellm.set_verbose = True
    setup_cache()
    caching_handler = LLMCachingHandler(original_function=responses, request_kwargs={}, start_time=datetime.now())

    original_model = "gpt-4o"
    responses_api_response = ResponsesAPIResponse(
        id="resp_stream_sync_hit",
        created_at=int(time.time()),
        status="completed",
        model=original_model,
        object="response",
        output=[
            {
                "type": "message",
                "id": "msg_stream_sync_hit",
                "status": "completed",
                "role": "assistant",
                "content": [
                    {
                        "type": "output_text",
                        "text": "Sync streamed cache hit response.",
                        "annotations": [],
                    }
                ],
            }
        ],
    )

    logging_obj = LiteLLMLogging(
        litellm_call_id=str(datetime.now()),
        call_type=CallTypes.responses.value,
        model=original_model,
        messages=[],
        function_id=str(uuid.uuid4()),
        stream=True,
        start_time=datetime.now(),
    )
    logging_obj.handle_sync_cache_hit_success_callbacks = MagicMock()

    kwargs = {
        "model": original_model,
        "input": "Tell me a cached story",
        "stream": True,
        "caching": True,
    }

    caching_handler.sync_set_cache(result=responses_api_response, kwargs=kwargs)

    cached_response = caching_handler.sync_get_cache(
        model=original_model,
        original_function=responses,
        logging_obj=logging_obj,
        start_time=datetime.now(),
        call_type=CallTypes.responses.value,
        kwargs=kwargs,
    )

    assert cached_response.cached_result is not None
    assert isinstance(cached_response.cached_result, CachedResponsesAPIStreamingIterator)
    logging_obj.handle_sync_cache_hit_success_callbacks.assert_not_called()


def test_sync_get_cache_defers_streaming_completion_hit_callbacks():
    litellm.set_verbose = True
    setup_cache()
    caching_handler = LLMCachingHandler(original_function=completion, request_kwargs={}, start_time=datetime.now())

    original_model = "gpt-4o"
    logging_obj = LiteLLMLogging(
        litellm_call_id=str(datetime.now()),
        call_type=CallTypes.completion.value,
        model=original_model,
        messages=[],
        function_id=str(uuid.uuid4()),
        stream=True,
        start_time=datetime.now(),
    )
    logging_obj.handle_sync_cache_hit_success_callbacks = MagicMock()

    kwargs = {
        "model": original_model,
        "messages": [{"role": "user", "content": "Tell me a cached joke"}],
        "stream": True,
        "caching": True,
    }

    caching_handler.sync_set_cache(result=chat_completion_response, kwargs=kwargs)

    cached_response = caching_handler.sync_get_cache(
        model=original_model,
        original_function=completion,
        logging_obj=logging_obj,
        start_time=datetime.now(),
        call_type=CallTypes.completion.value,
        kwargs=kwargs,
    )

    assert cached_response.cached_result is not None
    logging_obj.handle_sync_cache_hit_success_callbacks.assert_not_called()


def test_should_defer_streaming_cache_hit_callbacks_for_any_streaming_request():
    logging_obj = MagicMock()
    logging_obj.model_call_details = {}
    stream_replay = CustomStreamWrapper(completion_stream=iter(()), model="gpt-4o", logging_obj=logging_obj)
    assert _should_defer_streaming_cache_hit_callbacks(cached_result=stream_replay) is True
    assert _should_defer_streaming_cache_hit_callbacks(cached_result=ModelResponse()) is False
    assert _should_defer_streaming_cache_hit_callbacks(cached_result={"id": "msg_1"}) is False


@pytest.mark.asyncio
async def test_async_get_cache_defers_streaming_completion_hit_callbacks():
    litellm.set_verbose = True
    setup_cache()
    caching_handler = LLMCachingHandler(original_function=completion, request_kwargs={}, start_time=datetime.now())

    original_model = "gpt-4o"
    kwargs = {
        "model": original_model,
        "messages": [{"role": "user", "content": "Tell me a cached joke"}],
        "stream": True,
        "caching": True,
    }

    await caching_handler.async_set_cache(
        result=chat_completion_response,
        original_function=litellm.acompletion,
        kwargs=kwargs,
    )
    await asyncio.sleep(0.2)

    logging_obj = LiteLLMLogging(
        litellm_call_id=str(datetime.now()),
        call_type=CallTypes.acompletion.value,
        model=original_model,
        messages=[],
        function_id=str(uuid.uuid4()),
        stream=True,
        start_time=datetime.now(),
    )
    caching_handler._async_log_cache_hit_on_callbacks = MagicMock()

    cached_response = await caching_handler.async_get_cache(
        model=original_model,
        original_function=litellm.acompletion,
        logging_obj=logging_obj,
        start_time=datetime.now(),
        call_type=CallTypes.acompletion.value,
        kwargs=kwargs,
    )

    assert cached_response is not None
    assert cached_response.cached_result is not None
    caching_handler._async_log_cache_hit_on_callbacks.assert_not_called()


def test_convert_cached_streaming_responses_result_to_iterator():
    """
    Test that cached streaming Responses results are replayed through a synthetic
    streaming iterator instead of being returned as a full response object.
    """
    caching_handler = LLMCachingHandler(original_function=responses, request_kwargs={}, start_time=datetime.now())

    logging_obj = LiteLLMLogging(
        litellm_call_id=str(datetime.now()),
        call_type=CallTypes.responses.value,
        model="gpt-4o",
        messages=[],
        function_id=str(uuid.uuid4()),
        stream=True,
        start_time=datetime.now(),
    )

    cached_result = {
        "id": "resp_stream_cache_test",
        "created_at": int(time.time()),
        "status": "completed",
        "model": "gpt-4o",
        "object": "response",
        "output": [
            {
                "type": "message",
                "id": "msg_stream_cache_test",
                "status": "completed",
                "role": "assistant",
                "content": [
                    {
                        "type": "output_text",
                        "text": "Streaming cache replay test.",
                        "annotations": [],
                    }
                ],
            }
        ],
    }

    result = caching_handler._convert_cached_result_to_model_response(
        cached_result=cached_result,
        call_type=CallTypes.responses.value,
        kwargs={"model": "gpt-4o", "input": "test", "stream": True},
        logging_obj=logging_obj,
        model="gpt-4o",
        args=(),
    )

    assert isinstance(result, CachedResponsesAPIStreamingIterator)
    assert result.completed_response is not None
    assert result.completed_response.response.id == cached_result["id"]

    streamed_events = list(result)
    assert streamed_events[0].type == "response.created"
    assert streamed_events[1].type == "response.in_progress"
    assert streamed_events[2].type == "response.output_item.added"
    assert streamed_events[3].type == "response.content_part.added"
    assert streamed_events[-4].type == "response.output_text.done"
    assert streamed_events[-3].type == "response.content_part.done"
    assert streamed_events[-2].type == "response.output_item.done"
    assert streamed_events[-1].type == "response.completed"
    assert streamed_events[-1].response.id == cached_result["id"]
    assert streamed_events[-1].response.output[0].content[0].text == ("Streaming cache replay test.")


@pytest.mark.parametrize(
    ("cached_result", "expected"),
    [
        ({"id": "chatcmpl-abc", "object": "chat.completion", "choices": []}, True),
        ({"id": "other", "object": "chat.completion.chunk", "choices": []}, True),
        ({"id": "no-object", "choices": [{"index": 0}]}, True),
        ({"id": "chatcmpl-abc", "object": "custom.object", "choices": []}, True),
        ({"id": "chatcmpl-abc", "object": None}, True),
        ({"id": "chatcmpl-abc"}, True),
        ({"id": "resp_abc", "object": "response", "output": []}, False),
        ({"id": "chatcmpl-abc", "object": "response", "output": []}, False),
        ({"id": "other", "object": "custom.object", "choices": []}, False),
    ],
)
def test_is_chat_completion_cached_dict(cached_result: dict[str, object], expected: bool) -> None:
    assert _is_chat_completion_cached_dict(cached_result) is expected


def _bridge_responses_cached_dict() -> dict[str, object]:
    return {
        "id": "chatcmpl-bridge-response",
        "created_at": 1_767_225_600,
        "status": "completed",
        "model": "claude-sonnet-4-5",
        "object": "response",
        "output": [
            {
                "type": "message",
                "id": "msg_bridge_response",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "hello", "annotations": []}],
            }
        ],
    }


@pytest.mark.parametrize(
    ("original_function", "call_type"),
    [(responses, CallTypes.responses.value), (aresponses, CallTypes.aresponses.value)],
)
def test_bridge_responses_cache_hit_with_chat_completion_id_replays_as_response(
    original_function: Callable[..., object], call_type: str
) -> None:
    caching_handler: Final = LLMCachingHandler(
        original_function=original_function, request_kwargs={}, start_time=datetime.now()
    )

    result: Final = caching_handler._convert_cached_result_to_model_response(
        cached_result=_bridge_responses_cached_dict(),
        call_type=call_type,
        kwargs={"model": "anthropic/claude-sonnet-4-5", "input": "hi", "stream": False},
        logging_obj=_build_logging_obj(call_type, stream=False),
        model="anthropic/claude-sonnet-4-5",
        args=(),
    )

    assert isinstance(result, ResponsesAPIResponse)
    assert result.id == "chatcmpl-bridge-response"
    assert result.output[0].content[0].text == "hello"
    assert served_from_cache(result)


@pytest.mark.parametrize(
    ("original_function", "call_type"),
    [(responses, CallTypes.responses.value), (aresponses, CallTypes.aresponses.value)],
)
def test_bridge_responses_stream_cache_hit_with_chat_completion_id_replays_response_events(
    original_function: Callable[..., object], call_type: str
) -> None:
    caching_handler: Final = LLMCachingHandler(
        original_function=original_function, request_kwargs={}, start_time=datetime.now()
    )

    result: Final = caching_handler._convert_cached_result_to_model_response(
        cached_result=_bridge_responses_cached_dict(),
        call_type=call_type,
        kwargs={"model": "anthropic/claude-sonnet-4-5", "input": "hi", "stream": True},
        logging_obj=_build_logging_obj(call_type, stream=True),
        model="anthropic/claude-sonnet-4-5",
        args=(),
    )

    assert isinstance(result, CachedResponsesAPIStreamingIterator)
    completed: Final = result.completed_response
    assert completed is not None
    assert completed.type == "response.completed"
    assert completed.response.id == "chatcmpl-bridge-response"
    assert completed.response.output[0].content[0].text == "hello"
    assert served_from_cache(completed.response)


def test_convert_cached_aresponses_bridge_chat_completion_stream():
    """
    openai/responses chat-completions bridge caches ModelResponse JSON on aresponses
    cache keys; replay must not call ResponsesAPIResponse(**chatcmpl_dict).
    """
    caching_handler = LLMCachingHandler(original_function=aresponses, request_kwargs={}, start_time=datetime.now())
    logging_obj = LiteLLMLogging(
        litellm_call_id=str(datetime.now()),
        call_type=CallTypes.aresponses.value,
        model="gpt-5.4",
        messages=[],
        function_id=str(uuid.uuid4()),
        stream=True,
        start_time=datetime.now(),
    )
    cached_result = {
        "id": "chatcmpl-bridge-cache-test",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": "gpt-5.4",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "Hi!"},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 7,
            "completion_tokens": 11,
            "total_tokens": 18,
        },
    }

    result = caching_handler._convert_cached_result_to_model_response(
        cached_result=cached_result,
        call_type=CallTypes.aresponses.value,
        kwargs={
            "model": "gpt-5.4",
            "stream": True,
            "messages": [{"role": "user", "content": "hi"}],
        },
        logging_obj=logging_obj,
        model="gpt-5.4",
        args=(),
    )

    assert isinstance(result, CustomStreamWrapper)


def test_convert_cached_streaming_reasoning_result_to_iterator():
    caching_handler = LLMCachingHandler(original_function=responses, request_kwargs={}, start_time=datetime.now())

    logging_obj = LiteLLMLogging(
        litellm_call_id=str(datetime.now()),
        call_type=CallTypes.responses.value,
        model="gpt-4o",
        messages=[],
        function_id=str(uuid.uuid4()),
        stream=True,
        start_time=datetime.now(),
    )

    cached_result = {
        "id": "resp_stream_reasoning_cache_test",
        "created_at": int(time.time()),
        "status": "completed",
        "model": "gpt-4o",
        "object": "response",
        "output": [
            {
                "type": "reasoning",
                "id": "rs_stream_cache_test",
                "summary": [
                    {
                        "type": "summary_text",
                        "text": "Cached reasoning summary.",
                    }
                ],
            }
        ],
    }

    result = caching_handler._convert_cached_result_to_model_response(
        cached_result=cached_result,
        call_type=CallTypes.responses.value,
        kwargs={"model": "gpt-4o", "input": "test", "stream": True},
        logging_obj=logging_obj,
        model="gpt-4o",
        args=(),
    )

    assert isinstance(result, CachedResponsesAPIStreamingIterator)

    streamed_events = list(result)
    streamed_event_types = [
        event.type.value if hasattr(event.type, "value") else str(event.type) for event in streamed_events
    ]

    assert streamed_event_types[:3] == [
        "response.created",
        "response.in_progress",
        "response.output_item.added",
    ]
    assert streamed_event_types[-4:] == [
        "response.reasoning_summary_text.done",
        "response.reasoning_summary_part.done",
        "response.output_item.done",
        "response.completed",
    ]
    assert streamed_event_types.count("response.reasoning_summary_text.delta") >= 1

    delta_events = [
        event
        for event in streamed_events
        if (event.type.value if hasattr(event.type, "value") else str(event.type))
        == "response.reasoning_summary_text.delta"
    ]
    text_done_event = streamed_events[-4]
    part_done_event = streamed_events[-3]
    output_item_done_event = streamed_events[-2]

    assert all(delta_event.summary_index == 0 for delta_event in delta_events)
    assert text_done_event.text == "Cached reasoning summary."
    assert text_done_event.summary_index == 0
    assert part_done_event.part.type == "summary_text"
    assert part_done_event.part.text == "Cached reasoning summary."
    assert output_item_done_event.item.type == "reasoning"
    assert output_item_done_event.item.summary[0]["text"] == "Cached reasoning summary."


@pytest.mark.asyncio
async def test_responses_api_cache_with_different_inputs():
    """
    Test that different inputs to the responses API result in different cache keys.
    This ensures cache isolation between different requests.
    """
    # Setup cache
    setup_cache()

    caching_handler = LLMCachingHandler(original_function=aresponses, request_kwargs={}, start_time=datetime.now())

    original_model = "gpt-4o"

    # First request
    response_1 = ResponsesAPIResponse(
        id="resp_1",
        created_at=int(time.time()),
        status="completed",
        model=original_model,
        object="response",
        output=[
            {
                "type": "message",
                "id": "msg_1",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "Response 1", "annotations": []}],
            }
        ],
    )

    kwargs_1 = {"model": original_model, "input": "First unique input", "caching": True}

    await caching_handler.async_set_cache(result=response_1, original_function=aresponses, kwargs=kwargs_1)

    # Second request with different input
    response_2 = ResponsesAPIResponse(
        id="resp_2",
        created_at=int(time.time()),
        status="completed",
        model=original_model,
        object="response",
        output=[
            {
                "type": "message",
                "id": "msg_2",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "Response 2", "annotations": []}],
            }
        ],
    )

    kwargs_2 = {
        "model": original_model,
        "input": "Second unique input",
        "caching": True,
    }

    await caching_handler.async_set_cache(result=response_2, original_function=aresponses, kwargs=kwargs_2)

    await asyncio.sleep(0.5)

    # Retrieve both from cache
    logging_obj_1 = LiteLLMLogging(
        litellm_call_id=str(datetime.now()),
        call_type=CallTypes.aresponses.value,
        model=original_model,
        messages=[],
        function_id=str(uuid.uuid4()),
        stream=False,
        start_time=datetime.now(),
    )

    logging_obj_2 = LiteLLMLogging(
        litellm_call_id=str(datetime.now()),
        call_type=CallTypes.aresponses.value,
        model=original_model,
        messages=[],
        function_id=str(uuid.uuid4()),
        stream=False,
        start_time=datetime.now(),
    )

    cached_1 = await caching_handler.async_get_cache(
        model=original_model,
        original_function=aresponses,
        logging_obj=logging_obj_1,
        start_time=datetime.now(),
        call_type=CallTypes.aresponses.value,
        kwargs=kwargs_1,
    )

    cached_2 = await caching_handler.async_get_cache(
        model=original_model,
        original_function=aresponses,
        logging_obj=logging_obj_2,
        start_time=datetime.now(),
        call_type=CallTypes.aresponses.value,
        kwargs=kwargs_2,
    )

    # Verify each input gets its own cached response
    assert cached_1.cached_result is not None
    assert cached_2.cached_result is not None
    assert cached_1.cached_result.id == "resp_1"
    assert cached_2.cached_result.id == "resp_2"

    # Access output content properly (could be dict or object)
    output_1 = cached_1.cached_result.output[0]
    if isinstance(output_1, dict):
        text_1 = output_1["content"][0]["text"]
    else:
        text_1 = output_1.content[0].text if hasattr(output_1.content[0], "text") else output_1.content[0]["text"]

    output_2 = cached_2.cached_result.output[0]
    if isinstance(output_2, dict):
        text_2 = output_2["content"][0]["text"]
    else:
        text_2 = output_2.content[0].text if hasattr(output_2.content[0], "text") else output_2.content[0]["text"]

    assert text_1 == "Response 1"
    assert text_2 == "Response 2"


@pytest.mark.parametrize(
    "call_type, cached_result, expected_type",
    [
        (
            CallTypes.responses.value,
            {
                "id": "resp_param_test",
                "created_at": 1234567890,
                "status": "completed",
                "model": "gpt-4o",
                "object": "response",
                "output": [
                    {
                        "type": "message",
                        "id": "msg_param",
                        "status": "completed",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": "Test", "annotations": []}],
                    }
                ],
            },
            ResponsesAPIResponse,
        ),
        (
            CallTypes.aresponses.value,
            {
                "id": "resp_async_param_test",
                "created_at": 1234567890,
                "status": "completed",
                "model": "gpt-4o",
                "object": "response",
                "output": [
                    {
                        "type": "message",
                        "id": "msg_async_param",
                        "status": "completed",
                        "role": "assistant",
                        "content": [
                            {
                                "type": "output_text",
                                "text": "Async Test",
                                "annotations": [],
                            }
                        ],
                    }
                ],
            },
            ResponsesAPIResponse,
        ),
    ],
)
def test_convert_cached_responses_result_parameterized(call_type, cached_result, expected_type):
    """
    Parameterized test to verify both sync and async responses API cached results
    are converted to the correct ResponsesAPIResponse type.
    """
    caching_handler = LLMCachingHandler(original_function=lambda: None, request_kwargs={}, start_time=datetime.now())
    logging_obj = LiteLLMLogging(
        litellm_call_id=str(datetime.now()),
        call_type=call_type,
        model="gpt-4o",
        messages=[],
        function_id=str(uuid.uuid4()),
        stream=False,
        start_time=datetime.now(),
    )

    result = caching_handler._convert_cached_result_to_model_response(
        cached_result=cached_result,
        call_type=call_type,
        kwargs={},
        logging_obj=logging_obj,
        model="gpt-4o",
        args=(),
    )

    assert isinstance(result, expected_type)
    assert result is not None
    assert result.id == cached_result["id"]
    assert result.status == cached_result["status"]


@pytest.mark.asyncio
async def test_process_async_embedding_cached_response():
    llm_caching_handler = LLMCachingHandler(
        original_function=MagicMock(),
        request_kwargs={},
        start_time=datetime.now(),
    )

    args = {
        "cached_result": [
            {
                "embedding": [-0.025122925639152527, -0.019487135112285614],
                "index": 0,
                "object": "embedding",
            }
        ]
    }

    mock_logging_obj = MagicMock()
    mock_logging_obj.async_success_handler = AsyncMock()
    response, cache_hit = llm_caching_handler._process_async_embedding_cached_response(
        final_embedding_cached_response=None,
        cached_result=args["cached_result"],
        kwargs={"model": "text-embedding-ada-002", "input": "test"},
        logging_obj=mock_logging_obj,
        start_time=datetime.now(),
        model="text-embedding-ada-002",
    )

    assert cache_hit

    print(f"response: {response}")
    assert len(response.data) == 1


@pytest.mark.asyncio
async def test_embedding_cache_preserves_prompt_tokens_details():
    """Test that prompt_tokens_details (including image_count) survives a full cache hit."""
    llm_caching_handler = LLMCachingHandler(
        original_function=MagicMock(),
        request_kwargs={},
        start_time=datetime.now(),
    )

    cached_result = [
        {
            "embedding": [-0.025, -0.019],
            "index": 0,
            "object": "embedding",
            "model": "amazon.titan-embed-image-v1",
            "prompt_tokens_details": {"image_count": 1},
        }
    ]

    mock_logging_obj = MagicMock()
    mock_logging_obj.async_success_handler = AsyncMock()
    response, cache_hit = llm_caching_handler._process_async_embedding_cached_response(
        final_embedding_cached_response=None,
        cached_result=cached_result,
        kwargs={"model": "amazon.titan-embed-image-v1", "input": "base64imagedata"},
        logging_obj=mock_logging_obj,
        start_time=datetime.now(),
        model="amazon.titan-embed-image-v1",
    )

    assert cache_hit
    assert response.usage is not None
    assert response.usage.prompt_tokens_details is not None
    assert response.usage.prompt_tokens_details.image_count == 1


@pytest.mark.asyncio
async def test_embedding_cache_backward_compat_no_prompt_tokens_details():
    """Test that old cached items without prompt_tokens_details still work."""
    llm_caching_handler = LLMCachingHandler(
        original_function=MagicMock(),
        request_kwargs={},
        start_time=datetime.now(),
    )

    # Old-format cached item — no prompt_tokens_details field
    cached_result = [
        {
            "embedding": [-0.025, -0.019],
            "index": 0,
            "object": "embedding",
            "model": "text-embedding-ada-002",
        }
    ]

    mock_logging_obj = MagicMock()
    mock_logging_obj.async_success_handler = AsyncMock()
    response, cache_hit = llm_caching_handler._process_async_embedding_cached_response(
        final_embedding_cached_response=None,
        cached_result=cached_result,
        kwargs={"model": "text-embedding-ada-002", "input": "test"},
        logging_obj=mock_logging_obj,
        start_time=datetime.now(),
        model="text-embedding-ada-002",
    )

    assert cache_hit
    assert response.usage is not None
    assert response.usage.prompt_tokens_details is None


@pytest.mark.asyncio
async def test_embedding_cache_aggregates_multiple_image_counts():
    """Test that image_count is summed correctly across multiple cached items."""
    llm_caching_handler = LLMCachingHandler(
        original_function=MagicMock(),
        request_kwargs={},
        start_time=datetime.now(),
    )

    cached_result = [
        {
            "embedding": [-0.025, -0.019],
            "index": 0,
            "object": "embedding",
            "model": "amazon.titan-embed-image-v1",
            "prompt_tokens_details": {"image_count": 1},
        },
        {
            "embedding": [0.031, 0.042],
            "index": 1,
            "object": "embedding",
            "model": "amazon.titan-embed-image-v1",
            "prompt_tokens_details": {"image_count": 1},
        },
    ]

    mock_logging_obj = MagicMock()
    mock_logging_obj.async_success_handler = AsyncMock()
    response, cache_hit = llm_caching_handler._process_async_embedding_cached_response(
        final_embedding_cached_response=None,
        cached_result=cached_result,
        kwargs={
            "model": "amazon.titan-embed-image-v1",
            "input": ["img1", "img2"],
        },
        logging_obj=mock_logging_obj,
        start_time=datetime.now(),
        model="amazon.titan-embed-image-v1",
    )

    assert cache_hit
    assert response.usage.prompt_tokens_details is not None
    assert response.usage.prompt_tokens_details.image_count == 2


def test_combine_usage_merges_prompt_tokens_details():
    """Test that combine_usage merges prompt_tokens_details from both Usage objects."""
    from litellm.types.utils import PromptTokensDetailsWrapper, Usage

    llm_caching_handler = LLMCachingHandler(
        original_function=MagicMock(),
        request_kwargs={},
        start_time=datetime.now(),
    )

    usage1 = Usage(
        prompt_tokens=10,
        completion_tokens=0,
        total_tokens=10,
        prompt_tokens_details=PromptTokensDetailsWrapper(image_count=1),
    )
    usage2 = Usage(
        prompt_tokens=20,
        completion_tokens=0,
        total_tokens=20,
        prompt_tokens_details=PromptTokensDetailsWrapper(image_count=2),
    )

    combined = llm_caching_handler.combine_usage(usage1, usage2)

    assert combined.prompt_tokens == 30
    assert combined.total_tokens == 30
    assert combined.prompt_tokens_details is not None
    assert combined.prompt_tokens_details.image_count == 3


def test_combine_usage_handles_none_details():
    """Test that combine_usage works when one or both sides have null prompt_tokens_details."""
    from litellm.types.utils import PromptTokensDetailsWrapper, Usage

    llm_caching_handler = LLMCachingHandler(
        original_function=MagicMock(),
        request_kwargs={},
        start_time=datetime.now(),
    )

    # Both null
    usage_a = Usage(prompt_tokens=10, completion_tokens=0, total_tokens=10)
    usage_b = Usage(prompt_tokens=20, completion_tokens=0, total_tokens=20)
    combined = llm_caching_handler.combine_usage(usage_a, usage_b)
    assert combined.prompt_tokens_details is None

    # Only first has details
    usage_c = Usage(
        prompt_tokens=10,
        completion_tokens=0,
        total_tokens=10,
        prompt_tokens_details=PromptTokensDetailsWrapper(image_count=1),
    )
    combined = llm_caching_handler.combine_usage(usage_c, usage_b)
    assert combined.prompt_tokens_details is not None
    assert combined.prompt_tokens_details.image_count == 1

    # Only second has details
    combined = llm_caching_handler.combine_usage(usage_a, usage_c)
    assert combined.prompt_tokens_details is not None
    assert combined.prompt_tokens_details.image_count == 1


def _build_logging_obj(call_type: str, stream: bool):
    import uuid as _uuid

    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLogging

    return LiteLLMLogging(
        litellm_call_id=str(datetime.now()),
        call_type=call_type,
        model="gpt-5.4",
        messages=[],
        function_id=str(_uuid.uuid4()),
        stream=stream,
        start_time=datetime.now(),
    )


def test_convert_cached_responses_bridge_chat_completion_nonstream():
    """openai/responses chat-completions bridge: non-streaming cache hit replays as ModelResponse."""
    from litellm import responses
    from litellm.types.utils import CallTypes, ModelResponse

    caching_handler = LLMCachingHandler(original_function=responses, request_kwargs={}, start_time=datetime.now())
    cached_result = {
        "id": "chatcmpl-bridge-nonstream",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": "gpt-5.4",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "Hi!"},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 7, "completion_tokens": 11, "total_tokens": 18},
    }

    result = caching_handler._convert_cached_result_to_model_response(
        cached_result=cached_result,
        call_type=CallTypes.responses.value,
        kwargs={
            "model": "gpt-5.4",
            "stream": False,
            "messages": [{"role": "user", "content": "hi"}],
        },
        logging_obj=_build_logging_obj(CallTypes.responses.value, stream=False),
        model="gpt-5.4",
        args=(),
    )

    assert isinstance(result, ModelResponse)
    assert result.choices[0].message.content == "Hi!"


def test_convert_cached_responses_legacy_nonstream_path():
    """Genuine ResponsesAPIResponse dict (no chatcmpl/choices) falls through legacy path."""
    from litellm import responses
    from litellm.types.llms.openai import ResponsesAPIResponse
    from litellm.types.utils import CallTypes

    caching_handler = LLMCachingHandler(original_function=responses, request_kwargs={}, start_time=datetime.now())
    cached_result = {
        "id": "resp_legacy_nonstream",
        "created_at": int(time.time()),
        "status": "completed",
        "model": "gpt-4o",
        "object": "response",
        "output": [
            {
                "type": "message",
                "id": "msg_legacy",
                "status": "completed",
                "role": "assistant",
                "content": [
                    {
                        "type": "output_text",
                        "text": "legacy response",
                        "annotations": [],
                    }
                ],
            }
        ],
    }

    result = caching_handler._convert_cached_result_to_model_response(
        cached_result=cached_result,
        call_type=CallTypes.responses.value,
        kwargs={"model": "gpt-4o", "input": "hi", "stream": False},
        logging_obj=_build_logging_obj(CallTypes.responses.value, stream=False),
        model="gpt-4o",
        args=(),
    )

    assert isinstance(result, ResponsesAPIResponse)
    assert result.id == "resp_legacy_nonstream"


def test_convert_cached_responses_legacy_stream_path():
    """Genuine ResponsesAPIResponse dict (no chatcmpl/choices) on stream falls through legacy path."""
    from litellm import responses
    from litellm.responses.streaming_iterator import (
        CachedResponsesAPIStreamingIterator,
    )
    from litellm.types.utils import CallTypes

    caching_handler = LLMCachingHandler(original_function=responses, request_kwargs={}, start_time=datetime.now())
    cached_result = {
        "id": "resp_legacy_stream",
        "created_at": int(time.time()),
        "status": "completed",
        "model": "gpt-4o",
        "object": "response",
        "output": [
            {
                "type": "message",
                "id": "msg_legacy_stream",
                "status": "completed",
                "role": "assistant",
                "content": [
                    {
                        "type": "output_text",
                        "text": "legacy stream",
                        "annotations": [],
                    }
                ],
            }
        ],
    }

    result = caching_handler._convert_cached_result_to_model_response(
        cached_result=cached_result,
        call_type=CallTypes.responses.value,
        kwargs={"model": "gpt-4o", "input": "hi", "stream": True},
        logging_obj=_build_logging_obj(CallTypes.responses.value, stream=True),
        model="gpt-4o",
        args=(),
    )

    assert isinstance(result, CachedResponsesAPIStreamingIterator)


@pytest.mark.parametrize(
    "call_type, cached_result",
    [
        pytest.param(
            CallTypes.responses.value,
            {
                "id": "resp_prefixed_stream",
                "created_at": 1,
                "status": "completed",
                "model": "databricks/dbx-endpoint",
                "object": "response",
                "output": [],
            },
            id="responses",
        ),
        pytest.param(
            CallTypes.completion.value,
            {
                "id": "chatcmpl-prefixed-stream",
                "created": 1,
                "model": "databricks/dbx-endpoint",
                "object": "chat.completion",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "OK"}, "finish_reason": "stop"}],
            },
            id="chat",
        ),
    ],
)
def test_raw_model_name_strips_the_recorded_prefix_from_every_replayed_stream_model(
    call_type: str, cached_result: dict[str, object]
) -> None:
    from litellm.proxy.proxy_server import _restamp_streaming_chunk_model

    caching_handler = LLMCachingHandler(original_function=responses, request_kwargs={}, start_time=datetime.now())
    replayed = caching_handler._convert_cached_result_to_model_response(
        cached_result=cached_result,
        call_type=call_type,
        kwargs={"model": "databricks/dbx-endpoint", "stream": True},
        logging_obj=_build_logging_obj(call_type, stream=True),
        model="databricks/dbx-endpoint",
        args=(),
        stored_model_prefix="databricks/",
    )
    served_models = [
        getattr(getattr(restamped, "response", restamped), "model", None)
        for restamped, _ in (
            _restamp_streaming_chunk_model(
                chunk=chunk,
                requested_model_from_client="public-alias",
                request_data={},
                model_mismatch_logged=False,
                response_model_settings={"return_raw_model_name": True},
            )
            for chunk in replayed
        )
    ]

    assert {model for model in served_models if model is not None} == {"dbx-endpoint"}


@pytest.mark.asyncio
async def test_embedding_cache_restores_stored_prompt_tokens_for_image_input():
    """Image-embedding cache hit restores prompt_tokens=0 from the stored value
    instead of recomputing a bogus count by tokenizing the base64 input."""
    llm_caching_handler = LLMCachingHandler(
        original_function=MagicMock(),
        request_kwargs={},
        start_time=datetime.now(),
    )

    # base64-like blob — token_counter over this would return a large nonzero count
    image_input = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk" * 50

    cached_result = [
        {
            "embedding": [-0.025, -0.019],
            "index": 0,
            "object": "embedding",
            "model": "amazon.titan-embed-image-v1",
            "prompt_tokens": 0,
            "prompt_tokens_details": {"image_count": 1},
        }
    ]

    mock_logging_obj = MagicMock()
    mock_logging_obj.async_success_handler = AsyncMock()
    response, cache_hit = llm_caching_handler._process_async_embedding_cached_response(
        final_embedding_cached_response=None,
        cached_result=cached_result,
        kwargs={"model": "amazon.titan-embed-image-v1", "input": image_input},
        logging_obj=mock_logging_obj,
        start_time=datetime.now(),
        model="amazon.titan-embed-image-v1",
    )

    assert cache_hit
    assert response.usage is not None
    assert response.usage.prompt_tokens == 0
    assert response.usage.total_tokens == 0
    assert response.usage.prompt_tokens_details.image_count == 1


@pytest.mark.asyncio
async def test_embedding_cache_sums_stored_prompt_tokens_across_items():
    """A multi-item cache hit sums the stored per-item prompt_tokens back to the total."""
    llm_caching_handler = LLMCachingHandler(
        original_function=MagicMock(),
        request_kwargs={},
        start_time=datetime.now(),
    )

    cached_result = [
        {
            "embedding": [-0.01],
            "index": 0,
            "object": "embedding",
            "model": "text-embedding-3-small",
            "prompt_tokens": 5,
        },
        {
            "embedding": [-0.02],
            "index": 1,
            "object": "embedding",
            "model": "text-embedding-3-small",
            "prompt_tokens": 4,
        },
    ]

    mock_logging_obj = MagicMock()
    mock_logging_obj.async_success_handler = AsyncMock()
    response, cache_hit = llm_caching_handler._process_async_embedding_cached_response(
        final_embedding_cached_response=None,
        cached_result=cached_result,
        kwargs={"model": "text-embedding-3-small", "input": ["hello world", "foo bar"]},
        logging_obj=mock_logging_obj,
        start_time=datetime.now(),
        model="text-embedding-3-small",
    )

    assert cache_hit
    assert response.usage.prompt_tokens == 9
    assert response.usage.total_tokens == 9


@pytest.mark.asyncio
async def test_embedding_cache_falls_back_to_token_counter_for_legacy_entries():
    """Legacy cache entries with no stored prompt_tokens still recompute via token_counter
    for str inputs (backward compatibility)."""
    llm_caching_handler = LLMCachingHandler(
        original_function=MagicMock(),
        request_kwargs={},
        start_time=datetime.now(),
    )

    # No prompt_tokens key — pre-fix entry
    cached_result = [
        {
            "embedding": [-0.025, -0.019],
            "index": 0,
            "object": "embedding",
            "model": "text-embedding-ada-002",
        },
    ]

    mock_logging_obj = MagicMock()
    mock_logging_obj.async_success_handler = AsyncMock()
    response, cache_hit = llm_caching_handler._process_async_embedding_cached_response(
        final_embedding_cached_response=None,
        cached_result=cached_result,
        kwargs={"model": "text-embedding-ada-002", "input": "hello world"},
        logging_obj=mock_logging_obj,
        start_time=datetime.now(),
        model="text-embedding-ada-002",
    )

    assert cache_hit
    # token_counter over "hello world" yields a nonzero count — fallback path still runs
    assert response.usage.prompt_tokens > 0


@pytest.mark.asyncio
async def test_embedding_cache_hit_sets_custom_llm_provider_on_logging_obj():
    """A full embedding cache hit must stamp the resolved provider onto the logging
    obj so spend logs record the provider instead of None/unknown."""
    from litellm.types.utils import CallTypes

    llm_caching_handler = LLMCachingHandler(
        original_function=MagicMock(),
        request_kwargs={},
        start_time=datetime.now(),
    )

    cached_result = [
        {
            "embedding": [-0.025, -0.019],
            "index": 0,
            "object": "embedding",
            "model": "text-embedding-3-small",
            "prompt_tokens": 5,
        }
    ]

    logging_obj = _build_logging_obj(CallTypes.aembedding.value, stream=False)
    logging_obj.async_success_handler = AsyncMock()

    response, cache_hit = llm_caching_handler._process_async_embedding_cached_response(
        final_embedding_cached_response=None,
        cached_result=cached_result,
        kwargs={"model": "text-embedding-3-small", "input": "hello world"},
        logging_obj=logging_obj,
        start_time=datetime.now(),
        model="text-embedding-3-small",
    )

    assert cache_hit
    assert logging_obj.model_call_details["custom_llm_provider"] == "openai"


def test_sync_stream_responses_cache_hit_sets_custom_llm_provider_on_logging_obj(monkeypatch):
    import litellm
    from litellm.caching.caching import Cache
    from litellm.types.utils import CallTypes

    monkeypatch.setattr(litellm, "cache", Cache(type="local"))
    kwargs = {"model": "azure/gpt-5.4-mini", "input": "hello", "stream": True}
    cached_response = {
        "id": "resp_sync_stream",
        "created_at": int(time.time()),
        "status": "completed",
        "model": "gpt-5.4-mini",
        "object": "response",
        "output": [
            {
                "type": "message",
                "id": "msg_sync_stream",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "hi", "annotations": []}],
            }
        ],
    }
    litellm.cache.add_cache(json.dumps(cached_response), **kwargs)
    handler = LLMCachingHandler(original_function=litellm.responses, request_kwargs=kwargs, start_time=datetime.now())
    logging_obj = _build_logging_obj(CallTypes.responses.value, stream=True)

    hit = handler.sync_get_cache(
        model="azure/gpt-5.4-mini",
        original_function=litellm.responses,
        logging_obj=logging_obj,
        start_time=datetime.now(),
        call_type=CallTypes.responses.value,
        kwargs=kwargs,
        args=(),
    )

    assert hit.cached_result is not None
    assert logging_obj.model_call_details["custom_llm_provider"] == "azure"
    assert logging_obj.model_call_details["litellm_params"]["custom_llm_provider"] == "azure"


def test_request_kwargs_does_not_retain_logging_obj():
    """
    The caching handler lives on logging_obj.llm_caching_handler, so keeping
    litellm_logging_obj inside request_kwargs closes a reference cycle
    (Logging -> LLMCachingHandler -> kwargs -> Logging). That cycle keeps the
    full request payload alive until a generational GC pass instead of being
    freed by refcount when the request finishes; under bursts of large-token
    requests this presents as stepwise RSS growth that never returns to
    baseline. Other kwargs (messages included) must be preserved.
    """
    logging_obj = MagicMock()
    kwargs = {
        "model": "gpt-4o",
        "messages": [{"role": "user", "content": "hello"}],
        "litellm_logging_obj": logging_obj,
    }

    handler = LLMCachingHandler(
        original_function=MagicMock(),
        request_kwargs=kwargs,
        start_time=datetime.now(),
    )

    assert "litellm_logging_obj" not in handler.request_kwargs
    assert handler.request_kwargs["messages"] == kwargs["messages"]
    assert handler.request_kwargs["model"] == "gpt-4o"


def test_async_cache_write_completes_when_asyncio_run_closes_the_loop(monkeypatch):
    """
    Regression test for the SDK losing async cache writes in short-lived scripts:
    async_set_cache dispatched the write as a bare fire-and-forget task, so
    asyncio.run cancelled it at loop close before the write landed (LIT-6184,
    deterministic with hiredis installed). The write must survive loop shutdown.
    """
    import litellm

    writes = []

    class _SlowWriteCache:
        supported_call_types = ["acompletion"]
        cache = None

        async def async_add_cache(self, result, dynamic_cache_object=None, **kwargs):
            await asyncio.sleep(0.2)
            writes.append(result)

    async def acompletion(**kwargs):
        return None

    handler = LLMCachingHandler(
        original_function=acompletion,
        request_kwargs={},
        start_time=datetime.now(),
    )
    monkeypatch.setattr(litellm, "cache", _SlowWriteCache())

    async def _short_lived_script():
        await handler.async_set_cache(
            result=chat_completion_response,
            original_function=acompletion,
            kwargs={},
        )

    asyncio.run(_short_lived_script())

    assert len(writes) == 1


def test_async_cache_write_runs_in_the_post_response_phase_without_leaking_it(monkeypatch):
    """The response-cache write happens after the response is handed to the caller, so the
    service spans it logs must detach from the request trace even while the server span is
    still open. The marker must stay inside the write task and not leak into the request."""
    import litellm

    phases = []

    class _PhaseRecordingCache:
        supported_call_types = ["acompletion"]
        cache = None

        async def async_add_cache(self, result, dynamic_cache_object=None, **kwargs):
            phases.append(in_post_response_phase())

    async def acompletion(**kwargs):
        return None

    handler = LLMCachingHandler(original_function=acompletion, request_kwargs={}, start_time=datetime.now())
    monkeypatch.setattr(litellm, "cache", _PhaseRecordingCache())

    async def _request():
        await handler.async_set_cache(result=chat_completion_response, original_function=acompletion, kwargs={})
        leaked = in_post_response_phase()
        await asyncio.gather(*_PENDING_CACHE_WRITES)
        return leaked

    assert asyncio.run(_request()) is False, "the phase must not leak into the request task"
    assert phases == [True], "async_add_cache must observe the post-response phase"


@pytest.mark.asyncio
async def test_cache_hit_records_the_looked_up_key_as_the_preset_cache_key(monkeypatch):
    """The spend log for a cache hit must reuse the key the lookup already computed instead of hashing again."""
    import litellm
    from litellm.caching.caching import Cache
    from litellm.types.utils import CallTypes

    async def acompletion(**kwargs):
        return None

    monkeypatch.setattr(litellm, "cache", Cache(type="local"))
    kwargs = {"model": "gpt-5.4", "messages": [{"role": "user", "content": "hello"}], "caching": True}
    await litellm.cache.async_add_cache(
        litellm.ModelResponse(choices=[{"message": {"role": "assistant", "content": "hi"}}]), **kwargs
    )
    handler = LLMCachingHandler(original_function=acompletion, request_kwargs=kwargs, start_time=datetime.now())
    logging_obj = _build_logging_obj(CallTypes.acompletion.value, stream=False)
    logging_obj.async_success_handler = AsyncMock()

    hit = await handler.async_get_cache(
        model="gpt-5.4",
        original_function=acompletion,
        logging_obj=logging_obj,
        start_time=datetime.now(),
        call_type=CallTypes.acompletion.value,
        kwargs=kwargs,
        args=(),
    )

    assert hit is not None and hit.cached_result is not None
    assert handler.preset_cache_key is not None
    assert logging_obj.litellm_params["preset_cache_key"] == handler.preset_cache_key
    assert hit.cached_result._hidden_params["cache_key"] == handler.preset_cache_key


@pytest.mark.asyncio
async def test_text_completion_cache_hit_records_cache_key_in_hidden_params(monkeypatch):
    import litellm
    from litellm.caching.caching import Cache
    from litellm.types.utils import CallTypes

    async def atext_completion(**kwargs):
        return None

    monkeypatch.setattr(litellm, "cache", Cache(type="local"))
    kwargs = {"model": "gpt-5.4", "prompt": "hello", "caching": True}
    await litellm.cache.async_add_cache(
        litellm.TextCompletionResponse(
            id="cached-text-response",
            choices=[litellm.utils.TextChoices(text="cached")],
            model="gpt-5.4",
        ),
        **kwargs,
    )
    handler = LLMCachingHandler(
        original_function=atext_completion,
        request_kwargs=kwargs,
        start_time=datetime.now(),
    )
    logging_obj = _build_logging_obj(CallTypes.atext_completion.value, stream=False)
    logging_obj.async_success_handler = AsyncMock()

    hit = await handler._async_get_cache(
        model="gpt-5.4",
        original_function=atext_completion,
        logging_obj=logging_obj,
        start_time=datetime.now(),
        call_type=CallTypes.atext_completion.value,
        kwargs=kwargs,
        args=(),
    )

    assert hit.cached_result is not None
    assert isinstance(hit.cached_result, litellm.TextCompletionResponse)
    assert handler.preset_cache_key is not None
    assert hit.cached_result.hidden_params.get("cache_key") == handler.preset_cache_key


@pytest.mark.asyncio
async def test_converted_stream_cache_hit_replayed_as_plain_object_logs_at_hit_time(monkeypatch):
    import litellm
    from litellm.caching.caching import Cache
    from litellm.types.utils import CallTypes

    async def aanthropic_messages(**kwargs):
        return None

    monkeypatch.setattr(litellm, "cache", Cache(type="local"))
    kwargs = {
        "model": "claude-sonnet-5",
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": 16,
        "caching": True,
        "stream": False,
        "_websearch_interception_converted_stream": True,
    }
    cached_message = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "content": [{"type": "text", "text": "hi"}],
    }
    await litellm.cache.async_add_cache(cached_message, **kwargs)
    handler = LLMCachingHandler(original_function=aanthropic_messages, request_kwargs=kwargs, start_time=datetime.now())
    logging_obj = _build_logging_obj(CallTypes.aanthropic_messages.value, stream=False)
    logging_obj.async_success_handler = AsyncMock()
    logging_obj.handle_sync_success_callbacks_for_async_calls = MagicMock()

    hit = await handler.async_get_cache(
        model="claude-sonnet-5",
        original_function=aanthropic_messages,
        logging_obj=logging_obj,
        start_time=datetime.now(),
        call_type=CallTypes.aanthropic_messages.value,
        kwargs=kwargs,
        args=(),
    )

    assert hit is not None and hit.cached_result == cached_message
    logging_obj.handle_sync_success_callbacks_for_async_calls.assert_called_once()
    assert logging_obj.handle_sync_success_callbacks_for_async_calls.call_args.kwargs["cache_hit"] is True


@pytest.mark.asyncio
async def test_agentic_loop_followup_cache_hit_with_converted_stream_marker_replays_as_plain_object(monkeypatch):
    import litellm
    from litellm.caching.caching import Cache
    from litellm.types.utils import CallTypes

    async def acompletion(**kwargs):
        return None

    monkeypatch.setattr(litellm, "cache", Cache(type="local"))
    kwargs = {
        "model": "gpt-5.6",
        "messages": [{"role": "user", "content": "run the code"}],
        "caching": True,
        "stream": False,
        "_code_interpreter_interception_converted_stream": True,
        "_agentic_loop_depth": 1,
    }
    await litellm.cache.async_add_cache(
        litellm.ModelResponse(choices=[{"message": {"role": "assistant", "content": "done"}}]), **kwargs
    )
    handler = LLMCachingHandler(original_function=acompletion, request_kwargs=kwargs, start_time=datetime.now())
    logging_obj = _build_logging_obj(CallTypes.acompletion.value, stream=False)
    logging_obj.async_success_handler = AsyncMock()
    logging_obj.handle_sync_success_callbacks_for_async_calls = MagicMock()

    hit = await handler.async_get_cache(
        model="gpt-5.6",
        original_function=acompletion,
        logging_obj=logging_obj,
        start_time=datetime.now(),
        call_type=CallTypes.acompletion.value,
        kwargs=kwargs,
        args=(),
    )

    assert hit is not None and isinstance(hit.cached_result, litellm.ModelResponse)
    assert hit.cached_result.choices[0].message.content == "done"
    logging_obj.handle_sync_success_callbacks_for_async_calls.assert_called_once()
    assert logging_obj.handle_sync_success_callbacks_for_async_calls.call_args.kwargs["cache_hit"] is True


@pytest.mark.asyncio
async def test_partial_embedding_cache_hit_sends_only_misses_and_keeps_input_order(monkeypatch):
    import litellm
    from litellm import CustomLLM
    from litellm.caching.caching import Cache
    from litellm.types.utils import Embedding, EmbeddingResponse

    class RecordingEmbedder(CustomLLM):
        provider_inputs: tuple[tuple[str, ...], ...] = ()

        async def aembedding(self, model, input, model_response, **kwargs) -> EmbeddingResponse:
            self.provider_inputs = (*self.provider_inputs, tuple(input))
            return EmbeddingResponse(
                model=model,
                data=[
                    Embedding(embedding=[float(len(text))], index=idx, object="embedding")
                    for idx, text in enumerate(input)
                ],
            )

    embedder = RecordingEmbedder()
    monkeypatch.setattr(
        litellm, "custom_provider_map", [{"provider": "recording-embedder", "custom_handler": embedder}]
    )
    monkeypatch.setattr(litellm, "provider_list", [*litellm.provider_list, "recording-embedder"])
    monkeypatch.setattr(litellm, "_custom_providers", [*litellm._custom_providers, "recording-embedder"])
    monkeypatch.setattr(litellm, "cache", Cache(type="local"))

    await litellm.aembedding(model="recording-embedder/m", input=["aa", "bbbb"])
    await asyncio.gather(*_PENDING_CACHE_WRITES)
    mixed_input = ["c", "aa", "ddd", "bbbb", "eeeee"]
    response = await litellm.aembedding(model="recording-embedder/m", input=mixed_input)
    await asyncio.gather(*_PENDING_CACHE_WRITES)

    assert embedder.provider_inputs == (("aa", "bbbb"), ("c", "ddd", "eeeee")), embedder.provider_inputs
    assert [item["index"] for item in response.data] == [0, 1, 2, 3, 4]
    assert [item["embedding"] for item in response.data] == [[float(len(text))] for text in mixed_input]
    assert response._hidden_params["cache_hit"] is True, "a partial hit must still be reported as a cache hit"

    repeat = await litellm.aembedding(model="recording-embedder/m", input=mixed_input)

    assert len(embedder.provider_inputs) == 2, embedder.provider_inputs
    assert [item["embedding"] for item in repeat.data] == [[float(len(text))] for text in mixed_input]


def _gemini_echoes_output_dimensionality(respx_mock: respx.MockRouter) -> respx.Route:
    """Gemini answers each request with that request's ``outputDimensionality`` as its embedding."""

    def respond(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "embeddings": [
                    {"values": [float(item["outputDimensionality"])]}
                    for item in json.loads(request.content)["requests"]
                ]
            },
        )

    return respx_mock.post(url__startswith="https://generativelanguage.googleapis.com/").mock(side_effect=respond)


@pytest.mark.asyncio
async def test_a_cached_embedding_is_not_served_to_the_same_input_under_another_extra_body_item(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    import litellm
    from litellm.caching.caching import Cache

    monkeypatch.setattr(litellm, "cache", Cache(type="local"))
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    _gemini_echoes_output_dimensionality(respx_mock)
    extra_body: Final = {"requests": [{"outputDimensionality": 256}, {"outputDimensionality": 128}]}

    async def embed(input: list[str]) -> litellm.EmbeddingResponse:
        response: Final = await litellm.aembedding(
            model="gemini/gemini-embedding-001", input=input, extra_body=extra_body, api_key="k"
        )
        await asyncio.gather(*_PENDING_CACHE_WRITES)
        return response

    first: Final = await embed(["a", "b"])
    swapped: Final = await embed(["b", "a"])
    repeated: Final = await embed(["a", "b"])

    assert [item["embedding"] for item in first.data] == [[256.0], [128.0]]
    assert [item["embedding"] for item in swapped.data] == [[256.0], [128.0]]
    assert [item["embedding"] for item in repeated.data] == [[256.0], [128.0]]
    assert repeated._hidden_params["cache_hit"] is True


@pytest.mark.asyncio
async def test_a_partial_embedding_cache_hit_sends_each_missed_input_with_its_own_extra_body_item(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    import litellm
    from litellm.caching.caching import Cache

    monkeypatch.setattr(litellm, "cache", Cache(type="local"))
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    route: Final = _gemini_echoes_output_dimensionality(respx_mock)
    extra_body: Final = {
        "requests": [{"outputDimensionality": 1}, {"outputDimensionality": 2}, {"outputDimensionality": 3}],
        "taskType": "shared",
    }

    async def embed(input: list[str]) -> litellm.EmbeddingResponse:
        response: Final = await litellm.aembedding(
            model="gemini/gemini-embedding-001", input=input, extra_body=extra_body, api_key="k"
        )
        await asyncio.gather(*_PENDING_CACHE_WRITES)
        return response

    await embed(["cached"])
    partial: Final = await embed(["cached", "first miss", "second miss"])
    repeated: Final = await embed(["cached", "first miss", "second miss"])

    assert [item["embedding"] for item in partial.data] == [[1.0], [2.0], [3.0]]
    assert [item["embedding"] for item in repeated.data] == [[1.0], [2.0], [3.0]]
    assert [
        [(r["content"]["parts"][0]["text"], r["outputDimensionality"], r["taskType"]) for r in body["requests"]]
        for body in (json.loads(call.request.content) for call in route.calls)
    ] == [[("cached", 1, "shared")], [("first miss", 2, "shared"), ("second miss", 3, "shared")]]


@pytest.mark.asyncio
async def test_a_partial_embedding_cache_hit_leaves_extra_body_whole_for_a_provider_without_per_input_items(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import litellm
    from litellm import CustomLLM
    from litellm.caching.caching import Cache
    from litellm.types.utils import Embedding, EmbeddingResponse

    class RecordingEmbedder(CustomLLM):
        provider_calls: tuple[tuple[tuple[str, ...], object], ...] = ()

        async def aembedding(
            self,
            model: str,
            input: list[str],
            model_response: EmbeddingResponse,
            optional_params: Mapping[str, object],
            **kwargs: object,
        ) -> EmbeddingResponse:
            self.provider_calls = (*self.provider_calls, (tuple(input), optional_params["extra_body"]))
            return EmbeddingResponse(
                model=model,
                data=[
                    Embedding(embedding=[float(len(text))], index=idx, object="embedding")
                    for idx, text in enumerate(input)
                ],
            )

    embedder: Final = RecordingEmbedder()
    monkeypatch.setattr(
        litellm, "custom_provider_map", [{"provider": "recording-embedder", "custom_handler": embedder}]
    )
    monkeypatch.setattr(litellm, "provider_list", [*litellm.provider_list, "recording-embedder"])
    monkeypatch.setattr(litellm, "_custom_providers", [*litellm._custom_providers, "recording-embedder"])
    monkeypatch.setattr(litellm, "cache", Cache(type="local"))
    extra_body: Final = {"requests": ["retry", "log"], "instances": [{"region": "eu"}]}

    await litellm.aembedding(model="recording-embedder/m", input=["cached"], extra_body=extra_body)
    await asyncio.gather(*_PENDING_CACHE_WRITES)
    await litellm.aembedding(model="recording-embedder/m", input=["cached", "miss"], extra_body=extra_body)

    assert embedder.provider_calls == ((("cached",), extra_body), (("miss",), extra_body)), embedder.provider_calls


def _embedding_length(item: object) -> float:
    return float(len(item)) if isinstance(item, (str, list)) else 1.0


class _LengthEmbedder(CustomLLM):
    def __init__(self) -> None:
        super().__init__()
        self.provider_calls: tuple[object, ...] = ()

    def _respond(self, model: str, input: Sequence[object]) -> EmbeddingResponse:
        self.provider_calls = (*self.provider_calls, input)
        items: Final = input if isinstance(input, list) else [input]
        return EmbeddingResponse(
            model=model,
            data=[
                Embedding(embedding=[_embedding_length(item)], index=idx, object="embedding")
                for idx, item in enumerate(items)
            ],
        )

    def embedding(
        self,
        model: str,
        input: Sequence[object],
        model_response: EmbeddingResponse,
        print_verbose: Callable[[object], object],
        logging_obj: LiteLLMLogging,
        optional_params: Mapping[str, object],
        api_key: str | None = None,
        api_base: str | None = None,
        timeout: float | httpx.Timeout | None = None,
        litellm_params: Mapping[str, object] | None = None,
    ) -> EmbeddingResponse:
        return self._respond(model, input)

    async def aembedding(
        self,
        model: str,
        input: Sequence[object],
        model_response: EmbeddingResponse,
        print_verbose: Callable[[object], object],
        logging_obj: LiteLLMLogging,
        optional_params: Mapping[str, object],
        api_key: str | None = None,
        api_base: str | None = None,
        timeout: float | httpx.Timeout | None = None,
        litellm_params: Mapping[str, object] | None = None,
    ) -> EmbeddingResponse:
        return self._respond(model, input)


class _QueuedLoggingExecutor:
    def __init__(self) -> None:
        self.jobs: Final[list[Callable[[], object]]] = []

    def submit(self, fn: Callable[..., object], /, *args: object, **kwargs: object) -> None:
        self.jobs.append(lambda: fn(*args, **kwargs))

    def drain(self) -> None:
        while self.jobs:
            self.jobs.pop(0)()


class _SuccessRecorder(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.cache_hits: Final[list[object]] = []

    def log_success_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        self.cache_hits.append(kwargs.get("cache_hit"))


_EMBEDDER_MODEL: Final = "length-embedder/m"


@pytest.fixture
def length_embedder(monkeypatch: pytest.MonkeyPatch) -> _LengthEmbedder:
    embedder: Final = _LengthEmbedder()
    monkeypatch.setattr(litellm, "custom_provider_map", [{"provider": "length-embedder", "custom_handler": embedder}])
    monkeypatch.setattr(litellm, "provider_list", [*litellm.provider_list, "length-embedder"])
    monkeypatch.setattr(litellm, "_custom_providers", [*litellm._custom_providers, "length-embedder"])
    monkeypatch.setattr(litellm, "cache", Cache(type=LiteLLMCacheType.LOCAL))
    return embedder


@pytest.fixture
def queued_logging(
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[tuple[_QueuedLoggingExecutor, _SuccessRecorder]]:
    logging_executor: Final = _QueuedLoggingExecutor()
    recorder: Final = _SuccessRecorder()
    monkeypatch.setattr(litellm.utils, "executor", logging_executor)
    monkeypatch.setattr(litellm.litellm_core_utils.litellm_logging, "executor", logging_executor)
    monkeypatch.setattr(litellm, "callbacks", [recorder])
    try:
        yield logging_executor, recorder
    finally:
        logging_executor.drain()


async def _warm_per_input_entries_and_settle_logging(logging_executor: _QueuedLoggingExecutor) -> None:
    await litellm.aembedding(model=_EMBEDDER_MODEL, input=["aa", "bbbb"])
    await asyncio.gather(*_PENDING_CACHE_WRITES)
    await drain_logging_tasks()
    await GLOBAL_LOGGING_WORKER.flush()
    logging_executor.drain()


def _rewrite_stored_embeddings(
    monkeypatch: pytest.MonkeyPatch, rewrite: Callable[[dict[str, object]], dict[str, object]]
) -> None:
    store: Final = litellm.cache.cache.cache_dict
    monkeypatch.setattr(
        litellm.cache.cache,
        "cache_dict",
        {key: {**entry, "response": rewrite(dict(entry["response"]))} for key, entry in store.items()},
    )


_KNOWN_STORED_ENTRY: Final = MappingProxyType(
    {"embedding": [4.0], "index": 2, "model": "stored-model", "prompt_tokens": 3, "prompt_tokens_details": None}
)
_COUNTED: Final = object()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "stored, expected_vector, expected_model, expected_tokens, expected_details",
    [
        pytest.param({}, [4.0], "stored-model", 3, None, id="stored-tokens"),
        pytest.param({"prompt_tokens": 0}, [4.0], "stored-model", 0, None, id="stored-zero-tokens"),
        pytest.param({"prompt_tokens": None}, [4.0], "stored-model", _COUNTED, None, id="no-stored-tokens"),
        pytest.param({"model": None}, [4.0], _EMBEDDER_MODEL, 3, None, id="no-stored-model"),
        pytest.param({"embedding": "AACAQA=="}, "AACAQA==", "stored-model", 3, None, id="base64-vector"),
        pytest.param(
            {"prompt_tokens_details": {"text_tokens": 3}},
            [4.0],
            "stored-model",
            3,
            PromptTokensDetailsWrapper(text_tokens=3),
            id="stored-details",
        ),
        pytest.param(
            {"prompt_tokens_details": {"text_tokens": 0}},
            [4.0],
            "stored-model",
            3,
            PromptTokensDetailsWrapper(text_tokens=0),
            id="zero-details",
        ),
        pytest.param({"prompt_tokens_details": {}}, [4.0], "stored-model", 3, None, id="empty-details"),
        pytest.param(
            {"prompt_tokens_details": {"text_tokens": "not a count"}},
            [4.0],
            "stored-model",
            3,
            None,
            id="invalid-details",
        ),
    ],
)
async def test_sync_embedding_serves_the_entry_a_batch_aembedding_stored_like_aembedding_does(
    length_embedder: _LengthEmbedder,
    monkeypatch: pytest.MonkeyPatch,
    stored: dict[str, object],
    expected_vector: object,
    expected_model: str,
    expected_tokens: object,
    expected_details: PromptTokensDetailsWrapper | None,
) -> None:
    await litellm.aembedding(model=_EMBEDDER_MODEL, input=["aa", "bbbb"])
    await asyncio.gather(*_PENDING_CACHE_WRITES)
    _rewrite_stored_embeddings(monkeypatch, lambda entry: {**entry, **_KNOWN_STORED_ENTRY, **stored})

    sync_hit: Final = litellm.embedding(model=_EMBEDDER_MODEL, input="bbbb")
    async_hit: Final = await litellm.aembedding(model=_EMBEDDER_MODEL, input="bbbb")

    prompt_tokens: Final = (
        token_counter(text="bbbb", count_response_tokens=True) if expected_tokens is _COUNTED else expected_tokens
    )
    assert length_embedder.provider_calls == (["aa", "bbbb"],), length_embedder.provider_calls
    assert sync_hit._hidden_params["cache_hit"] is True
    assert [(item["index"], item["embedding"]) for item in sync_hit.data] == [(0, expected_vector)]
    assert sync_hit.model == expected_model
    assert sync_hit.usage.prompt_tokens == prompt_tokens
    assert sync_hit.usage.total_tokens == prompt_tokens
    assert sync_hit.usage.completion_tokens == 0
    assert sync_hit.usage.prompt_tokens_details == expected_details
    assert [(item["index"], item["embedding"]) for item in async_hit.data] == [(0, expected_vector)]
    assert (async_hit.model, async_hit.usage.prompt_tokens, async_hit.usage.prompt_tokens_details) == (
        expected_model,
        prompt_tokens,
        expected_details,
    )


@pytest.mark.asyncio
async def test_sync_embedding_per_input_hit_carries_the_metadata_of_a_full_response_hit(
    length_embedder: _LengthEmbedder,
) -> None:
    await litellm.aembedding(model=_EMBEDDER_MODEL, input=["aa", "bbbb"])
    await asyncio.gather(*_PENDING_CACHE_WRITES)
    litellm.embedding(model=_EMBEDDER_MODEL, input="x")

    per_input_hit: Final = litellm.embedding(model=_EMBEDDER_MODEL, input="bbbb", litellm_call_id="per-input-hit")
    full_response_hit: Final = litellm.embedding(model=_EMBEDDER_MODEL, input="x", litellm_call_id="full-response-hit")

    assert len(length_embedder.provider_calls) == 2, length_embedder.provider_calls
    assert set(per_input_hit._hidden_params) == set(full_response_hit._hidden_params)
    assert (per_input_hit._hidden_params["litellm_call_id"], full_response_hit._hidden_params["litellm_call_id"]) == (
        "per-input-hit",
        "full-response-hit",
    )
    assert per_input_hit._hidden_params["litellm_model_name"] == _EMBEDDER_MODEL
    assert per_input_hit._hidden_params["cache_hit"] is True
    assert (per_input_hit._response_ms is None, full_response_hit._response_ms is None) == (False, False)


@pytest.mark.asyncio
async def test_sync_embedding_hit_on_a_per_input_entry_logs_success_once(
    length_embedder: _LengthEmbedder, queued_logging: tuple[_QueuedLoggingExecutor, _SuccessRecorder]
) -> None:
    logging_executor, recorder = queued_logging
    await _warm_per_input_entries_and_settle_logging(logging_executor)
    assert recorder.cache_hits == [None], recorder.cache_hits

    litellm.embedding(model=_EMBEDDER_MODEL, input="bbbb")
    logging_executor.drain()

    assert recorder.cache_hits == [None, True], recorder.cache_hits


@pytest.mark.asyncio
async def test_sync_embedding_returns_a_cached_detail_entry_as_is_without_logging_a_hit(
    length_embedder: _LengthEmbedder,
    monkeypatch: pytest.MonkeyPatch,
    queued_logging: tuple[_QueuedLoggingExecutor, _SuccessRecorder],
) -> None:
    logging_executor, recorder = queued_logging
    await _warm_per_input_entries_and_settle_logging(logging_executor)
    assert recorder.cache_hits == [None], recorder.cache_hits
    _rewrite_stored_embeddings(monkeypatch, lambda entry: {**entry, "detail": "stored error"})

    returned: Final = litellm.embedding(model=_EMBEDDER_MODEL, input="bbbb")
    logging_executor.drain()

    assert isinstance(returned, dict), returned
    assert (returned["detail"], returned["embedding"]) == ("stored error", [4.0])
    assert len(length_embedder.provider_calls) == 1, length_embedder.provider_calls
    assert recorder.cache_hits == [None], recorder.cache_hits


@pytest.mark.asyncio
async def test_sync_embedding_no_store_still_reads_a_per_input_entry(length_embedder: _LengthEmbedder) -> None:
    await litellm.aembedding(model=_EMBEDDER_MODEL, input=["aa", "bbbb"])
    await asyncio.gather(*_PENDING_CACHE_WRITES)

    hit: Final = litellm.embedding(model=_EMBEDDER_MODEL, input="bbbb", cache={"no-store": True})

    assert len(length_embedder.provider_calls) == 1, length_embedder.provider_calls
    assert hit._hidden_params["cache_hit"] is True
    assert [(item["index"], item["embedding"]) for item in hit.data] == [(0, [4.0])]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "rewrite",
    [
        pytest.param(lambda entry: {k: v for k, v in entry.items() if k != "format_version"}, id="no-format-version"),
        pytest.param(
            lambda entry: {**entry, "format_version": EMBEDDING_CACHE_FORMAT_VERSION - 1}, id="older-format-version"
        ),
        pytest.param(lambda entry: {**entry, "embedding": None}, id="no-vector"),
        pytest.param(lambda entry: {**entry, "embedding": {"not": "a vector"}}, id="malformed-vector"),
    ],
)
async def test_sync_embedding_refetches_an_unusable_per_input_entry(
    length_embedder: _LengthEmbedder,
    monkeypatch: pytest.MonkeyPatch,
    rewrite: Callable[[dict[str, object]], dict[str, object]],
) -> None:
    await litellm.aembedding(model=_EMBEDDER_MODEL, input=["aa", "bbbb"])
    await asyncio.gather(*_PENDING_CACHE_WRITES)
    _rewrite_stored_embeddings(monkeypatch, rewrite)

    fetched: Final = litellm.embedding(model=_EMBEDDER_MODEL, input="bbbb")
    repeated: Final = litellm.embedding(model=_EMBEDDER_MODEL, input="bbbb")

    assert len(length_embedder.provider_calls) == 2, length_embedder.provider_calls
    assert [item["embedding"] for item in fetched.data] == [[4.0]]
    assert repeated._hidden_params["cache_hit"] is True
    assert [item["embedding"] for item in repeated.data] == [[4.0]]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "stored_tokens, expected_tokens",
    [pytest.param(None, 0, id="no-stored-tokens"), pytest.param(5, 5, id="stored-tokens")],
)
async def test_sync_embedding_serves_a_single_token_array_from_its_per_input_entry(
    length_embedder: _LengthEmbedder,
    monkeypatch: pytest.MonkeyPatch,
    stored_tokens: int | None,
    expected_tokens: int,
) -> None:
    await litellm.aembedding(model=_EMBEDDER_MODEL, input=[[1, 2, 3], [4, 5]])
    await asyncio.gather(*_PENDING_CACHE_WRITES)
    _rewrite_stored_embeddings(monkeypatch, lambda entry: {**entry, "prompt_tokens": stored_tokens})

    hit: Final = litellm.embedding(model=_EMBEDDER_MODEL, input=[4, 5])

    assert len(length_embedder.provider_calls) == 1, length_embedder.provider_calls
    assert hit._hidden_params["cache_hit"] is True
    assert [(item["index"], item["embedding"]) for item in hit.data] == [(0, [2.0])]
    assert (hit.usage.prompt_tokens, hit.usage.total_tokens, hit.usage.completion_tokens) == (
        expected_tokens,
        expected_tokens,
        0,
    )


@pytest.mark.asyncio
async def test_sync_embedding_does_not_serve_one_per_input_vector_for_several_inputs(
    length_embedder: _LengthEmbedder,
) -> None:
    several_inputs: Final = [[1, 2], [3, 4]]
    await litellm.aembedding(model=_EMBEDDER_MODEL, input=[several_inputs])
    await asyncio.gather(*_PENDING_CACHE_WRITES)

    fetched: Final = litellm.embedding(model=_EMBEDDER_MODEL, input=several_inputs)

    assert len(length_embedder.provider_calls) == 2, length_embedder.provider_calls
    assert [item["embedding"] for item in fetched.data] == [[2.0], [2.0]]


@pytest.mark.parametrize("request_input", [pytest.param("x", id="string"), pytest.param(["a", "bb"], id="list")])
def test_sync_embedding_full_response_cache_hits_are_unchanged(
    length_embedder: _LengthEmbedder, request_input: object
) -> None:
    fetched: Final = litellm.embedding(model=_EMBEDDER_MODEL, input=request_input)
    hit: Final = litellm.embedding(model=_EMBEDDER_MODEL, input=request_input)

    assert len(length_embedder.provider_calls) == 1, length_embedder.provider_calls
    assert hit._hidden_params["cache_hit"] is True
    assert [(item["index"], item["embedding"]) for item in hit.data] == [
        (item["index"], item["embedding"]) for item in fetched.data
    ]
    assert hit.model == fetched.model
    assert hit.usage.prompt_tokens == fetched.usage.prompt_tokens


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "controls",
    [pytest.param({"cache": {"no-cache": True}}, id="no-cache"), pytest.param({"caching": False}, id="caching-off")],
)
async def test_sync_embedding_cache_controls_still_skip_a_per_input_entry(
    length_embedder: _LengthEmbedder, controls: dict[str, object]
) -> None:
    await litellm.aembedding(model=_EMBEDDER_MODEL, input=["aa", "bbbb"])
    await asyncio.gather(*_PENDING_CACHE_WRITES)

    fetched: Final = litellm.embedding(model=_EMBEDDER_MODEL, input="bbbb", **controls)

    assert len(length_embedder.provider_calls) == 2, length_embedder.provider_calls
    assert fetched._hidden_params.get("cache_hit") is not True
    assert [item["embedding"] for item in fetched.data] == [[4.0]]


class _FixedEntryCache(InMemoryCache):
    def __init__(self, entry: object) -> None:
        super().__init__()
        self.entry: Final = entry

    def get_cache(self, key: str, **kwargs: object) -> object:
        return self.entry


def _valid_per_input_entry() -> dict[str, object]:
    return {
        "embedding": [4.0],
        "index": 1,
        "object": "embedding",
        "model": "stored-model",
        "prompt_tokens": 3,
        "prompt_tokens_details": None,
        "format_version": EMBEDDING_CACHE_FORMAT_VERSION,
    }


def _legacy_per_input_entry() -> dict[str, object]:
    return {k: v for k, v in _valid_per_input_entry().items() if k != "format_version"}


@pytest.mark.parametrize(
    "make_entry",
    [
        pytest.param(lambda: UserDict(_valid_per_input_entry()), id="user-dict-current"),
        pytest.param(lambda: UserDict(_legacy_per_input_entry()), id="user-dict-legacy"),
        pytest.param(lambda: MappingProxyType(_valid_per_input_entry()), id="mapping-proxy-current"),
        pytest.param(lambda: MappingProxyType(_legacy_per_input_entry()), id="mapping-proxy-legacy"),
    ],
)
def test_sync_embedding_returns_a_non_dict_mapping_from_a_custom_cache_unchanged(
    length_embedder: _LengthEmbedder, monkeypatch: pytest.MonkeyPatch, make_entry: Callable[[], object]
) -> None:
    stored: Final = make_entry()
    monkeypatch.setattr(litellm.cache, "cache", _FixedEntryCache(stored))

    returned: Final = litellm.embedding(model=_EMBEDDER_MODEL, input="bbbb")

    assert returned is stored
    assert length_embedder.provider_calls == ()


@pytest.mark.parametrize(
    "make_entry",
    [
        pytest.param(_valid_per_input_entry, id="dict"),
        pytest.param(lambda: OrderedDict(_valid_per_input_entry()), id="dict-subclass"),
    ],
)
def test_sync_embedding_expands_a_dict_per_input_entry_from_a_custom_cache(
    length_embedder: _LengthEmbedder, monkeypatch: pytest.MonkeyPatch, make_entry: Callable[[], dict[str, object]]
) -> None:
    monkeypatch.setattr(litellm.cache, "cache", _FixedEntryCache(make_entry()))

    hit: Final = litellm.embedding(model=_EMBEDDER_MODEL, input="bbbb")

    assert length_embedder.provider_calls == ()
    assert isinstance(hit, EmbeddingResponse)
    assert hit._hidden_params["cache_hit"] is True
    assert [(item["index"], item["embedding"]) for item in hit.data] == [(0, [4.0])]
    assert (hit.model, hit.usage.prompt_tokens) == ("stored-model", 3)


def test_sync_embedding_refetches_a_legacy_dict_per_input_entry_from_a_custom_cache(
    length_embedder: _LengthEmbedder, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm.cache, "cache", _FixedEntryCache(_legacy_per_input_entry()))

    fetched: Final = litellm.embedding(model=_EMBEDDER_MODEL, input="bbbb")

    assert len(length_embedder.provider_calls) == 1, length_embedder.provider_calls
    assert [item["embedding"] for item in fetched.data] == [[4.0]]


@pytest.mark.asyncio
async def test_response_cache_lookup_and_write_declare_the_llm_response_target(monkeypatch):
    """Both the lookup and the write run under ``service_target("llm_response")`` so the
    datastore spans they issue read ``redis.get llm_response`` / ``redis.set llm_response``
    rather than by the cache method name."""
    seen: dict[str, str | None] = {}

    class _TargetRecordingCache:
        supported_call_types = ["acompletion"]
        cache = None

        def get_cache_key(self, **kwargs):
            return "k"

        def supports_async(self):
            return True

        async def async_get_cache(self, **kwargs):
            seen["get"] = current_service_target()
            return None

        async def async_add_cache(self, result, dynamic_cache_object=None, **kwargs):
            seen["set"] = current_service_target()

    async def acompletion(**kwargs):
        return None

    handler = LLMCachingHandler(original_function=acompletion, request_kwargs={}, start_time=datetime.now())
    monkeypatch.setattr(litellm, "cache", _TargetRecordingCache())

    await handler.async_get_cache(
        model="gpt-3.5-turbo",
        original_function=acompletion,
        logging_obj=MagicMock(),
        start_time=datetime.now(),
        call_type=CallTypes.acompletion.value,
        kwargs={"messages": [{"role": "user", "content": "hi"}]},
    )
    await handler.async_set_cache(result=chat_completion_response, original_function=acompletion, kwargs={})
    await asyncio.gather(*_PENDING_CACHE_WRITES)

    assert seen == {"get": "llm_response", "set": "llm_response"}
    assert current_service_target() is None


def _completion_logging_obj(call_type: str) -> LiteLLMLogging:
    return LiteLLMLogging(
        litellm_call_id=str(uuid.uuid4()),
        call_type=call_type,
        model="gpt-3.5-turbo",
        messages=[],
        function_id=str(uuid.uuid4()),
        stream=False,
        start_time=_FIXED_START,
    )


_FIXED_START = datetime(2026, 1, 1)


def _unique_messages() -> list[dict[str, str]]:
    return [{"role": "user", "content": f"no choices {uuid.uuid4()}"}]


async def aanthropic_messages(**kwargs: object) -> None:
    return None


def _responses_api_response_without_output() -> ResponsesAPIResponse:
    return ResponsesAPIResponse(
        id=f"resp_{uuid.uuid4()}", created_at=0, status="incomplete", model="gpt-4o", object="response", output=[]
    )


def _anthropic_message_without_content() -> dict[str, object]:
    return {
        "id": f"msg_{uuid.uuid4()}",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-5",
        "content": [],
    }


def _responses_api_response_missing_output() -> ResponsesAPIResponse:
    return ResponsesAPIResponse.model_construct(
        id=f"resp_{uuid.uuid4()}", created_at=0, status="incomplete", model="gpt-4o", object="response"
    )


def _anthropic_message_with_null_content() -> dict[str, object]:
    return {
        "id": f"msg_{uuid.uuid4()}",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-5",
        "content": None,
    }


def _anthropic_message_missing_content() -> dict[str, object]:
    return {"id": f"msg_{uuid.uuid4()}", "type": "message", "role": "assistant", "model": "claude-sonnet-5"}


def _anthropic_message_with_only_an_empty_text_block() -> dict[str, object]:
    return {
        "id": f"msg_{uuid.uuid4()}",
        "type": "message",
        "role": "assistant",
        "model": "gemini/gemini-3.8-flash",
        "content": [{"type": "text", "text": ""}],
    }


def _anthropic_message_with_only_a_whitespace_text_block() -> dict[str, object]:
    return {**_anthropic_message_with_only_an_empty_text_block(), "content": [{"type": "text", "text": "\n\n"}]}


def _empty_reply_with_provider_metadata(provider_specific_fields: dict[str, object]) -> ModelResponse:
    return litellm.ModelResponse(
        choices=[
            litellm.Choices(message=litellm.Message(content="", provider_specific_fields=provider_specific_fields))
        ]
    )


def _anthropic_stream_without_content_blocks() -> dict[str, object]:
    return {
        CACHED_STREAM_EVENTS_KEY: [
            'event: message_start\ndata: {"type": "message_start", "message": {"id": "msg_1", "content": []}}\n\n',
            'event: message_delta\ndata: {"type": "message_delta", "delta": {"stop_reason": "end_turn"}}\n\n',
            'event: message_stop\ndata: {"type": "message_stop"}\n\n',
        ]
    }


def _anthropic_sse_event(payload: dict[str, object]) -> str:
    return f"event: {payload['type']}\ndata: {json.dumps(payload)}\n\n"


def _anthropic_stream_with_only_empty_blocks(*blocks_and_deltas: dict[str, object]) -> dict[str, object]:
    return {
        CACHED_STREAM_EVENTS_KEY: [
            'event: message_start\ndata: {"type": "message_start", "message": {"id": "msg_1", "content": []}}\n\n',
            *(_anthropic_sse_event(event) for event in blocks_and_deltas),
            'event: content_block_stop\ndata: {"type": "content_block_stop", "index": 0}\n\n',
            'event: message_delta\ndata: {"type": "message_delta", "delta": {"stop_reason": "end_turn"}}\n\n',
            'event: message_stop\ndata: {"type": "message_stop"}\n\n',
        ]
    }


EmptyResult = ModelResponse | TextCompletionResponse | ResponsesAPIResponse | dict[str, object]
EmptyResponseCase = tuple[EmptyResult, Callable[..., Awaitable[object]], str, dict[str, object]]


def _empty_response_cases() -> list[EmptyResponseCase]:
    return [
        (
            litellm.ModelResponse(choices=[]),
            litellm.acompletion,
            CallTypes.acompletion.value,
            {"messages": _unique_messages()},
        ),
        (
            litellm.TextCompletionResponse(choices=[]),
            litellm.atext_completion,
            CallTypes.atext_completion.value,
            {"prompt": str(uuid.uuid4())},
        ),
        (
            _responses_api_response_without_output(),
            aresponses,
            CallTypes.aresponses.value,
            {"input": str(uuid.uuid4())},
        ),
        (
            _responses_api_response_missing_output(),
            aresponses,
            CallTypes.aresponses.value,
            {"input": str(uuid.uuid4())},
        ),
        (
            _anthropic_message_without_content(),
            aanthropic_messages,
            CallTypes.aanthropic_messages.value,
            {"messages": _unique_messages(), "max_tokens": 16},
        ),
        (
            _anthropic_message_with_null_content(),
            aanthropic_messages,
            CallTypes.aanthropic_messages.value,
            {"messages": _unique_messages(), "max_tokens": 16},
        ),
        (
            _anthropic_message_missing_content(),
            aanthropic_messages,
            CallTypes.aanthropic_messages.value,
            {"messages": _unique_messages(), "max_tokens": 16},
        ),
        (
            _anthropic_message_with_only_an_empty_text_block(),
            aanthropic_messages,
            CallTypes.aanthropic_messages.value,
            {"messages": _unique_messages(), "max_tokens": 16},
        ),
        (
            _empty_reply_with_provider_metadata({"thought_signatures": ["c2lnbmF0dXJl"]}),
            litellm.acompletion,
            CallTypes.acompletion.value,
            {"messages": _unique_messages()},
        ),
        (
            _empty_reply_with_provider_metadata({"continuation_token": "dG9rZW4="}),
            litellm.acompletion,
            CallTypes.acompletion.value,
            {"messages": _unique_messages()},
        ),
        (
            _anthropic_stream_without_content_blocks(),
            aanthropic_messages,
            CallTypes.aanthropic_messages.value,
            {"messages": _unique_messages(), "max_tokens": 16, "stream": True},
        ),
        (
            _anthropic_stream_with_only_empty_blocks(
                {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
            ),
            aanthropic_messages,
            CallTypes.aanthropic_messages.value,
            {"messages": _unique_messages(), "max_tokens": 16, "stream": True},
        ),
        (
            _anthropic_stream_with_only_empty_blocks(
                {
                    "type": "content_block_start",
                    "index": 0,
                    "content_block": {"type": "text", "text": "", "citations": None},
                },
                {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": ""}},
            ),
            aanthropic_messages,
            CallTypes.aanthropic_messages.value,
            {"messages": _unique_messages(), "max_tokens": 16, "stream": True},
        ),
        (
            _anthropic_stream_with_only_empty_blocks(
                {
                    "type": "content_block_start",
                    "index": 0,
                    "content_block": {"type": "text", "text": "", "citations": []},
                },
            ),
            aanthropic_messages,
            CallTypes.aanthropic_messages.value,
            {"messages": _unique_messages(), "max_tokens": 16, "stream": True},
        ),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("empty_result, original_function, call_type, kwargs", _empty_response_cases())
async def test_async_set_cache_skips_response_without_output(
    empty_result: EmptyResult,
    original_function: Callable[..., Awaitable[object]],
    call_type: str,
    kwargs: dict[str, object],
):
    setup_cache()
    handler = LLMCachingHandler(original_function=original_function, request_kwargs={}, start_time=_FIXED_START)

    await handler.async_set_cache(result=empty_result, original_function=original_function, kwargs=kwargs)
    await asyncio.gather(*_PENDING_CACHE_WRITES)

    assert await litellm.cache.async_get_cache(**kwargs) is None
    lookup = await handler.async_get_cache(
        model="gpt-3.5-turbo",
        original_function=original_function,
        logging_obj=_completion_logging_obj(call_type),
        start_time=_FIXED_START,
        call_type=call_type,
        kwargs=kwargs,
    )
    assert lookup.cached_result is None


@pytest.mark.asyncio
@pytest.mark.parametrize("empty_result, original_function, call_type, kwargs", _empty_response_cases())
async def test_async_get_cache_treats_stored_response_without_output_as_miss(
    empty_result: EmptyResult,
    original_function: Callable[..., Awaitable[object]],
    call_type: str,
    kwargs: dict[str, object],
):
    setup_cache()
    stored = empty_result.model_dump_json() if hasattr(empty_result, "model_dump_json") else empty_result
    await litellm.cache.async_add_cache(stored, **kwargs)
    assert await litellm.cache.async_get_cache(**kwargs) is not None

    handler = LLMCachingHandler(original_function=original_function, request_kwargs={}, start_time=_FIXED_START)
    lookup = await handler.async_get_cache(
        model="gpt-3.5-turbo",
        original_function=original_function,
        logging_obj=_completion_logging_obj(call_type),
        start_time=_FIXED_START,
        call_type=call_type,
        kwargs=kwargs,
    )
    assert lookup.cached_result is None


def _chat_reply(content: str) -> ModelResponse:
    return litellm.ModelResponse(choices=[litellm.Choices(message=litellm.Message(content=content))])


def _text_completion_fill(text: str) -> TextCompletionResponse:
    return litellm.TextCompletionResponse(choices=[litellm.utils.TextChoices(text=text)])


def _replies_that_look_empty_but_carry_output() -> list[EmptyResponseCase]:
    return [
        (
            _chat_reply("\n\nParis\n"),
            litellm.acompletion,
            CallTypes.acompletion.value,
            {"messages": _unique_messages()},
        ),
        (_chat_reply("\n\n"), litellm.acompletion, CallTypes.acompletion.value, {"messages": _unique_messages()}),
        (
            _anthropic_message_with_only_a_whitespace_text_block(),
            aanthropic_messages,
            CallTypes.aanthropic_messages.value,
            {"messages": _unique_messages(), "max_tokens": 16},
        ),
        (
            _anthropic_stream_with_only_empty_blocks(
                {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
                {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "\n\n"}},
            ),
            aanthropic_messages,
            CallTypes.aanthropic_messages.value,
            {"messages": _unique_messages(), "max_tokens": 16, "stream": True},
        ),
        (
            _text_completion_fill("    "),
            litellm.atext_completion,
            CallTypes.atext_completion.value,
            {"prompt": str(uuid.uuid4())},
        ),
        (
            _text_completion_fill(""),
            litellm.atext_completion,
            CallTypes.atext_completion.value,
            {"prompt": str(uuid.uuid4())},
        ),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "result, original_function, call_type, kwargs",
    _replies_that_look_empty_but_carry_output(),
    ids=[
        "chat-padded",
        "chat-whitespace",
        "messages-whitespace",
        "messages-stream-whitespace",
        "text-completion-indent",
        "text-completion-empty-fill",
    ],
)
async def test_async_set_cache_keeps_whitespace_replies_and_text_completion_fills(
    result: EmptyResult,
    original_function: Callable[..., Awaitable[object]],
    call_type: str,
    kwargs: dict[str, object],
):
    setup_cache()
    handler: Final = LLMCachingHandler(original_function=original_function, request_kwargs={}, start_time=_FIXED_START)

    await handler.async_set_cache(result=result, original_function=original_function, kwargs=kwargs)
    await asyncio.gather(*_PENDING_CACHE_WRITES)
    lookup: Final = await handler.async_get_cache(
        model="gpt-3.5-turbo",
        original_function=original_function,
        logging_obj=_completion_logging_obj(call_type),
        start_time=_FIXED_START,
        call_type=call_type,
        kwargs=kwargs,
    )

    assert lookup.cached_result is not None


@pytest.mark.asyncio
async def test_async_get_cache_heals_stored_completion_without_choices():
    setup_cache()
    handler = LLMCachingHandler(original_function=litellm.acompletion, request_kwargs={}, start_time=_FIXED_START)
    kwargs = {"messages": _unique_messages()}
    poisoned = litellm.ModelResponse(
        choices=[], usage=litellm.Usage(prompt_tokens=7, completion_tokens=0, total_tokens=7)
    )
    await litellm.cache.async_add_cache(poisoned.model_dump_json(), **kwargs)
    assert await litellm.cache.async_get_cache(**kwargs) is not None

    async def lookup():
        return await handler.async_get_cache(
            model="gpt-3.5-turbo",
            original_function=litellm.acompletion,
            logging_obj=_completion_logging_obj(CallTypes.acompletion.value),
            start_time=_FIXED_START,
            call_type=CallTypes.acompletion.value,
            kwargs=kwargs,
        )

    assert (await lookup()).cached_result is None

    await handler.async_set_cache(result=chat_completion_response, original_function=litellm.acompletion, kwargs=kwargs)
    await asyncio.gather(*_PENDING_CACHE_WRITES)
    healed = (await lookup()).cached_result
    assert healed is not None
    assert healed.choices[0].message.content == chat_completion_response.choices[0].message.content


@pytest.mark.parametrize("explicit_nulls", [False, True])
@pytest.mark.asyncio
async def test_async_cache_preserves_presence_of_provider_optional_fields(explicit_nulls: bool) -> None:
    setup_cache()
    handler: Final = LLMCachingHandler(
        original_function=litellm.acompletion, request_kwargs={}, start_time=_FIXED_START
    )
    kwargs: Final = {"model": "gpt-4o", "messages": _unique_messages(), "caching": True}
    message: Final = {"role": "assistant", "content": "cache response"} | ({"refusal": None} if explicit_nulls else {})
    choice: Final = {"index": 0, "finish_reason": "stop", "message": message} | (
        {"logprobs": None} if explicit_nulls else {}
    )
    response_payload: Final = {
        "id": "cache-field-round-trip",
        "object": "chat.completion",
        "created": 1,
        "model": "gpt-4o",
        "choices": [choice],
        **({"system_fingerprint": None} if explicit_nulls else {}),
    }
    response: Final = ModelResponse.model_validate(response_payload)
    await handler.async_set_cache(result=response, original_function=litellm.acompletion, kwargs=kwargs)
    await asyncio.gather(*_PENDING_CACHE_WRITES)
    lookup: Final = await handler.async_get_cache(
        model="gpt-4o",
        original_function=litellm.acompletion,
        logging_obj=_completion_logging_obj(CallTypes.acompletion.value),
        start_time=_FIXED_START,
        call_type=CallTypes.acompletion.value,
        kwargs=kwargs,
    )
    cached_response: Final = lookup.cached_result
    assert isinstance(cached_response, ModelResponse)
    original_body: Final = model_dump_with_preserved_fields(response)
    cached_body: Final = model_dump_with_preserved_fields(cached_response)
    assert ("system_fingerprint" in original_body) is explicit_nulls
    assert ("system_fingerprint" in cached_body) is explicit_nulls
    original_choices: Final = cast(list[dict[str, object]], original_body["choices"])
    cached_choices: Final = cast(list[dict[str, object]], cached_body["choices"])
    original_message: Final = cast(dict[str, object], original_choices[0]["message"])
    cached_message: Final = cast(dict[str, object], cached_choices[0]["message"])
    assert ("refusal" in original_message) is explicit_nulls
    assert ("refusal" in cached_message) is explicit_nulls
    assert original_choices[0].get("logprobs") == cached_choices[0].get("logprobs")


_WEATHER_TOOL_CALL: Final = {
    "id": "toolu_1",
    "type": "function",
    "function": {"name": "get_weather", "arguments": "{}"},
}


def _tool_call_and_text_response(tool_call_finish_reason: str) -> ModelResponse:
    return ModelResponse.model_validate(
        {
            "id": f"chatcmpl-{uuid.uuid4()}",
            "object": "chat.completion",
            "created": 1,
            "model": "claude-sonnet-4-5",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": tool_call_finish_reason,
                    "message": {"role": "assistant", "content": None, "tool_calls": [_WEATHER_TOOL_CALL]},
                },
                {"index": 1, "finish_reason": "stop", "message": {"role": "assistant", "content": "sunny"}},
            ],
        }
    )


_STORED_FINISH_REASONS: Final = ("stop", "tool_calls", "length")


@pytest.mark.parametrize("tool_call_finish_reason", _STORED_FINISH_REASONS)
def test_sync_cache_hit_returns_the_stored_finish_reasons(
    monkeypatch: pytest.MonkeyPatch, tool_call_finish_reason: str
) -> None:
    monkeypatch.setattr(litellm, "cache", Cache(type=LiteLLMCacheType.LOCAL))
    handler: Final = LLMCachingHandler(original_function=completion, request_kwargs={}, start_time=_FIXED_START)
    kwargs: Final = {"model": "claude-sonnet-4-5", "messages": _unique_messages(), "caching": True}

    handler.sync_set_cache(result=_tool_call_and_text_response(tool_call_finish_reason), kwargs=kwargs)
    lookup: Final = handler.sync_get_cache(
        model="claude-sonnet-4-5",
        original_function=completion,
        logging_obj=_completion_logging_obj(CallTypes.completion.value),
        start_time=_FIXED_START,
        call_type=CallTypes.completion.value,
        kwargs=kwargs,
    )

    cached_response: Final = lookup.cached_result
    assert isinstance(cached_response, ModelResponse)
    assert [choice.finish_reason for choice in cached_response.choices] == [tool_call_finish_reason, "stop"]


@pytest.mark.parametrize("tool_call_finish_reason", _STORED_FINISH_REASONS)
@pytest.mark.asyncio
async def test_async_cache_hit_returns_the_stored_finish_reasons(
    monkeypatch: pytest.MonkeyPatch, tool_call_finish_reason: str
) -> None:
    monkeypatch.setattr(litellm, "cache", Cache(type=LiteLLMCacheType.LOCAL))
    handler: Final = LLMCachingHandler(
        original_function=litellm.acompletion, request_kwargs={}, start_time=_FIXED_START
    )
    kwargs: Final = {"model": "claude-sonnet-4-5", "messages": _unique_messages(), "caching": True}

    await handler.async_set_cache(
        result=_tool_call_and_text_response(tool_call_finish_reason),
        original_function=litellm.acompletion,
        kwargs=kwargs,
    )
    await asyncio.gather(*_PENDING_CACHE_WRITES)
    lookup: Final = await handler.async_get_cache(
        model="claude-sonnet-4-5",
        original_function=litellm.acompletion,
        logging_obj=_completion_logging_obj(CallTypes.acompletion.value),
        start_time=_FIXED_START,
        call_type=CallTypes.acompletion.value,
        kwargs=kwargs,
    )

    cached_response: Final = lookup.cached_result
    assert isinstance(cached_response, ModelResponse)
    assert [choice.finish_reason for choice in cached_response.choices] == [tool_call_finish_reason, "stop"]


def _cached_tool_call_choice(stored_finish_reason: Mapping[str, object]) -> dict[str, object]:
    return {
        "index": 0,
        "message": {"role": "assistant", "content": None, "tool_calls": [_WEATHER_TOOL_CALL]},
    } | dict(stored_finish_reason)


_STORED_AND_LEGACY_FINISH_REASONS: Final = pytest.mark.parametrize(
    ("stored_finish_reason", "replayed_finish_reason"),
    [
        ({"finish_reason": "stop"}, "stop"),
        ({"finish_reason": "tool_calls"}, "tool_calls"),
        ({"finish_reason": "length"}, "length"),
        ({"finish_reason": None}, "tool_calls"),
        ({}, "tool_calls"),
        ({"finish_reason": None, "finish_details": "stop"}, "tool_calls"),
        ({"finish_details": "stop"}, "tool_calls"),
        ({"finish_reason": None, "finish_details": "length"}, "length"),
    ],
    ids=[
        "stored-stop",
        "stored-tool-calls",
        "stored-length",
        "stored-null",
        "missing",
        "null-with-finish-details-stop",
        "missing-with-finish-details-stop",
        "null-with-finish-details-length",
    ],
)


def _cached_tool_call_completion(stored_finish_reason: Mapping[str, object]) -> dict[str, object]:
    return {
        "id": "chatcmpl-stored-finish-reason",
        "object": "chat.completion",
        "created": 1,
        "model": "claude-sonnet-4-5",
        "choices": [_cached_tool_call_choice(stored_finish_reason)],
    }


@pytest.mark.parametrize(
    ("original_function", "call_type"),
    [
        (completion, CallTypes.completion.value),
        (litellm.acompletion, CallTypes.acompletion.value),
        (responses, CallTypes.responses.value),
        (aresponses, CallTypes.aresponses.value),
    ],
)
@_STORED_AND_LEGACY_FINISH_REASONS
@pytest.mark.asyncio
async def test_cached_stream_replay_keeps_a_stored_finish_reason_and_derives_a_missing_one(
    original_function: Callable[..., object],
    call_type: str,
    stored_finish_reason: Mapping[str, object],
    replayed_finish_reason: str,
) -> None:
    handler: Final = LLMCachingHandler(original_function=original_function, request_kwargs={}, start_time=_FIXED_START)

    replay: Final = handler._convert_cached_result_to_model_response(
        cached_result=_cached_tool_call_completion(stored_finish_reason),
        call_type=call_type,
        kwargs={"model": "claude-sonnet-4-5", "stream": True, "messages": _unique_messages()},
        logging_obj=_completion_logging_obj(call_type),
        model="claude-sonnet-4-5",
        args=(),
    )

    assert isinstance(replay, CustomStreamWrapper)
    chunks: Final = [chunk async for chunk in replay] if call_type.startswith("a") else list(replay)
    finish_reasons: Final = [chunk.choices[0].finish_reason for chunk in chunks if chunk.choices[0].finish_reason]
    assert finish_reasons == [replayed_finish_reason]
    rebuilt: Final = litellm.stream_chunk_builder(chunks)
    assert isinstance(rebuilt, ModelResponse)
    assert rebuilt.choices[0].finish_reason == replayed_finish_reason


@pytest.mark.parametrize(
    ("original_function", "call_type"),
    [(completion, CallTypes.completion.value), (responses, CallTypes.responses.value)],
)
@_STORED_AND_LEGACY_FINISH_REASONS
def test_cached_chat_completion_keeps_a_stored_finish_reason_and_derives_a_missing_one(
    original_function: Callable[..., object],
    call_type: str,
    stored_finish_reason: Mapping[str, object],
    replayed_finish_reason: str,
) -> None:
    handler: Final = LLMCachingHandler(original_function=original_function, request_kwargs={}, start_time=_FIXED_START)

    result: Final = handler._convert_cached_result_to_model_response(
        cached_result=_cached_tool_call_completion(stored_finish_reason),
        call_type=call_type,
        kwargs={"model": "claude-sonnet-4-5", "stream": False, "messages": _unique_messages()},
        logging_obj=_completion_logging_obj(call_type),
        model="claude-sonnet-4-5",
        args=(),
    )

    assert isinstance(result, ModelResponse)
    assert result.choices[0].finish_reason == replayed_finish_reason


@pytest.mark.parametrize(
    ("original_function", "call_type"),
    [(completion, CallTypes.completion.value), (litellm.acompletion, CallTypes.acompletion.value)],
)
@pytest.mark.asyncio
async def test_cached_stream_rejects_a_response_without_choices(
    original_function: Callable[..., object], call_type: str
) -> None:
    handler: Final = LLMCachingHandler(original_function=original_function, request_kwargs={}, start_time=_FIXED_START)
    replay: Final = handler._convert_cached_result_to_model_response(
        cached_result={"id": "chatcmpl-missing-choices", "model": "claude-sonnet-4-5"},
        call_type=call_type,
        kwargs={"model": "claude-sonnet-4-5", "stream": True, "messages": _unique_messages()},
        logging_obj=_completion_logging_obj(call_type),
        model="claude-sonnet-4-5",
        args=(),
    )

    assert isinstance(replay, CustomStreamWrapper)
    if call_type == CallTypes.acompletion.value:
        with pytest.raises(MidStreamFallbackError, match="no 'choices'") as async_error:
            await anext(replay)
        assert isinstance(async_error.value.original_exception, litellm.APIError)
    else:
        with pytest.raises(MidStreamFallbackError, match="no 'choices'") as sync_error:
            next(replay)
        assert isinstance(sync_error.value.original_exception, litellm.APIError)


def test_sync_set_cache_skips_response_without_output():
    setup_cache()
    handler = LLMCachingHandler(original_function=completion, request_kwargs={}, start_time=_FIXED_START)
    kwargs = {"messages": _unique_messages()}

    handler.sync_set_cache(result=litellm.ModelResponse(choices=[]), kwargs=kwargs)

    assert litellm.cache.get_cache(**kwargs) is None
    lookup = handler.sync_get_cache(
        model="gpt-3.5-turbo",
        original_function=completion,
        logging_obj=_completion_logging_obj(CallTypes.completion.value),
        start_time=_FIXED_START,
        call_type=CallTypes.completion.value,
        kwargs=kwargs,
    )
    assert lookup.cached_result is None


def test_sync_get_cache_heals_stored_completion_without_choices():
    setup_cache()
    handler = LLMCachingHandler(original_function=completion, request_kwargs={}, start_time=_FIXED_START)
    kwargs = {"messages": _unique_messages()}
    litellm.cache.add_cache(litellm.ModelResponse(choices=[]).model_dump_json(), **kwargs)
    assert litellm.cache.get_cache(**kwargs) is not None

    def lookup():
        return handler.sync_get_cache(
            model="gpt-3.5-turbo",
            original_function=completion,
            logging_obj=_completion_logging_obj(CallTypes.completion.value),
            start_time=_FIXED_START,
            call_type=CallTypes.completion.value,
            kwargs=kwargs,
        )

    assert lookup().cached_result is None

    handler.sync_set_cache(result=chat_completion_response, kwargs=kwargs)
    healed = lookup().cached_result
    assert healed is not None
    assert healed.choices[0].message.content == chat_completion_response.choices[0].message.content


@pytest.mark.asyncio
async def test_acompletion_after_a_response_without_choices_calls_the_provider_again():
    setup_cache()
    messages = _unique_messages()

    first = await litellm.acompletion(
        model="gpt-4o", messages=messages, mock_response=litellm.ModelResponse(choices=[]), caching=True
    )
    await asyncio.gather(*_PENDING_CACHE_WRITES)
    assert first.choices == []

    second = await litellm.acompletion(model="gpt-4o", messages=messages, mock_response="hi", caching=True)
    assert second.choices[0].message.content == "hi"
    assert second.hidden_params.get("cache_hit") is not True


def _stream_chunk(choices: list[StreamingChoices]) -> ModelResponseStream:
    return ModelResponseStream(
        id="chatcmpl-stream", created=0, model="gpt-4o", object="chat.completion.chunk", choices=choices
    )


def _closing_chunk_without_output() -> ModelResponseStream:
    return _stream_chunk([StreamingChoices(finish_reason="stop", index=0, delta=Delta())])


def _closing_chunk_with_only_a_thought_signature() -> ModelResponseStream:
    return _stream_chunk(
        [
            StreamingChoices(
                finish_reason="stop",
                index=0,
                delta=Delta(content="", provider_specific_fields={"thought_signatures": ["c2lnbmF0dXJl"]}),
            )
        ]
    )


def _cached_content(cached: object) -> object:
    assert cached is not None
    stored = cached if isinstance(cached, dict) else json.loads(cached)
    return stored["choices"][0]["message"]["content"]


def _content_chunk(content: str) -> ModelResponseStream:
    return _stream_chunk([StreamingChoices(index=0, delta=Delta(content=content, role="assistant"))])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "closing_chunk",
    [_closing_chunk_without_output(), _closing_chunk_with_only_a_thought_signature()],
    ids=["no-delta", "only-a-thought-signature"],
)
async def test_async_streamed_answer_without_output_is_never_cached(closing_chunk: ModelResponseStream):
    setup_cache()
    kwargs = {"model": "gpt-4o", "messages": _unique_messages()}
    handler = LLMCachingHandler(original_function=litellm.acompletion, request_kwargs=kwargs, start_time=_FIXED_START)

    await handler.add_streaming_response_to_cache(closing_chunk)
    await asyncio.gather(*_PENDING_CACHE_WRITES)

    assert litellm.cache.get_cache(**kwargs) is None


@pytest.mark.asyncio
async def test_async_streamed_answer_with_content_is_cached():
    setup_cache()
    kwargs = {"model": "gpt-4o", "messages": _unique_messages()}
    handler = LLMCachingHandler(original_function=litellm.acompletion, request_kwargs=kwargs, start_time=_FIXED_START)

    await handler.add_streaming_response_to_cache(_content_chunk("hi"))
    await handler.add_streaming_response_to_cache(_closing_chunk_without_output())
    await asyncio.gather(*_PENDING_CACHE_WRITES)

    assert _cached_content(litellm.cache.get_cache(**kwargs)) == "hi"


def _streamed_text_completion_closing_chunk(text: str) -> TextCompletionResponse:
    return litellm.TextCompletionResponse(choices=[litellm.utils.TextChoices(text=text, finish_reason="stop")])


@pytest.mark.asyncio
@pytest.mark.parametrize("text, cached", [("", False), ("    ", True)], ids=["empty", "indent"])
async def test_async_streamed_text_completion_is_cached_only_with_text(text: str, cached: bool):
    setup_cache()
    kwargs = {"model": "gpt-3.5-turbo-instruct", "prompt": str(uuid.uuid4())}
    handler = LLMCachingHandler(
        original_function=litellm.atext_completion, request_kwargs=kwargs, start_time=_FIXED_START
    )

    await handler.add_streaming_response_to_cache(_streamed_text_completion_closing_chunk(text))
    await asyncio.gather(*_PENDING_CACHE_WRITES)

    assert (litellm.cache.get_cache(**kwargs) is not None) is cached


def test_sync_streamed_answer_without_output_is_never_cached():
    setup_cache()
    kwargs = {"model": "gpt-4o", "messages": _unique_messages()}
    handler = LLMCachingHandler(original_function=completion, request_kwargs=kwargs, start_time=_FIXED_START)

    handler.sync_add_streaming_response_to_cache(_closing_chunk_without_output())

    assert litellm.cache.get_cache(**kwargs) is None


def test_sync_streamed_answer_with_content_is_cached():
    setup_cache()
    kwargs = {"model": "gpt-4o", "messages": _unique_messages()}
    handler = LLMCachingHandler(original_function=completion, request_kwargs=kwargs, start_time=_FIXED_START)

    handler.sync_add_streaming_response_to_cache(_content_chunk("hi"))
    handler.sync_add_streaming_response_to_cache(_closing_chunk_without_output())

    assert _cached_content(litellm.cache.get_cache(**kwargs)) == "hi"


@pytest.mark.asyncio
async def test_async_get_cache_forgets_the_worker_copy_of_a_stored_response_without_output():
    setup_cache()
    handler = LLMCachingHandler(original_function=litellm.acompletion, request_kwargs={}, start_time=_FIXED_START)
    handler.dual_cache = DualCache(in_memory_cache=InMemoryCache())
    kwargs = {"messages": _unique_messages()}
    key = litellm.cache.get_cache_key(**kwargs)
    poisoned = litellm.ModelResponse(choices=[]).model_dump_json()
    await handler.dual_cache.async_set_cache(key, {"timestamp": _FIXED_START.timestamp(), "response": poisoned})
    assert await handler.dual_cache.async_get_cache(key) is not None

    lookup = await handler.async_get_cache(
        model="gpt-3.5-turbo",
        original_function=litellm.acompletion,
        logging_obj=_completion_logging_obj(CallTypes.acompletion.value),
        start_time=_FIXED_START,
        call_type=CallTypes.acompletion.value,
        kwargs=kwargs,
    )

    assert lookup.cached_result is None
    assert await handler.dual_cache.async_get_cache(key) is None


@pytest.mark.asyncio
@pytest.mark.parametrize(("enabled", "ttl", "hit"), [(False, None, False), (True, 5, False), (True, 15, True)])
async def test_embedding_cache_lookup_applies_scoped_policy(
    monkeypatch: pytest.MonkeyPatch, enabled: bool, ttl: int | None, hit: bool
) -> None:
    from litellm.constants import SEMANTIC_CACHE_POLICY_KEY
    from litellm.types.semantic_cache import SemanticCacheParams, SemanticCachePolicy

    monkeypatch.setattr(time, "time", lambda: 100.0)
    cache: Final = Cache(type=LiteLLMCacheType.LOCAL)
    monkeypatch.setattr(litellm, "cache", cache)
    handler: Final = LLMCachingHandler(original_function=aembedding, request_kwargs={}, start_time=_FIXED_START)
    model: Final = "openai/text-embedding-3-small"
    kwargs: Final = {"model": model, "input": ["a red bus"], "caching": True}
    await cache.async_add_cache_pipeline(
        EmbeddingResponse(model=model, data=[Embedding(embedding=[0.1, 0.2], index=0, object="embedding")]),
        **kwargs,
    )
    monkeypatch.setattr(time, "time", lambda: 110.0)
    logging_obj: Final = LiteLLMLogging(
        litellm_call_id="embedding-cache-test",
        call_type=CallTypes.aembedding.value,
        model=model,
        messages=[],
        function_id="embedding-cache-test",
        stream=False,
        start_time=_FIXED_START,
    )
    policy: Final = SemanticCachePolicy(scope="team", params=SemanticCacheParams(enabled=enabled, ttl=ttl))
    result: Final = await handler.async_get_cache(
        model=model,
        original_function=aembedding,
        logging_obj=logging_obj,
        start_time=_FIXED_START,
        call_type=CallTypes.aembedding.value,
        kwargs={**kwargs, "cache": {SEMANTIC_CACHE_POLICY_KEY: policy}},
    )

    assert bool(result.embedding_all_elements_cache_hit) is hit


@pytest.mark.asyncio
async def test_async_get_cache_partial_hit_keeps_file_block_items_uncached() -> None:
    setup_cache()
    fixed_start: Final = datetime(2026, 1, 1)
    caching_handler: Final = LLMCachingHandler(original_function=aembedding, request_kwargs={}, start_time=fixed_start)
    model: Final = "gemini/gemini-embedding-2-preview"
    logging_obj: Final = LiteLLMLogging(
        litellm_call_id=str(uuid.uuid4()),
        call_type=CallTypes.aembedding.value,
        model=model,
        messages=[],
        function_id=str(uuid.uuid4()),
        stream=False,
        start_time=fixed_start,
    )
    await caching_handler.async_set_cache(
        result=EmbeddingResponse(model=model, data=[Embedding(embedding=[0.1, 0.2], index=0, object="embedding")]),
        original_function=aembedding,
        kwargs={"model": model, "input": ["a red bus"], "caching": True},
    )
    clip_block: Final = {
        "type": "file",
        "file": {
            "file_data": "data:video/mp4;base64,AAAA",
            "format": "video/mp4",
            "video_metadata": {"fps": 1, "start_offset": "0s", "end_offset": "1s"},
        },
        "detail": "left for the provider transformation to judge",
    }

    cached_response: Final = await caching_handler.async_get_cache(
        model=model,
        original_function=aembedding,
        logging_obj=logging_obj,
        start_time=fixed_start,
        call_type=CallTypes.aembedding.value,
        kwargs={"model": model, "input": [clip_block, "a red bus"], "caching": True},
    )

    assert cached_response.embedding_all_elements_cache_hit is False
    assert cached_response.embedding_uncached_input == [clip_block]
    assert cached_response.final_embedding_cached_response is not None
    assert cached_response.final_embedding_cached_response.data[1].embedding == [0.1, 0.2]
    assert cached_response.final_embedding_cached_response.data[0] is None


def test_handle_kwargs_input_answers_400_for_a_single_object_input() -> None:
    caching_handler: Final = LLMCachingHandler(
        original_function=aembedding, request_kwargs={}, start_time=datetime(2026, 1, 1)
    )
    clip_block: Final = {"type": "file", "file": {"file_data": "data:video/mp4;base64,AAAA"}}
    with pytest.raises(litellm.BadRequestError, match="string or a list"):
        caching_handler.handle_kwargs_input_list_or_str(
            {"model": "gemini/gemini-embedding-2-preview", "custom_llm_provider": "gemini", "input": clip_block}
        )


@pytest.mark.asyncio
async def test_async_get_cache_answers_400_for_a_single_object_embedding_input() -> None:
    setup_cache()
    fixed_start: Final = datetime(2026, 1, 1)
    caching_handler: Final = LLMCachingHandler(original_function=aembedding, request_kwargs={}, start_time=fixed_start)
    model: Final = "gemini/gemini-embedding-2-preview"
    logging_obj: Final = LiteLLMLogging(
        litellm_call_id=str(uuid.uuid4()),
        call_type=CallTypes.aembedding.value,
        model=model,
        messages=[],
        function_id=str(uuid.uuid4()),
        stream=False,
        start_time=fixed_start,
    )
    clip_block: Final = {"type": "file", "file": {"file_data": "data:video/mp4;base64,AAAA"}}

    with pytest.raises(litellm.BadRequestError, match="string or a list"):
        await caching_handler.async_get_cache(
            model=model,
            original_function=aembedding,
            logging_obj=logging_obj,
            start_time=fixed_start,
            call_type=CallTypes.aembedding.value,
            kwargs={"model": model, "custom_llm_provider": "gemini", "input": clip_block, "caching": True},
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("internal", [False, True])
async def test_a_cache_hit_inside_an_internal_sub_call_is_free_and_fires_no_callbacks_of_its_own(
    monkeypatch: pytest.MonkeyPatch, internal: bool
):
    cache: Final = Cache(type="local")
    monkeypatch.setattr(litellm, "cache", cache)
    kwargs: Final = {"model": "gpt-5.4", "messages": [{"role": "user", "content": "hello"}], "caching": True}
    cache.add_cache(
        result=litellm.ModelResponse(
            model="gpt-5.4",
            choices=[litellm.Choices(message=litellm.Message(role="assistant", content="hi"))],
            usage=litellm.Usage(prompt_tokens=1000, completion_tokens=500, total_tokens=1500),
        ),
        **kwargs,
    )
    async_logging: Final = _build_logging_obj(CallTypes.acompletion.value, stream=False)
    async_logging.async_success_handler = AsyncMock()
    async_logging.handle_sync_success_callbacks_for_async_calls = MagicMock()
    sync_logging: Final = _build_logging_obj(CallTypes.completion.value, stream=False)
    sync_logging.handle_sync_cache_hit_success_callbacks = MagicMock()

    with internal_sub_call() if internal else nullcontext():
        async_hit: Final = await LLMCachingHandler(
            original_function=litellm.acompletion, request_kwargs=kwargs, start_time=_FIXED_START
        ).async_get_cache(
            model="gpt-5.4",
            original_function=litellm.acompletion,
            logging_obj=async_logging,
            start_time=_FIXED_START,
            call_type=CallTypes.acompletion.value,
            kwargs=kwargs,
            args=(),
        )
        sync_hit: Final = LLMCachingHandler(
            original_function=completion, request_kwargs=kwargs, start_time=_FIXED_START
        ).sync_get_cache(
            model="gpt-5.4",
            original_function=completion,
            logging_obj=sync_logging,
            start_time=_FIXED_START,
            call_type=CallTypes.completion.value,
            kwargs=kwargs,
        )

    assert async_hit is not None and async_hit.cached_result is not None
    assert sync_hit.cached_result is not None
    assert async_hit.cached_result._hidden_params.get("response_cost") == 0.0
    assert sync_hit.cached_result._hidden_params.get("response_cost") == 0.0
    assert async_logging.async_success_handler.called is not internal
    assert async_logging.handle_sync_success_callbacks_for_async_calls.called is not internal
    assert sync_logging.handle_sync_cache_hit_success_callbacks.called is not internal


@pytest.fixture
def clamping_response_cache(monkeypatch: pytest.MonkeyPatch) -> Cache:
    cache: Final = Cache(type=LiteLLMCacheType.LOCAL)
    monkeypatch.setattr(litellm, "cache", cache)
    monkeypatch.setattr(litellm, "modify_params", True)
    return cache


@pytest.mark.asyncio
@pytest.mark.parametrize("call_async", [True, False], ids=["acompletion", "completion"])
@pytest.mark.parametrize(
    "first_request_controls",
    [{}, {"cache": {"no-cache": True}}],
    ids=["first_request_reads_the_cache", "first_request_skips_the_cache_read"],
)
async def test_a_repeat_of_a_request_whose_max_tokens_was_clamped_is_served_from_the_cache(
    clamping_response_cache: Cache, call_async: bool, first_request_controls: Mapping[str, object]
) -> None:
    model: Final = "gpt-5.6"
    max_output_tokens: Final = litellm.get_model_info(model)["max_output_tokens"]
    assert max_output_tokens is not None
    request: Final = {
        "model": model,
        "messages": [{"role": "user", "content": f"clamped {uuid.uuid4()}"}],
        "max_tokens": max_output_tokens * 10,
        "mock_response": "fresh",
    }

    async def send(controls: Mapping[str, object]) -> ModelResponse:
        if call_async:
            return await litellm.acompletion(**request, **controls)
        return litellm.completion(**request, **controls)

    first: Final = await send(first_request_controls)
    await asyncio.gather(*_PENDING_CACHE_WRITES)
    repeat: Final = await send({})

    assert repeat.id == first.id


class _OriginalResponseRecorder(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.cache_hit_original_responses: Final[list[object]] = []

    def log_success_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        if kwargs.get("cache_hit"):
            self.cache_hit_original_responses.append(kwargs.get("original_response"))


def test_sync_cached_stream_keeps_response_text_out_of_original_response(monkeypatch: pytest.MonkeyPatch) -> None:
    logging_executor: Final = _QueuedLoggingExecutor()
    recorder: Final = _OriginalResponseRecorder()
    monkeypatch.setattr(litellm.utils, "executor", logging_executor)
    monkeypatch.setattr(litellm.litellm_core_utils.litellm_logging, "executor", logging_executor)
    monkeypatch.setattr(litellm.litellm_core_utils.streaming_handler, "executor", logging_executor)
    monkeypatch.setattr(litellm, "callbacks", [recorder])
    monkeypatch.setattr(litellm, "cache", Cache(type=LiteLLMCacheType.LOCAL))

    def streamed_text() -> str:
        chunks: Final = litellm.completion(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": "what is the code word?"}],
            mock_response="the code word is ZEBRA",
            caching=True,
            stream=True,
            turn_off_message_logging=True,
        )
        text: Final = "".join(chunk.choices[0].delta.content or "" for chunk in chunks)
        logging_executor.drain()
        return text

    from_provider: Final = streamed_text()
    from_cache: Final = streamed_text()

    assert from_cache == from_provider == "the code word is ZEBRA"
    assert len(recorder.cache_hit_original_responses) == 1, recorder.cache_hit_original_responses
    assert "ZEBRA" not in str(recorder.cache_hit_original_responses[0]), recorder.cache_hit_original_responses


class _MaskingGuardrail(CustomGuardrail):
    pass


def _cached_reply_with_logprobs() -> dict[str, object]:
    token: Final = {"token": "Yes", "logprob": -0.1, "bytes": None, "top_logprobs": []}
    choice: Final = {
        "index": 0,
        "finish_reason": "stop",
        "message": {"role": "assistant", "content": "Yes"},
        "logprobs": {"content": [token], "refusal": None},
    }
    return {"id": "chatcmpl-1", "created": 1, "model": "gpt-4o-mini", "object": "chat.completion", "choices": [choice]}


def _replayed_logprob_tokens(cached_reply: dict[str, object]) -> list[str]:
    handler: Final = LLMCachingHandler(original_function=completion, request_kwargs={}, start_time=datetime.now())
    logging_obj: Final = LiteLLMLogging(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        call_type="completion",
        start_time=datetime.now(),
        litellm_call_id="1",
        function_id="1",
    )
    stream: Final = handler._convert_cached_stream_response(
        cached_result=cached_reply,
        call_type="completion",
        logging_obj=logging_obj,
        model="gpt-4o-mini",
        stored_model_prefix=None,
    )
    choices: Final = chain.from_iterable(chunk.choices for chunk in stream)
    entries: Final = chain.from_iterable(
        getattr(getattr(choice, "logprobs", None), "content", None) or () for choice in choices
    )
    return [entry.token for entry in entries]


def _stream_rebuilt_reply() -> ModelResponse:
    logprobs: Final = RebuiltStreamLogprobs(
        content=[ChatCompletionTokenLogprob(token="Yes", logprob=-0.1, bytes=None, top_logprobs=[])]
    )
    return ModelResponse(
        id="chatcmpl-1",
        model="gpt-4o-mini",
        choices=[Choices(finish_reason="stop", index=0, message=Message(content="Yes"), logprobs=logprobs)],
    )


def test_stream_rebuilt_logprobs_are_cached_outside_the_response_an_older_proxy_replays() -> None:
    cache: Final = Cache(type=LiteLLMCacheType.LOCAL)
    request: Final = {"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "hi"}], "stream": True}

    cache.add_cache(_stream_rebuilt_reply(), **request)

    entry: Final = cache.cache.get_cache(cache.get_cache_key(**request))
    assert json.loads(entry["response"])["choices"][0]["logprobs"] is None, (
        "an older proxy sends every logprob in the response on its first chunk, ahead of its stream guardrail"
    )
    hit: Final = cache.get_cache(**request)
    assert [token["token"] for token in hit["choices"][0]["logprobs"]["content"]] == ["Yes"]


def test_reply_whose_logprobs_pass_the_memory_limit_is_still_cached_without_them() -> None:
    request: Final = {"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "hi"}], "stream": True}
    cache: Final = Cache(type=LiteLLMCacheType.LOCAL)
    cache.add_cache(_stream_rebuilt_reply(), **request)
    whole: Final = cache.cache.get_cache(cache.get_cache_key(**request))
    without_logprobs: Final = {name: value for name, value in whole.items() if name != "litellm_stream_logprobs"}

    small_cache: Final = Cache(type=LiteLLMCacheType.LOCAL)
    small_cache.cache = InMemoryCache(max_size_per_item=content_size_kb(without_logprobs), size_kb=content_size_kb)
    small_cache.add_cache(_stream_rebuilt_reply(), **request)

    hit: Final = small_cache.get_cache(**request)
    assert hit["choices"][0]["message"]["content"] == "Yes"
    assert hit["choices"][0]["logprobs"] is None


def test_cached_reply_replayed_as_a_stream_keeps_its_logprobs(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "callbacks", [])

    assert _replayed_logprob_tokens(_cached_reply_with_logprobs()) == ["Yes"]


def test_cached_reply_replayed_as_a_stream_has_no_logprobs_while_a_guardrail_is_registered(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "callbacks", [_MaskingGuardrail(guardrail_name="mask")])
    cached_reply: Final = _cached_reply_with_logprobs()

    assert _replayed_logprob_tokens(cached_reply) == []
    assert cached_reply == _cached_reply_with_logprobs(), "the cached entry itself is left as it was read"


class _VectorCountingTextRenders(list[float]):
    def __init__(self, values: list[float]) -> None:
        super().__init__(values)
        self.text_renders = 0

    def __repr__(self) -> str:
        self.text_renders += 1
        return super().__repr__()


class _StoreHoldingOneEmbeddingEntry(InMemoryCache):
    def __init__(self, entry: dict[str, object]) -> None:
        super().__init__()
        self._entry: Final = entry

    def get_cache(self, key: str, **kwargs: object) -> object:
        return self._entry


def test_sync_embedding_cache_hit_renders_each_cached_vector_to_text_once(monkeypatch: pytest.MonkeyPatch) -> None:
    vector: Final = _VectorCountingTextRenders([0.25, 0.5])
    cache: Final = Cache(type=LiteLLMCacheType.LOCAL)
    cache.cache = _StoreHoldingOneEmbeddingEntry(
        {
            "object": "list",
            "model": "text-embedding-3-small",
            "data": [{"object": "embedding", "index": 0, "embedding": vector}],
            "usage": {"prompt_tokens": 1, "total_tokens": 1},
        }
    )
    monkeypatch.setattr(litellm, "cache", cache)
    monkeypatch.setattr(litellm, "callbacks", [])

    hit: Final = embedding(model="text-embedding-3-small", input=["hello"], caching=True)

    assert hit._hidden_params["cache_hit"] is True
    assert hit.data[0]["embedding"] is vector
    assert vector.text_renders == 1, f"a sync cache hit turned the cached vector into text {vector.text_renders} times"


@pytest.mark.asyncio
async def test_cached_async_text_completion_stream_replays_text_completion_chunks(monkeypatch) -> None:
    monkeypatch.setattr(litellm, "cache", Cache(type="local"))
    request: Final = {
        "model": "gpt-3.5-turbo-instruct",
        "prompt": f"count upward {uuid.uuid4()}",
        "mock_response": "four, five, six",
        "stream": True,
        "caching": True,
    }

    async def streamed_text() -> tuple[list[str], str]:
        chunks: Final = [chunk async for chunk in await litellm.atext_completion(**request)]
        return (
            sorted({chunk.object for chunk in chunks}),
            "".join(chunk.choices[0].text or "" for chunk in chunks),
        )

    async def stream_is_cached() -> None:
        while not litellm.cache.cache.cache_dict:
            await asyncio.sleep(0)

    miss: Final = await streamed_text()
    await asyncio.wait_for(stream_is_cached(), timeout=5)
    hit: Final = await streamed_text()

    assert miss == (["text_completion"], "four, five, six")
    assert hit == miss


@pytest.mark.asyncio
async def test_cached_async_text_completion_stream_keeps_cache_headers_and_logs_a_dropped_hit(monkeypatch) -> None:
    from litellm.integrations.custom_logger import CustomLogger
    from litellm.proxy.common_request_processing import _bill_partial_streamed_spend_on_disconnect

    class _CacheHits(CustomLogger):
        def __init__(self) -> None:
            super().__init__()
            self.cache_hits: Final[list[object]] = []

        async def async_log_success_event(self, kwargs, response_obj, start_time, end_time) -> None:
            self.cache_hits.append(kwargs.get("cache_hit"))

    logged: Final = _CacheHits()
    monkeypatch.setattr(litellm, "cache", Cache(type="local"))
    monkeypatch.setattr(litellm, "callbacks", [logged])
    request: Final = {
        "model": "gpt-3.5-turbo-instruct",
        "prompt": f"count upward {uuid.uuid4()}",
        "mock_response": "four, five, six",
        "stream": True,
        "caching": True,
    }

    async def stream_is_cached() -> None:
        while not litellm.cache.cache.cache_dict:
            await asyncio.sleep(0)

    async def miss_is_logged() -> None:
        while not logged.cache_hits:
            await asyncio.sleep(0.01)

    _ = [chunk async for chunk in await litellm.atext_completion(**request)]
    await asyncio.wait_for(stream_is_cached(), timeout=5)
    await asyncio.wait_for(miss_is_logged(), timeout=5)

    hit: Final = await litellm.atext_completion(**request)
    first_chunk: Final = await hit.__anext__()
    logged_on_disconnect: Final = await _bill_partial_streamed_spend_on_disconnect(
        {"litellm_logging_obj": hit.completion_stream.logging_obj}, hit
    )

    assert first_chunk.object == "text_completion"
    assert hit._hidden_params["cache_key"]
    assert logged_on_disconnect is True
    assert logged.cache_hits == [False, True]


def test_sync_cache_hit_that_fails_to_convert_keeps_the_cached_entry_in_original_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    entry_with_unreadable_usage: Final = {
        "object": "list",
        "model": "text-embedding-3-small",
        "data": [{"object": "embedding", "index": 0, "embedding": [0.25, 0.5]}],
        "usage": "not a usage object",
    }
    cache: Final = Cache(type=LiteLLMCacheType.LOCAL)
    cache.cache = _StoreHoldingOneEmbeddingEntry(entry_with_unreadable_usage)
    monkeypatch.setattr(litellm, "cache", cache)
    logging_obj: Final = LiteLLMLogging(
        model="text-embedding-3-small",
        messages=[],
        stream=False,
        call_type="embedding",
        start_time=datetime.now(),
        litellm_call_id="failed-conversion",
        function_id="failed-conversion",
    )
    handler: Final = LLMCachingHandler(original_function=embedding, request_kwargs={}, start_time=datetime.now())

    with pytest.raises(Exception, match="Invalid response object"):
        handler.sync_get_cache(
            model="text-embedding-3-small",
            original_function=embedding,
            logging_obj=logging_obj,
            start_time=datetime.now(),
            call_type="embedding",
            kwargs={"model": "text-embedding-3-small", "input": ["hello"], "caching": True},
        )

    assert logging_obj.model_call_details["original_response"] == str(entry_with_unreadable_usage)


def _answered_response(tools: list[dict[str, object]]) -> ResponsesAPIResponse:
    return ResponsesAPIResponse(
        id=f"resp_{uuid.uuid4()}",
        created_at=0,
        status="completed",
        model="gpt-4o",
        object="response",
        output=[
            {
                "type": "message",
                "id": "msg_1",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": "ok", "annotations": []}],
            }
        ],
        tools=tools,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "requested_tools, drop_params, answered_tools, stored",
    [
        pytest.param([{"type": "web_search"}], True, [], False, id="search dropped"),
        pytest.param([{"type": "web_search_preview"}], True, [], False, id="preview search dropped"),
        pytest.param(
            [{"type": "web_search"}, {"type": "function", "name": "f"}],
            True,
            [{"type": "function", "name": "f"}],
            False,
            id="search dropped and function kept",
        ),
        pytest.param(({"type": "web_search"},), True, [], False, id="search dropped from a tuple of tools"),
        pytest.param([{"type": "web_search"}], True, [{"type": "web_search"}], True, id="search kept"),
        pytest.param([{"type": "web_search"}], False, [], True, id="drop_params off"),
        pytest.param([{"type": "function", "name": "f"}], True, [], True, id="no search requested"),
    ],
)
@pytest.mark.parametrize("is_async", [True, False])
async def test_response_answered_without_the_web_search_drop_params_dropped_is_never_cached(
    requested_tools: Sequence[dict[str, object]],
    drop_params: bool,
    answered_tools: list[dict[str, object]],
    stored: bool,
    is_async: bool,
):
    setup_cache()
    kwargs: Final[dict[str, object]] = {
        "model": "bedrock-group",
        "input": f"search question {uuid.uuid4()}",
        "tools": requested_tools,
        "drop_params": drop_params,
    }
    handler = LLMCachingHandler(original_function=aresponses, request_kwargs={}, start_time=_FIXED_START)

    if is_async:
        await handler.async_set_cache(
            result=_answered_response(answered_tools), original_function=aresponses, kwargs=kwargs
        )
        await asyncio.gather(*_PENDING_CACHE_WRITES)
    else:
        handler.sync_set_cache(result=_answered_response(answered_tools), kwargs=kwargs)

    assert (await litellm.cache.async_get_cache(**kwargs) is not None) is stored, (
        f"requested={requested_tools} drop_params={drop_params} answered={answered_tools}"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "requested_tools, answered_tools, stored",
    [
        pytest.param([{"type": "web_search_preview"}], [], True, id="preview search Bedrock never forwards"),
        pytest.param([{"type": "web_search_preview_2025_03_11"}], [], True, id="dated preview search"),
        pytest.param([{"type": "web_search_2025_08_26"}], [], True, id="dated search"),
        pytest.param(
            [{"type": "web_search_preview"}, {"type": "function", "name": "f"}],
            [{"type": "function", "name": "f"}],
            True,
            id="preview search never forwarded and function kept",
        ),
        pytest.param([{"type": "web_search"}], [], False, id="search the region dropped"),
        pytest.param(
            [{"type": "web_search"}, {"type": "web_search_preview"}], [], False, id="search the region dropped beside preview"
        ),
        pytest.param([{"type": "web_search"}], [{"type": "web_search"}], True, id="search kept"),
    ],
)
@pytest.mark.parametrize("is_async", [True, False])
async def test_bedrock_response_is_cached_when_no_region_would_have_searched(
    requested_tools: Sequence[dict[str, object]],
    answered_tools: list[dict[str, object]],
    stored: bool,
    is_async: bool,
):
    setup_cache()
    kwargs: Final[dict[str, object]] = {
        "model": "bedrock/global.openai.gpt-5.6-sol",
        "input": f"search question {uuid.uuid4()}",
        "tools": requested_tools,
        "drop_params": True,
    }
    handler = LLMCachingHandler(original_function=aresponses, request_kwargs={}, start_time=_FIXED_START)

    if is_async:
        await handler.async_set_cache(
            result=_answered_response(answered_tools), original_function=aresponses, kwargs=kwargs
        )
        await asyncio.gather(*_PENDING_CACHE_WRITES)
    else:
        handler.sync_set_cache(result=_answered_response(answered_tools), kwargs=kwargs)

    assert (await litellm.cache.async_get_cache(**kwargs) is not None) is stored, (
        f"requested={requested_tools} answered={answered_tools}"
    )
