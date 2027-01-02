import asyncio
import copy
import datetime
import itertools
import json
import os
import queue
import threading
import unittest
from collections.abc import AsyncIterator, Callable, Iterator, Mapping, MutableMapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, List, Literal, Optional, Tuple, cast, get_args
from unittest.mock import ANY, MagicMock, Mock, patch

import httpx
import openai
import pytest
import respx
from openai.types.responses import (
    ResponseFunctionToolCall,
    ResponseOutputMessage,
    ResponseOutputText,
)
from openai.types.responses.response_reasoning_item import (
    ResponseReasoningItem,
    Summary,
)

import litellm
from litellm.caching.caching_handler import _PENDING_CACHE_WRITES
from litellm.completion_extras.litellm_responses_transformation.transformation import (
    LiteLLMResponsesTransformationHandler,
)
from litellm.integrations.custom_logger import CustomLogger
from litellm.responses.instructions_length import RESPONSES_INSTRUCTIONS_MAX_LENGTH
from litellm.litellm_core_utils.streaming_handler import CustomStreamWrapper
from litellm.responses.streaming_iterator import BaseResponsesAPIStreamingIterator, _estimate_usage_safely
from litellm.types.integrations.custom_logger import AgenticLoopPlan, AgenticLoopRequestPatch
from litellm.types.llms.openai import AllMessageValues, REASONING_EFFORT, ResponseAPIUsage, ResponsesAPIResponse
from litellm.types.utils import ModelResponse, StandardLoggingPayload, TextCompletionResponse

if TYPE_CHECKING:
    from openai.types.responses import ResponseOutputItem
    from openai.types.responses.response_reasoning_item import ResponseReasoningItem


def test_completion_over_responses_maps_anthropic_search_tool_to_openai_tool_search() -> None:
    response_body: Final = {
        "id": "resp_tool_search_bridge",
        "object": "response",
        "created_at": 1789788253,
        "status": "completed",
        "model": "gpt-5.5",
        "output": [
            {
                "type": "message",
                "id": "msg_tool_search_bridge",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "ok", "annotations": []}],
            }
        ],
        "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
    }
    tools: Final = [
        {"type": "tool_search_tool_bm25_20251119", "name": "tool_search_tool_bm25"},
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get the weather",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
            },
            "defer_loading": True,
        },
    ]

    with respx.mock(assert_all_called=True) as router:
        upstream: Final = router.post("https://api.openai.com/v1/responses").mock(
            return_value=httpx.Response(200, json=response_body)
        )

        litellm.completion(
            model="openai/responses/gpt-5.5",
            messages=[{"role": "user", "content": "Find a tool"}],
            tools=tools,
            api_key="sk-test",
            cache={"no-cache": True},
        )

    request_body: Final = json.loads(upstream.calls[0].request.content)
    assert request_body["tools"][0] == {"type": "tool_search", "execution": "server"}


_MANTLE_RESPONSES_URL: Final = "https://bedrock-mantle.us-east-1.api.aws/openai/v1/responses"


@pytest.mark.parametrize(
    "extra_body",
    [
        {"reasoning_effort": "low", "reasoningSummary": "auto"},
        {"reasoning_effort": {"effort": "low"}, "reasoning_summary": "auto"},
    ],
    ids=["string-effort", "dict-effort"],
)
@pytest.mark.parametrize(
    ("model", "url", "model_info"),
    [
        ("openai/gpt-5.4", "https://api.openai.com/v1/responses", None),
        ("bedrock_mantle/openai.gpt-5.6-terra", _MANTLE_RESPONSES_URL, {"mode": "chat"}),
    ],
    ids=["openai", "mantle-chat-pin"],
)
def test_a_summary_alias_beside_an_extra_body_effort_reaches_the_responses_api(
    monkeypatch: pytest.MonkeyPatch,
    extra_body: Mapping[str, object],
    model: str,
    url: str,
    model_info: Mapping[str, object] | None,
) -> None:
    monkeypatch.delenv("AWS_BEARER_TOKEN_BEDROCK", raising=False)
    response_body: Final = {
        "id": "resp_nested_effort_summary",
        "object": "response",
        "created_at": 1789788253,
        "status": "completed",
        "model": model.rsplit("/", 1)[-1],
        "output": [
            {
                "type": "message",
                "id": "msg_nested_effort_summary",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "ok", "annotations": []}],
            }
        ],
        "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
    }

    with respx.mock(assert_all_called=True) as router:
        upstream: Final = router.post(url).mock(return_value=httpx.Response(200, json=response_body))
        litellm.completion(
            model=model,
            messages=[{"role": "user", "content": "ping"}],
            extra_body=dict(extra_body),
            model_info=model_info,
            api_key="test-key",
            aws_region_name="us-east-1",
        )

    assert json.loads(upstream.calls.last.request.content)["reasoning"] == {"effort": "low", "summary": "auto"}


@pytest.mark.parametrize(
    ("model", "url", "expected_summary"),
    [
        ("bedrock_mantle/openai.gpt-5.6-terra", _MANTLE_RESPONSES_URL, "auto"),
        ("openai/responses/gpt-5.5", "https://api.openai.com/v1/responses", "detailed"),
    ],
)
@pytest.mark.parametrize("endpoint", ["chat_completions", "responses"])
def test_auto_summary_sends_the_level_the_target_accepts(
    monkeypatch: pytest.MonkeyPatch, model: str, url: str, expected_summary: str, endpoint: str
) -> None:
    monkeypatch.setattr(litellm, "reasoning_auto_summary", True)
    monkeypatch.delenv("AWS_BEARER_TOKEN_BEDROCK", raising=False)
    response_body: Final = {
        "id": "resp_auto_summary",
        "object": "response",
        "created_at": 1789788253,
        "status": "completed",
        "model": model.rsplit("/", 1)[-1],
        "output": [
            {
                "type": "message",
                "id": "msg_auto_summary",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "ok", "annotations": []}],
            }
        ],
        "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
    }

    with respx.mock(assert_all_called=True) as router:
        upstream: Final = router.post(url).mock(return_value=httpx.Response(200, json=response_body))
        if endpoint == "chat_completions":
            litellm.completion(
                model=model,
                messages=[{"role": "user", "content": "ping"}],
                reasoning_effort="low",
                api_key="test-key",
                aws_region_name="us-east-1",
            )
        else:
            litellm.responses(
                model=model, input="ping", reasoning_effort="low", api_key="test-key", aws_region_name="us-east-1"
            )

    request_body: Final = json.loads(upstream.calls[0].request.content)
    assert request_body["reasoning"] == {"effort": "low", "summary": expected_summary}


@dataclass(frozen=True, slots=True)
class _LoggedSuccess:
    call_type: str
    payload: StandardLoggingPayload
    response_obj: object
    complete_streaming_response: object


class _LoggedCallTypes(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.seen_by_caller: Final = MappingProxyType(
            {
                "completion": queue.SimpleQueue[_LoggedSuccess](),
                "acompletion": queue.SimpleQueue[_LoggedSuccess](),
            }
        )

    @staticmethod
    def _logged(kwargs: Mapping[str, object], response_obj: object, streaming_key: str) -> _LoggedSuccess:
        return _LoggedSuccess(
            call_type=str(kwargs["call_type"]),
            payload=cast(StandardLoggingPayload, kwargs["standard_logging_object"]),
            response_obj=response_obj,
            complete_streaming_response=kwargs.get(streaming_key),
        )

    def log_success_event(
        self,
        kwargs: Mapping[str, object],
        response_obj: object,
        start_time: datetime.datetime,
        end_time: datetime.datetime,
    ) -> None:
        self.seen_by_caller["completion"].put(self._logged(kwargs, response_obj, "complete_streaming_response"))

    async def async_log_success_event(
        self,
        kwargs: Mapping[str, object],
        response_obj: object,
        start_time: datetime.datetime,
        end_time: datetime.datetime,
    ) -> None:
        self.seen_by_caller["acompletion"].put(self._logged(kwargs, response_obj, "async_complete_streaming_response"))


_GET_WEATHER_TOOL: Final = {
    "type": "function",
    "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {}}},
}

_BRIDGED_PROVIDERS: Final = pytest.mark.parametrize(
    ("model", "url", "provider_kwargs"),
    [
        ("openai/gpt-5.3-codex", "https://api.openai.com/v1/responses", {}),
        (
            "azure/gpt-6-sol",
            "https://example.invalid/openai/responses",
            {"api_base": "https://example.invalid", "api_version": "2025-04-01-preview"},
        ),
        ("bedrock_mantle/openai.gpt-5.6-terra", _MANTLE_RESPONSES_URL, {"aws_region_name": "us-east-1"}),
    ],
    ids=["openai-responses-only", "azure-tools", "bedrock-mantle-tools"],
)


_PONG_MESSAGE: Final[Mapping[str, object]] = {
    "type": "message",
    "id": "msg_logged_call_type",
    "status": "completed",
    "role": "assistant",
    "content": [{"type": "output_text", "text": "pong", "annotations": []}],
}


def _searched_responses_body(model: str) -> Mapping[str, object]:
    return {
        "id": "resp_logged_call_type",
        "object": "response",
        "created_at": 1789788253,
        "status": "completed",
        "model": model.rsplit("/", 1)[-1],
        "output": [
            {
                "type": "web_search_call",
                "id": "ws_logged_call_type",
                "status": "completed",
                "action": {"type": "search", "query": "weather"},
            },
            _PONG_MESSAGE,
        ],
        "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
    }


def _responses_sse(response_body: Mapping[str, object]) -> str:
    events: Final = (
        {
            "type": "response.created",
            "response": {**response_body, "status": "in_progress", "output": [], "usage": None},
        },
        {
            "type": "response.output_text.delta",
            "item_id": "msg_logged_call_type",
            "output_index": 1,
            "content_index": 0,
            "delta": "pong",
        },
        {"type": "response.completed", "response": response_body},
    )
    return "".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events)


def _bridged_request(model: str, provider_kwargs: Mapping[str, object], stream: bool) -> Mapping[str, object]:
    return {
        "model": model,
        "messages": [{"role": "user", "content": "ping"}],
        "tools": [_GET_WEATHER_TOOL],
        "api_key": "test-key",
        "cache": {"no-cache": True},
        "stream": stream,
        **provider_kwargs,
    }


async def _served_chunk_ids(caller: str, request: Mapping[str, object]) -> frozenset[str]:
    if caller == "acompletion":
        async_stream: Final = await litellm.acompletion(**request)
        assert isinstance(async_stream, CustomStreamWrapper)
        return frozenset([chunk.id async for chunk in async_stream])
    sync_stream: Final = litellm.completion(**request)
    assert isinstance(sync_stream, CustomStreamWrapper)
    return frozenset(chunk.id for chunk in sync_stream)


@pytest.mark.parametrize("caller", ["completion", "acompletion"])
@_BRIDGED_PROVIDERS
@pytest.mark.asyncio
async def test_bridged_chat_call_is_logged_with_the_callers_call_type(
    monkeypatch: pytest.MonkeyPatch, caller: str, model: str, url: str, provider_kwargs: Mapping[str, object]
) -> None:
    monkeypatch.delenv("AWS_BEARER_TOKEN_BEDROCK", raising=False)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    recorder: Final = _LoggedCallTypes()
    response_body: Final = _searched_responses_body(model)
    request: Final = _bridged_request(model, provider_kwargs, stream=False)

    with respx.mock(assert_all_called=True) as router:
        router.post(url__startswith=url).mock(return_value=httpx.Response(200, json=response_body))
        if caller == "acompletion":
            await litellm.acompletion(**request, success_callback=[recorder])
        else:
            litellm.completion(**request, success_callback=[recorder])
        logged: Final = await asyncio.to_thread(recorder.seen_by_caller[caller].get, timeout=10)

    assert (logged.call_type, logged.payload["call_type"]) == (caller, caller)
    assert isinstance(logged.response_obj, ModelResponse)
    assert logged.response_obj.id == response_body["id"]
    assert logged.response_obj.choices[0].message.content == "pong"
    assert logged.payload["response"]["choices"][0]["message"]["content"] == "pong"
    assert logged.payload["response_cost"] == litellm.completion_cost(
        completion_response=ResponsesAPIResponse.model_validate(response_body), model=model
    )


@pytest.mark.parametrize("caller", ["completion", "acompletion"])
@_BRIDGED_PROVIDERS
@pytest.mark.asyncio
async def test_bridged_chat_stream_is_logged_as_the_chat_completion_it_streamed(
    monkeypatch: pytest.MonkeyPatch, caller: str, model: str, url: str, provider_kwargs: Mapping[str, object]
) -> None:
    monkeypatch.delenv("AWS_BEARER_TOKEN_BEDROCK", raising=False)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    recorder: Final = _LoggedCallTypes()
    monkeypatch.setattr(litellm, "callbacks", [recorder])
    response_body: Final = _searched_responses_body(model)
    request: Final = _bridged_request(model, provider_kwargs, stream=True)

    with respx.mock(assert_all_called=True) as router:
        router.post(url__startswith=url).mock(
            return_value=httpx.Response(
                200, text=_responses_sse(response_body), headers={"content-type": "text/event-stream"}
            )
        )
        served_ids: Final = await _served_chunk_ids(caller, request)
        logged: Final = await asyncio.to_thread(recorder.seen_by_caller[caller].get, timeout=10)

    assert isinstance(logged.complete_streaming_response, ModelResponse)
    assert logged.response_obj is logged.complete_streaming_response
    assert served_ids == {logged.complete_streaming_response.id}
    assert logged.complete_streaming_response.choices[0].message.content == "pong"
    assert logged.payload["response"]["choices"][0]["message"]["content"] == "pong"
    assert logged.payload["response_cost"] == litellm.completion_cost(
        completion_response=ResponsesAPIResponse.model_validate(response_body), model=model
    )


@pytest.mark.parametrize(
    "background_kwargs",
    [
        {"background": True},
        {"extra_body": {"background": True}},
        {"background": "true"},
        {"background": 0},
        {"background": True, "stream": True, "fake_stream": True},
        {"background": True, "stream": True, "extra_body": {"stream": False}},
    ],
    ids=["top-level", "extra-body", "truthy-string", "falsy-int", "faked-stream", "stream-turned-off-in-extra-body"],
)
@_BRIDGED_PROVIDERS
def test_bridged_chat_rejects_background_before_any_upstream_call(
    monkeypatch: pytest.MonkeyPatch,
    background_kwargs: Mapping[str, object],
    model: str,
    url: str,
    provider_kwargs: Mapping[str, object],
) -> None:
    monkeypatch.delenv("AWS_BEARER_TOKEN_BEDROCK", raising=False)
    request: Final = {**_bridged_request(model, provider_kwargs, stream=False), **background_kwargs}

    with respx.mock(assert_all_called=False) as router:
        upstream: Final = router.post(url__startswith=url).mock(
            return_value=httpx.Response(200, json=_searched_responses_body(model))
        )
        with pytest.raises(litellm.UnsupportedParamsError) as raised:
            litellm.completion(**request)

    assert raised.value.status_code == 400
    assert "background" in raised.value.message
    assert upstream.call_count == 0


@pytest.mark.parametrize(
    ("global_drop_params", "background_kwargs"),
    [
        (False, {"background": True, "drop_params": True}),
        (False, {"extra_body": {"background": True}, "drop_params": True}),
        (False, {"background": True, "additional_drop_params": ["background"]}),
        (False, {"extra_body": {"background": True}, "additional_drop_params": ["background"]}),
        (True, {"background": True}),
        (
            False,
            {
                "extra_body": {"background": True, "background_options": {"completion_window": "8h"}},
                "drop_params": True,
            },
        ),
    ],
    ids=[
        "drop-params",
        "drop-params-extra-body",
        "additional-drop-params",
        "additional-drop-params-extra-body",
        "global-drop-params",
        "drop-params-extra-body-background-options",
    ],
)
@_BRIDGED_PROVIDERS
def test_bridged_chat_serves_a_foreground_run_when_background_is_dropped_or_off(
    monkeypatch: pytest.MonkeyPatch,
    global_drop_params: bool,
    background_kwargs: Mapping[str, object],
    model: str,
    url: str,
    provider_kwargs: Mapping[str, object],
) -> None:
    monkeypatch.delenv("AWS_BEARER_TOKEN_BEDROCK", raising=False)
    monkeypatch.setattr(litellm, "drop_params", global_drop_params)
    request: Final = {**_bridged_request(model, provider_kwargs, stream=False), **background_kwargs}

    with respx.mock(assert_all_called=True) as router:
        upstream: Final = router.post(url__startswith=url).mock(
            return_value=httpx.Response(200, json=_searched_responses_body(model))
        )
        response: Final = litellm.completion(**request)

    assert isinstance(response, ModelResponse)
    assert response.choices[0].message.content == "pong"
    assert {"background", "background_options"}.isdisjoint(json.loads(upstream.calls.last.request.content))


@pytest.mark.parametrize(
    "background_kwargs",
    [{"background": False}, {"extra_body": {"background": False}}],
    ids=["top-level", "extra-body"],
)
@_BRIDGED_PROVIDERS
def test_bridged_chat_sends_background_false_as_the_caller_set_it(
    monkeypatch: pytest.MonkeyPatch,
    background_kwargs: Mapping[str, object],
    model: str,
    url: str,
    provider_kwargs: Mapping[str, object],
) -> None:
    monkeypatch.delenv("AWS_BEARER_TOKEN_BEDROCK", raising=False)
    request: Final = {**_bridged_request(model, provider_kwargs, stream=False), **background_kwargs}

    with respx.mock(assert_all_called=True) as router:
        upstream: Final = router.post(url__startswith=url).mock(
            return_value=httpx.Response(200, json=_searched_responses_body(model))
        )
        response: Final = litellm.completion(**request)

    assert isinstance(response, ModelResponse)
    assert response.choices[0].message.content == "pong"
    assert json.loads(upstream.calls.last.request.content)["background"] is False


@pytest.mark.parametrize(
    ("model", "url", "provider_kwargs", "streams_upstream"),
    [
        ("chatgpt/gpt-5.5", "https://chatgpt.com/backend-api/codex/responses", {}, True),
        (
            "bedrock/in.openai.gpt-5.6-luna",
            "https://bedrock-runtime.us-east-1.amazonaws.com/openai/v1/responses",
            {"aws_region_name": "us-east-1"},
            False,
        ),
    ],
    ids=["chatgpt", "bedrock-runtime"],
)
def test_bridged_chat_keeps_serving_background_on_a_provider_that_never_sends_it(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: "os.PathLike[str]",
    model: str,
    url: str,
    provider_kwargs: Mapping[str, object],
    streams_upstream: bool,
) -> None:
    monkeypatch.delenv("AWS_BEARER_TOKEN_BEDROCK", raising=False)
    for chatgpt_env in ("CHATGPT_AUTH_FILE", "CHATGPT_API_BASE", "OPENAI_CHATGPT_API_BASE"):
        monkeypatch.delenv(chatgpt_env, raising=False)
    monkeypatch.setenv("CHATGPT_TOKEN_DIR", os.fspath(tmp_path))
    with open(os.path.join(tmp_path, "auth.json"), "w") as auth_file:
        json.dump({"access_token": "token", "account_id": "acct", "expires_at": 4102444800}, auth_file)
    request: Final = {**_bridged_request(model, provider_kwargs, stream=False), "background": True}

    with respx.mock(assert_all_called=True) as router:
        upstream: Final = router.post(url__startswith=url).mock(
            return_value=(
                httpx.Response(
                    200,
                    text=_responses_sse(_searched_responses_body(model)),
                    headers={"content-type": "text/event-stream"},
                )
                if streams_upstream
                else httpx.Response(200, json=_searched_responses_body(model))
            )
        )
        response: Final = litellm.completion(**request)

    assert isinstance(response, ModelResponse)
    assert response.choices[0].message.content == "pong"
    assert "background" not in json.loads(upstream.calls.last.request.content)


def test_bridged_chat_rejects_background_on_a_model_the_provider_cannot_stream_live(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model_cost: Final = cast(MutableMapping[str, object], litellm.model_cost)  # cast-ok: litellm.model_cost is untyped
    monkeypatch.setitem(
        model_cost,
        "faked-stream-responses-model",
        {"litellm_provider": "openai", "mode": "responses", "supports_native_streaming": False},
    )

    with respx.mock(assert_all_called=False) as router:
        upstream: Final = router.post(url__startswith="https://api.openai.com/v1/responses").mock(
            return_value=httpx.Response(200, json=_searched_responses_body("faked-stream-responses-model"))
        )
        with pytest.raises(litellm.UnsupportedParamsError) as raised:
            litellm.completion(
                model="openai/faked-stream-responses-model",
                messages=[{"role": "user", "content": "ping"}],
                api_key="test-key",
                stream=True,
                background=True,
            )

    assert raised.value.status_code == 400
    assert "background" in raised.value.message
    assert upstream.call_count == 0


@pytest.mark.parametrize(
    "api_base",
    [
        "https://api.openai.com/v1",
        "https://eu.api.openai.com/v1",
        "https://my-resource.openai.azure.com/openai/v1",
        "https://my-resource.cognitiveservices.azure.com/openai/v1",
    ],
)
@pytest.mark.parametrize("stream", [False, True], ids=["not-streamed", "stream-the-model-cannot-serve-live"])
def test_bridged_chat_rejects_background_on_a_pass_through_deployment_openai_serves(
    monkeypatch: pytest.MonkeyPatch, stream: bool, api_base: str
) -> None:
    model_cost: Final = cast(MutableMapping[str, object], litellm.model_cost)  # cast-ok: litellm.model_cost is untyped
    monkeypatch.setitem(
        model_cost,
        "custom_openai/passthrough-model",
        {"litellm_provider": "custom_openai", "mode": "responses", "supports_native_streaming": False},
    )

    with respx.mock(assert_all_called=False) as router:
        upstream: Final = router.post(url__startswith=api_base).mock(
            return_value=httpx.Response(200, json=_searched_responses_body("passthrough-model"))
        )
        with pytest.raises(litellm.UnsupportedParamsError) as raised:
            litellm.completion(
                model="custom_openai/passthrough-model",
                messages=[{"role": "user", "content": "ping"}],
                api_base=api_base,
                api_key="test-key",
                stream=stream,
                background=True,
                model_info={"mode": "responses", "supported_endpoints": ["/v1/chat/completions", "/v1/responses"]},
            )

    assert raised.value.status_code == 400
    assert "background" in raised.value.message
    assert upstream.call_count == 0


_PASS_THROUGH_MODEL_INFO: Final[Mapping[str, object]] = MappingProxyType(
    {"mode": "responses", "supported_endpoints": ["/v1/chat/completions", "/v1/responses"]}
)

_INLINE_SERVERS: Final = pytest.mark.parametrize(
    "model",
    [
        "openai/self-hosted-model",
        "openai/responses/self-hosted-model",
        "custom_openai/self-hosted-model",
        "hosted_vllm/self-hosted-model",
        "litellm_proxy/self-hosted-model",
        "openrouter/openai/gpt-5.3-codex",
        "refuseless/deepseek-v4.1-flash-fast",
        "openinfer/@oi/Qwen3.5-9B",
        "zerogpu/meta-llama/llama-3.1-8b-instruct",
        "edenai/google/gemma-4-31b-it",
        "edenai/google-model-without-a-prefix",
    ],
)


def _inline_request(model: str) -> Mapping[str, object]:
    return {
        "model": model,
        "messages": [{"role": "user", "content": "ping"}],
        "api_base": "https://inline-server.invalid/v1",
        "api_key": "test-key",
        "background": True,
        "model_info": dict(_PASS_THROUGH_MODEL_INFO),
    }


@_INLINE_SERVERS
def test_bridged_chat_sends_background_to_a_server_not_known_to_start_a_run(model: str) -> None:
    with respx.mock(assert_all_called=True) as router:
        upstream: Final = router.post(url__regex=r"https://inline-server\.invalid/.*/responses").mock(
            return_value=httpx.Response(200, json=_searched_responses_body("self-hosted-model"))
        )
        response: Final = litellm.completion(**_inline_request(model))

    assert isinstance(response, ModelResponse)
    assert response.choices[0].message.content == "pong"
    assert json.loads(upstream.calls.last.request.content)["background"] is True


def test_bridged_chat_keeps_serving_a_faked_stream_with_background_on_a_server_not_known_to_start_a_run() -> None:
    with respx.mock(assert_all_called=True) as router:
        upstream: Final = router.post(url__startswith="https://inline-server.invalid/v1/responses").mock(
            return_value=httpx.Response(200, json=_searched_responses_body("self-hosted-model"))
        )
        stream: Final = litellm.completion(**_inline_request("openai/self-hosted-model"), stream=True)
        assert isinstance(stream, CustomStreamWrapper)
        text: Final = "".join(chunk.choices[0].delta.content or "" for chunk in stream if chunk.choices)

    assert text == "pong"
    assert json.loads(upstream.calls.last.request.content)["background"] is True


def test_bridged_chat_sends_background_to_the_server_a_supplied_client_points_at() -> None:
    request: Final = {
        key: value for key, value in _inline_request("openai/self-hosted-model").items() if key != "api_base"
    }
    with respx.mock(assert_all_called=True) as router:
        upstream: Final = router.post(url__startswith="https://inline-server.invalid/v1/responses").mock(
            return_value=httpx.Response(200, json=_searched_responses_body("self-hosted-model"))
        )
        response: Final = litellm.completion(
            **request, client=openai.OpenAI(base_url="https://inline-server.invalid/v1", api_key="test-key")
        )

    assert isinstance(response, ModelResponse)
    assert response.choices[0].message.content == "pong"
    assert json.loads(upstream.calls.last.request.content)["background"] is True


@pytest.mark.parametrize(
    "drop_kwargs",
    [{"drop_params": True}, {"additional_drop_params": ["background"]}],
    ids=["drop-params", "additional-drop-params"],
)
@_INLINE_SERVERS
def test_bridged_chat_drops_background_on_any_server_when_the_caller_asks_to(
    drop_kwargs: Mapping[str, object], model: str
) -> None:
    with respx.mock(assert_all_called=True) as router:
        upstream: Final = router.post(url__startswith="https://inline-server.invalid/").mock(
            return_value=httpx.Response(200, json=_searched_responses_body("self-hosted-model"))
        )
        response: Final = litellm.completion(**_inline_request(model), **drop_kwargs)

    assert isinstance(response, ModelResponse)
    assert response.choices[0].message.content == "pong"
    assert "background" not in json.loads(upstream.calls.last.request.content)


def _unfinished_run_body(status: str) -> Mapping[str, object]:
    return {
        "id": "resp_unfinished_run",
        "object": "response",
        "created_at": 1789788253,
        "status": status,
        "background": True,
        "model": "self-hosted-model",
        "output": [],
        "usage": None,
    }


async def _background_call_to_a_retried_queueing_server(caller: str) -> object:
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "queueing-server",
                "litellm_params": {
                    "model": "openai/self-hosted-model",
                    "api_base": "https://queueing-server.invalid/v1",
                    "api_key": "test-key",
                },
                "model_info": {"mode": "responses"},
            }
        ],
        num_retries=2,
        retry_after=0,
    )
    request: Final = {
        "model": "queueing-server",
        "messages": [{"role": "user", "content": "ping"}],
        "background": True,
    }
    if caller == "acompletion":
        return await router.acompletion(**request)
    return router.completion(**request)


@pytest.mark.parametrize("status", ["queued", "in_progress"])
@pytest.mark.parametrize("caller", ["completion", "acompletion"])
@pytest.mark.asyncio
async def test_bridged_chat_answers_400_after_one_run_when_an_unknown_server_starts_it(
    monkeypatch: pytest.MonkeyPatch, caller: str, status: str
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)

    with respx.mock(assert_all_called=True) as router:
        upstream: Final = router.post(url__startswith="https://queueing-server.invalid/v1/responses").mock(
            return_value=httpx.Response(200, json=_unfinished_run_body(status))
        )
        with pytest.raises(litellm.UnsupportedParamsError) as raised:
            await _background_call_to_a_retried_queueing_server(caller)

    assert raised.value.status_code == 400
    assert "background" in raised.value.message
    assert "started a background run" in raised.value.message
    assert upstream.call_count == 1


@pytest.mark.parametrize(
    ("model", "api_base"),
    [
        ("edenai/openai/gpt-5.3-codex", "https://run-starter.invalid/v3"),
        ("edenai/azure/gpt-5.3-codex", "https://run-starter.invalid/v3"),
        ("edenai/microsoft/mai-model", "https://run-starter.invalid/v3"),
        ("edenai/meta/muse-model", "https://run-starter.invalid/v3"),
        ("edenai/gpt-5.3-codex", "https://run-starter.invalid/v3"),
        ("sail/any-model", "https://run-starter.invalid/v1"),
        ("neosantara/any-model", "https://run-starter.invalid/v1"),
        ("meta/any-model", "https://run-starter.invalid/v1"),
        ("manus/any-model", "https://run-starter.invalid"),
        ("perplexity/any-model", "https://run-starter.invalid"),
        ("azure_ai/any-model", "https://my-resource.services.ai.azure.com"),
        ("openai/any-model", "https://my-resource.openai.azure.com/openai/v1"),
        ("openai/any-model", "https://my-resource.services.ai.azure.com/openai/v1"),
        ("openai/any-model", "https://my-resource.cognitiveservices.azure.com/openai/v1"),
        ("openai/responses/any-model", "https://api.openai.com/v1"),
    ],
)
def test_bridged_chat_rejects_background_on_a_provider_that_starts_a_run(model: str, api_base: str) -> None:
    with respx.mock(assert_all_called=False) as router:
        upstream: Final = router.post(url__startswith=api_base).mock(
            return_value=httpx.Response(200, json=_searched_responses_body(model.split("/", 1)[1]))
        )
        with pytest.raises(litellm.UnsupportedParamsError) as raised:
            litellm.completion(
                model=model,
                messages=[{"role": "user", "content": "ping"}],
                api_base=api_base,
                api_key="test-key",
                background=True,
                allowed_openai_params=["background"],
                model_info={"mode": "responses"},
            )

    assert raised.value.status_code == 400
    assert "background" in raised.value.message
    assert upstream.call_count == 0


_FUNCTION_TOOL: Final[Mapping[str, object]] = MappingProxyType(
    {
        "type": "function",
        "function": {"name": "lookup", "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}},
    }
)


@pytest.mark.parametrize("deployment", ["gpt-5.5-demo1", "gpt-5.5-o4"])
def test_bridged_chat_streams_the_run_of_an_azure_deployment_bridged_for_its_tools(deployment: str) -> None:
    api_base: Final = "https://my-resource.openai.azure.com"

    with respx.mock(assert_all_called=True) as router:
        upstream: Final = router.post(url__startswith=f"{api_base}/openai/responses").mock(
            return_value=httpx.Response(
                200,
                text=_responses_sse(_searched_responses_body(deployment)),
                headers={"content-type": "text/event-stream"},
            )
        )
        stream: Final = litellm.completion(
            model=f"azure/{deployment}",
            messages=[{"role": "user", "content": "ping"}],
            api_base=api_base,
            api_key="test-key",
            api_version="2025-04-01-preview",
            tools=[dict(_FUNCTION_TOOL)],
            reasoning_effort="low",
            stream=True,
            background=True,
        )
        assert isinstance(stream, CustomStreamWrapper)
        text: Final = "".join(chunk.choices[0].delta.content or "" for chunk in stream if chunk.choices)

    sent: Final = json.loads(upstream.calls.last.request.content)
    assert text == "pong"
    assert (sent["stream"], sent["background"]) == (True, True)


def test_bridged_chat_rejects_background_on_a_model_bridged_for_its_tools_that_cannot_stream_live(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model_cost: Final = cast(MutableMapping[str, object], litellm.model_cost)  # cast-ok: litellm.model_cost is untyped
    monkeypatch.setitem(
        model_cost,
        "gpt-5.5-faked-stream",
        {"litellm_provider": "openai", "mode": "chat", "supports_native_streaming": False},
    )

    with respx.mock(assert_all_called=False) as router:
        upstream: Final = router.post(url__startswith="https://api.openai.com/v1/").mock(
            return_value=httpx.Response(200, json=_searched_responses_body("gpt-5.5-faked-stream"))
        )
        with pytest.raises(litellm.UnsupportedParamsError) as raised:
            litellm.completion(
                model="openai/gpt-5.5-faked-stream",
                messages=[{"role": "user", "content": "ping"}],
                api_key="test-key",
                tools=[dict(_FUNCTION_TOOL)],
                reasoning_effort="low",
                stream=True,
                background=True,
            )

    assert raised.value.status_code == 400
    assert "background" in raised.value.message
    assert upstream.call_count == 0


@pytest.mark.parametrize(
    ("model", "sent_background"),
    [("volcengine/seed-2-0-mini-260428", None), ("bigmodel/glm-5.3-flash", True)],
)
def test_bridged_chat_keeps_serving_allowed_background_on_a_provider_that_starts_no_run(
    model: str, sent_background: bool | None
) -> None:
    with respx.mock(assert_all_called=True) as router:
        upstream: Final = router.post(url__startswith="https://inline-provider.invalid/").mock(
            return_value=httpx.Response(200, json=_searched_responses_body(model.split("/", 1)[1]))
        )
        response: Final = litellm.completion(
            model=model,
            messages=[{"role": "user", "content": "ping"}],
            api_base="https://inline-provider.invalid/v1",
            api_key="test-key",
            background=True,
            allowed_openai_params=["background"],
            model_info={"mode": "responses"},
        )

    assert isinstance(response, ModelResponse)
    assert response.choices[0].message.content == "pong"
    assert json.loads(upstream.calls.last.request.content).get("background") is sent_background


def test_bridged_chat_keeps_serving_background_on_a_deployment_that_falls_back_to_chat(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model_cost: Final = cast(MutableMapping[str, object], litellm.model_cost)  # cast-ok: litellm.model_cost is untyped
    monkeypatch.setitem(
        model_cost, "azure_ai/serverless-responses-model", {"litellm_provider": "azure_ai", "mode": "responses"}
    )
    api_base: Final = "https://serverless-endpoint.eastus2.models.ai.azure.com"

    with respx.mock(assert_all_called=True) as router:
        upstream: Final = router.post(url__startswith=api_base).mock(
            return_value=httpx.Response(
                200,
                json={
                    "id": "chatcmpl-serverless",
                    "object": "chat.completion",
                    "created": 0,
                    "model": "serverless-responses-model",
                    "choices": [
                        {"index": 0, "message": {"role": "assistant", "content": "pong"}, "finish_reason": "stop"}
                    ],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                },
            )
        )
        response: Final = litellm.completion(
            model="azure_ai/serverless-responses-model",
            messages=[{"role": "user", "content": "ping"}],
            api_base=api_base,
            api_key="test-key",
            background=True,
        )

    assert isinstance(response, ModelResponse)
    assert response.choices[0].message.content == "pong"
    assert "background" not in json.loads(upstream.calls.last.request.content)


@_BRIDGED_PROVIDERS
def test_bridged_chat_stream_forwards_background_and_streams_the_run(
    monkeypatch: pytest.MonkeyPatch, model: str, url: str, provider_kwargs: Mapping[str, object]
) -> None:
    monkeypatch.delenv("AWS_BEARER_TOKEN_BEDROCK", raising=False)
    request: Final = {**_bridged_request(model, provider_kwargs, stream=True), "background": True}

    with respx.mock(assert_all_called=True) as router:
        upstream: Final = router.post(url__startswith=url).mock(
            return_value=httpx.Response(
                200,
                text=_responses_sse(_searched_responses_body(model)),
                headers={"content-type": "text/event-stream"},
            )
        )
        stream: Final = litellm.completion(**request)
        assert isinstance(stream, CustomStreamWrapper)
        text: Final = "".join(chunk.choices[0].delta.content or "" for chunk in stream if chunk.choices)

    assert text == "pong"
    assert json.loads(upstream.calls.last.request.content)["background"] is True


def _json_message(item_id: str, document: Mapping[str, object]) -> Mapping[str, object]:
    return {
        "type": "message",
        "id": item_id,
        "status": "completed",
        "role": "assistant",
        "content": [{"type": "output_text", "text": json.dumps(document), "annotations": []}],
    }


@pytest.mark.parametrize("caller", ["completion", "acompletion"])
@pytest.mark.asyncio
async def test_bridged_structured_output_call_is_logged_with_the_json_document_the_client_got(
    monkeypatch: pytest.MonkeyPatch, caller: str
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    recorder: Final = _LoggedCallTypes()
    monkeypatch.setattr(litellm, "callbacks", [recorder])
    response_body: Final = {
        **_searched_responses_body("openai/gpt-5.3-codex"),
        "output": [_json_message("msg_first", {"answer": "pong"}), _json_message("msg_second", {"answer": "again"})],
    }
    request: Final = {
        **_bridged_request("openai/gpt-5.3-codex", {}, stream=False),
        "response_format": {"type": "json_object"},
    }

    with respx.mock(assert_all_called=True) as router:
        router.post(url__startswith="https://api.openai.com/v1/responses").mock(
            return_value=httpx.Response(200, json=response_body)
        )
        served: Final = (
            await litellm.acompletion(**request) if caller == "acompletion" else litellm.completion(**request)
        )
        logged: Final = await asyncio.to_thread(recorder.seen_by_caller[caller].get, timeout=10)

    assert isinstance(served, ModelResponse)
    assert isinstance(logged.response_obj, ModelResponse)
    served_message: Final = served.choices[0].message
    logged_message: Final = logged.response_obj.choices[0].message
    assert json.loads(served_message.content) == {"answer": "pong"}
    assert logged_message.content == served_message.content
    assert logged_message.provider_specific_fields == served_message.provider_specific_fields
    assert logged.payload["response"]["choices"][0]["message"]["content"] == served_message.content


async def _logged_text_completion(
    monkeypatch: pytest.MonkeyPatch, caller: str
) -> tuple[TextCompletionResponse, _LoggedSuccess, Mapping[str, object]]:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    recorder: Final = _LoggedCallTypes()
    response_body: Final = _searched_responses_body("openai/gpt-5.3-codex")
    request: Final = {
        "model": "openai/gpt-5.3-codex",
        "prompt": "ping",
        "api_key": "test-key",
        "success_callback": [recorder],
    }

    with respx.mock(assert_all_called=True) as router:
        router.post(url__startswith="https://api.openai.com/v1/responses").mock(
            return_value=httpx.Response(200, json=response_body)
        )
        served: Final = (
            await litellm.atext_completion(**request) if caller == "acompletion" else litellm.text_completion(**request)
        )
        logged: Final = await asyncio.to_thread(recorder.seen_by_caller[caller].get, timeout=10)
    assert isinstance(served, TextCompletionResponse)
    return served, logged, response_body


@pytest.mark.parametrize(
    ("caller", "call_type"), [("completion", "text_completion"), ("acompletion", "atext_completion")]
)
@pytest.mark.asyncio
async def test_bridged_text_completion_is_logged_and_priced_under_the_callers_call_type(
    monkeypatch: pytest.MonkeyPatch, caller: str, call_type: str
) -> None:
    served, logged, response_body = await _logged_text_completion(monkeypatch, caller)

    assert (logged.call_type, logged.payload["call_type"]) == (call_type, call_type)
    assert getattr(logged.response_obj, "id") == served.id == response_body["id"]
    assert logged.payload["response_cost"] == litellm.completion_cost(
        completion_response=ResponsesAPIResponse.model_validate(response_body), model="openai/gpt-5.3-codex"
    )


@pytest.mark.parametrize("caller", ["completion", "acompletion"])
@pytest.mark.asyncio
async def test_bridged_text_completion_is_logged_as_the_text_completion_it_served(
    monkeypatch: pytest.MonkeyPatch, caller: str
) -> None:
    served, logged, _ = await _logged_text_completion(monkeypatch, caller)

    assert isinstance(logged.response_obj, TextCompletionResponse)
    assert logged.response_obj.choices[0].text == served.choices[0].text == "pong"
    assert logged.payload["response"]["object"] == served.object == "text_completion"
    assert logged.payload["response"]["choices"][0]["text"] == "pong"


def _served_message_start_id(events: Sequence[bytes]) -> object:
    lines: Final = b"".join(events).decode().splitlines()
    starts: Final = tuple(
        json.loads(line.removeprefix("data:"))
        for line in lines
        if line.startswith("data:") and '"message_start"' in line
    )
    assert len(starts) == 1
    return starts[0]["message"]["id"]


@pytest.mark.parametrize("stream", [False, True], ids=["non-stream", "stream"])
@pytest.mark.asyncio
async def test_bridged_messages_call_is_logged_as_anthropic_messages_under_the_id_the_client_got(
    monkeypatch: pytest.MonkeyPatch, stream: bool
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "use_chat_completions_url_for_anthropic_messages", True)
    recorder: Final = _LoggedCallTypes()
    monkeypatch.setattr(litellm, "callbacks", [recorder])
    response_body: Final = {**_searched_responses_body("openai/gpt-5.3-codex"), "output": [_PONG_MESSAGE]}
    upstream: Final = (
        httpx.Response(200, text=_responses_sse(response_body), headers={"content-type": "text/event-stream"})
        if stream
        else httpx.Response(200, json=response_body)
    )

    with respx.mock(assert_all_called=True) as router:
        router.post(url__startswith="https://api.openai.com/v1/responses").mock(return_value=upstream)
        served: Final = await litellm.anthropic.messages.acreate(
            model="openai/gpt-5.3-codex",
            max_tokens=64,
            messages=[{"role": "user", "content": "ping"}],
            api_key="test-key",
            stream=stream,
        )
        served_id: Final = (
            _served_message_start_id([event async for event in cast(AsyncIterator[bytes], served)])
            if stream
            else cast(Mapping[str, object], served)["id"]
        )
        logged: Final = await asyncio.to_thread(recorder.seen_by_caller["acompletion"].get, timeout=10)

    assert (logged.call_type, logged.payload["call_type"]) == ("anthropic_messages", "anthropic_messages")
    assert logged.payload["id"] == served_id
    assert logged.payload["response"]["choices"][0]["message"]["content"] == "pong"


@pytest.mark.parametrize("caller", ["completion", "acompletion"])
@pytest.mark.asyncio
async def test_bridged_chat_stream_keeps_the_upstream_headers_when_its_output_cannot_be_translated(
    monkeypatch: pytest.MonkeyPatch, caller: str
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    recorder: Final = _LoggedCallTypes()
    monkeypatch.setattr(litellm, "callbacks", [recorder])
    response_body: Final = {**_searched_responses_body("openai/gpt-5.3-codex"), "output": []}
    request: Final = _bridged_request("openai/gpt-5.3-codex", {}, stream=True)

    with respx.mock(assert_all_called=True) as router:
        router.post(url__startswith="https://api.openai.com/v1/responses").mock(
            return_value=httpx.Response(
                200,
                text=_responses_sse(response_body),
                headers={"content-type": "text/event-stream", "x-request-id": "req_upstream"},
            )
        )
        await _served_chunk_ids(caller, request)
        logged: Final = await asyncio.to_thread(recorder.seen_by_caller[caller].get, timeout=10)

    assert isinstance(logged.complete_streaming_response, ModelResponse)
    assert logged.complete_streaming_response.id == response_body["id"]
    assert logged.payload["hidden_params"]["additional_headers"]["llm_provider-x-request-id"] == "req_upstream"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "request_params,wire_controls,preserve_instructions",
    [
        ({}, {}, False),
        ({"store": False, "drop_params": True}, {"store": False}, False),
        ({"extra_body": {"store": False}, "drop_params": True}, {"store": False}, False),
        ({"store": False, "additional_drop_params": ["store"]}, {}, False),
        ({"extra_body": {"store": False}, "additional_drop_params": ["store"]}, {}, False),
        ({"extra_body": {"store": False}, "additional_drop_params": ["extra_body.store"]}, {}, False),
        ({"extra_body": {"store": False}, "additional_drop_params": ["extra_body"]}, {}, False),
        ({"extra_body": {"store": None}}, {}, False),
        ({"store": True}, {"store": True}, False),
        ({"store": False}, {"store": False}, False),
        ({"extra_body": {"store": False}}, {"store": False}, False),
        ({"store": False, "extra_body": {"store": True}}, {"store": True}, False),
        ({"store": True, "extra_body": {"store": False}}, {"store": False}, False),
        ({"store": False, "conversation": "conv_prior"}, {"store": False}, False),
        ({"store": False, "truncation": "auto"}, {"store": False, "truncation": "auto"}, True),
        ({"previous_response_id": None}, {}, False),
        ({"previous_response_id": "resp_prior", "additional_drop_params": ["previous_response_id"]}, {}, False),
        ({"store": True, "truncation": "auto"}, {"store": True, "truncation": "auto"}, True),
    ],
)
@pytest.mark.parametrize("history", [(), (("earlier", "answer"),)], ids=["first_turn", "continued_turn"])
async def test_acompletion_system_goes_in_input_unless_truncation_may_cut_it(
    request_params: dict[str, object],
    wire_controls: dict[str, object],
    preserve_instructions: bool,
    history: tuple[tuple[str, str], ...],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    response_body: Final = {
        "id": "resp_wire",
        "object": "response",
        "created_at": 1789788253,
        "status": "completed",
        "model": "gpt-6.2-sol",
        "output": [
            {
                "type": "message",
                "id": "msg_wire",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "ok", "annotations": []}],
            }
        ],
        "usage": {"input_tokens": 10, "output_tokens": 1, "total_tokens": 11},
    }
    with respx.mock(assert_all_called=True) as router:
        upstream: Final = router.post("https://api.openai.com/v1/responses").mock(
            return_value=httpx.Response(200, json=response_body)
        )
        await litellm.acompletion(
            model="openai/responses/gpt-6.2-sol",
            messages=[
                {"role": "system", "content": "Stable prefix"},
                *_chat_history(history),
                {"role": "user", "content": "hi"},
            ],
            api_key="sk-test",
            cache={"no-cache": True},
            **request_params,
        )
    assert upstream.call_count == 1
    request_body: Final = json.loads(upstream.calls[0].request.content)
    assert {
        key: request_body[key]
        for key in ("store", "conversation", "previous_response_id", "truncation")
        if key in request_body
    } == wire_controls
    user_input: Final = {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hi"}]}
    if preserve_instructions:
        assert request_body["instructions"] == "Stable prefix"
        assert request_body["input"] == [*_history_input(history), user_input]
    else:
        assert "instructions" not in request_body
        assert request_body["input"] == [_system_input_item("Stable prefix"), *_history_input(history), user_input]


@pytest.mark.parametrize("request_shape", ["system_only", "json_object", "midturn_system", "marked_system"])
def test_default_store_preserves_legacy_system_input_exceptions(request_shape: str) -> None:
    system_message: Final = {"role": "system", "content": "Reply with json"}
    user_message: Final = {"role": "user", "content": "hi"}
    system_input: Final = (
        {
            "type": "message",
            "role": "system",
            "content": [
                {"type": "input_text", "text": "Reply with json", "prompt_cache_breakpoint": {"mode": "explicit"}}
            ],
        }
        if request_shape == "marked_system"
        else _system_input_item("Reply with json")
    )
    user_input: Final = {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hi"}]}
    messages: Final = (
        [system_message]
        if request_shape == "system_only"
        else [user_message, system_message]
        if request_shape == "midturn_system"
        else [{**system_message, "cache_control": _CACHE_CONTROL}, user_message]
        if request_shape == "marked_system"
        else [system_message, user_message]
    )
    request: Final = LiteLLMResponsesTransformationHandler().transform_request(
        model="gpt-6.2-sol",
        messages=cast(List[AllMessageValues], messages),  # cast-ok: test constructs chat messages as mappings
        optional_params={"response_format": {"type": "json_object"}} if request_shape == "json_object" else {},
        litellm_params={"custom_llm_provider": "openai"},
        headers={},
        litellm_logging_obj=Mock(),
    )
    assert request["input"] == (
        [system_input]
        if request_shape == "system_only"
        else [user_input, system_input]
        if request_shape == "midturn_system"
        else [system_input, user_input]
    )


def test_convert_chat_completion_messages_to_responses_api_image_input():
    from litellm.completion_extras.litellm_responses_transformation.transformation import (
        LiteLLMResponsesTransformationHandler,
    )

    handler = LiteLLMResponsesTransformationHandler()

    user_content = "What's in this image?"
    user_image = "https://w7.pngwing.com/pngs/666/274/png-transparent-image-pictures-icon-photo-thumbnail.png"

    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": user_content,
                },
                {
                    "type": "image_url",
                    "image_url": {"url": user_image},
                },
            ],
        },
    ]

    response, _ = handler.convert_chat_completion_messages_to_responses_api(messages)

    response_str = json.dumps(response)

    assert user_content in response_str
    assert user_image in response_str

    print("response: ", response)
    assert response[0]["content"][1]["image_url"] == user_image


def test_convert_chat_completion_messages_to_responses_api_tool_result_with_image():
    """
    Test that tool messages with image content are correctly transformed to Responses API format.

    This is a regression test for issue #17762 where images in tool results were not
    correctly transformed from Chat Completion format (image_url with nested object)
    to Responses API format (input_image with flat string).

    Chat Completion format:
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}

    Responses API format:
        {"type": "input_image", "image_url": "data:image/png;base64,..."}
    """
    from litellm.completion_extras.litellm_responses_transformation.transformation import (
        LiteLLMResponsesTransformationHandler,
    )

    handler = LiteLLMResponsesTransformationHandler()

    test_image_base64 = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8DwHwAFBQIAX8jx0gAAAABJRU5ErkJggg=="

    # Chat Completion format with image in tool result
    messages = [
        {
            "role": "user",
            "content": "Fetch the image from this URL",
        },
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_abc123",
                    "type": "function",
                    "function": {
                        "name": "fetch_image",
                        "arguments": '{"url": "https://example.com/image.png"}',
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_abc123",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {"url": test_image_base64},
                }
            ],
        },
        {
            "role": "user",
            "content": "What color is the image?",
        },
    ]

    response, _ = handler.convert_chat_completion_messages_to_responses_api(messages)

    # Find the function_call_output item
    function_call_output = None
    for item in response:
        if item.get("type") == "function_call_output":
            function_call_output = item
            break

    assert function_call_output is not None, "function_call_output not found in response"
    assert function_call_output["call_id"] == "call_abc123"

    # Check that the output is correctly transformed
    output = function_call_output["output"]
    assert isinstance(output, list), "output should be a list"
    assert len(output) == 1, "output should have one item"

    image_item = output[0]
    # Should be transformed to Responses API format
    assert image_item["type"] == "input_image", f"Expected type 'input_image', got '{image_item.get('type')}'"
    assert image_item["image_url"] == test_image_base64, "image_url should be a flat string, not a nested object"
    assert "detail" in image_item, "detail field should be present"

    print("✓ Tool result with image correctly transformed to Responses API format")


def test_convert_chat_completion_messages_to_responses_api_tool_result_with_text():
    from litellm.completion_extras.litellm_responses_transformation.transformation import (
        LiteLLMResponsesTransformationHandler,
    )

    handler = LiteLLMResponsesTransformationHandler()

    # Chat Completion format with tool result containing text
    messages = [
        {
            "role": "user",
            "content": "What is the weather like in San Francisco?",
        },
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_abc123",
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "arguments": '{"location": "San Francisco, CA", "unit": "celsius"}',
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_abc123",
            "content": "15 degrees",
        },
    ]

    response, _ = handler.convert_chat_completion_messages_to_responses_api(messages)

    function_call_output = next(item for item in response if item.get("type") == "function_call_output")
    assert function_call_output == {"type": "function_call_output", "call_id": "call_abc123", "output": "15 degrees"}


def test_openai_responses_chunk_parser_reasoning_summary():
    from litellm.completion_extras.litellm_responses_transformation.transformation import (
        OpenAiResponsesToChatCompletionStreamIterator,
    )
    from litellm.types.utils import Delta, ModelResponseStream, StreamingChoices

    iterator = OpenAiResponsesToChatCompletionStreamIterator(streaming_response=None, sync_stream=True)

    chunk = {
        "delta": "**Compar",
        "item_id": "rs_686d544208748198b6912e27b7c299c00e24bd875d35bade",
        "output_index": 0,
        "sequence_number": 4,
        "summary_index": 0,
        "type": "response.reasoning_summary_text.delta",
    }

    result = iterator.chunk_parser(chunk)

    assert isinstance(result, ModelResponseStream)
    assert len(result.choices) == 1
    choice = result.choices[0]
    assert isinstance(choice, StreamingChoices)
    assert choice.index == 0
    delta = choice.delta
    assert isinstance(delta, Delta)
    assert delta.content is None
    assert delta.reasoning_content == "**Compar"
    assert delta.tool_calls is None
    assert delta.function_call is None


def test_bridged_reasoning_summary_parts_rebuild_into_the_one_choice_they_streamed_on():
    from litellm.completion_extras.litellm_responses_transformation.transformation import (
        OpenAiResponsesToChatCompletionStreamIterator,
    )

    iterator = OpenAiResponsesToChatCompletionStreamIterator(streaming_response=None, sync_stream=True)
    events = (
        {"type": "response.reasoning_summary_part.added", "output_index": 0, "summary_index": 0},
        {
            "type": "response.reasoning_summary_text.delta",
            "delta": "First part.",
            "output_index": 0,
            "summary_index": 0,
        },
        {"type": "response.reasoning_summary_part.done", "output_index": 0, "summary_index": 0},
        {"type": "response.reasoning_summary_part.added", "output_index": 0, "summary_index": 1},
        {
            "type": "response.reasoning_summary_text.delta",
            "delta": "Second part.",
            "output_index": 0,
            "summary_index": 1,
        },
        {"type": "response.reasoning_summary_part.added", "output_index": 1, "summary_index": 0},
        {
            "type": "response.reasoning_summary_text.delta",
            "delta": "Next item.",
            "output_index": 1,
            "summary_index": 0,
        },
        {"type": "response.output_text.delta", "delta": "Answer", "output_index": 2, "content_index": 0},
    )

    rebuilt = litellm.stream_chunk_builder(chunks=[iterator.chunk_parser(event) for event in events])

    assert [(choice.index, choice.message.reasoning_content, choice.message.content) for choice in rebuilt.choices] == [
        (0, "First part. Second part. Next item.", "Answer")
    ]


def _cited_message(item_id: str, text: str, cited: str, url: str) -> Mapping[str, object]:
    start: Final = text.index(cited)
    citation: Final = {
        "type": "url_citation",
        "url": url,
        "title": cited,
        "start_index": start,
        "end_index": start + len(cited),
    }
    return {
        "type": "message",
        "id": item_id,
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": text, "annotations": [citation]}],
    }


def _cited_message_events(output_index: int, message: Mapping[str, object]) -> Sequence[Mapping[str, object]]:
    part: Final = cast(Sequence[Mapping[str, object]], message["content"])[0]
    address: Final = {"output_index": output_index, "item_id": message["id"], "content_index": 0}
    return (
        {"type": "response.output_text.delta", **address, "delta": part["text"], "logprobs": []},
        *(
            {"type": "response.output_text.annotation.added", **address, "annotation_index": index, "annotation": cite}
            for index, cite in enumerate(cast(Sequence[object], part["annotations"]))
        ),
    )


@pytest.mark.parametrize("response_format", [None, {"type": "json_object"}])
def test_bridged_chat_stream_carries_the_annotations_the_non_stream_reply_has(
    monkeypatch: pytest.MonkeyPatch, response_format: Mapping[str, object] | None
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    messages: Final = (
        _cited_message("msg_1", "Sunny in Paris. ", "Paris", "https://a.example"),
        _cited_message("msg_2", "Rain in Oslo.", "Oslo", "https://b.example"),
    )
    reply: Final = {
        "id": "resp_cited",
        "object": "response",
        "created_at": 0,
        "status": "completed",
        "model": "gpt-5-mini",
        "output": messages,
        "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
    }
    events: Final = (
        {"type": "response.created", "response": {**reply, "status": "in_progress", "output": []}},
        *itertools.chain.from_iterable(
            (
                *_cited_message_events(index, message),
                {
                    "type": "response.output_text.annotation.added",
                    "output_index": index,
                    "item_id": message["id"],
                    "content_index": 0,
                    "annotation_index": 1,
                    "annotation": {"type": "file_citation", "file_id": "file_1", "filename": "a.txt", "index": 0},
                },
                {"type": "response.output_item.done", "output_index": index, "item": message},
            )
            for index, message in enumerate(messages)
        ),
        {"type": "response.completed", "response": reply},
    )
    sse: Final = "".join(f"data: {json.dumps(event)}\n\n" for event in events)
    request: Final = {
        "model": "openai/responses/gpt-5-mini",
        "api_key": "test-key",
        "messages": [{"role": "user", "content": "weather?"}],
        **({"response_format": response_format} if response_format else {}),
    }

    def respond(http_request: httpx.Request) -> httpx.Response:
        if json.loads(http_request.content).get("stream"):
            return httpx.Response(200, text=sse, headers={"content-type": "text/event-stream"})
        return httpx.Response(200, json=reply)

    with respx.mock(assert_all_called=True) as router:
        router.post(url__startswith="https://api.openai.com/v1/responses").mock(side_effect=respond)
        whole: Final = litellm.completion(**request).choices[0].message
        chunks: Final = list(litellm.completion(**request, stream=True))

    deltas: Final = [choice.delta for choice in itertools.chain.from_iterable(chunk.choices for chunk in chunks)]
    streamed: Final = list(itertools.chain.from_iterable(getattr(delta, "annotations", None) or () for delta in deltas))
    streamed_text: Final = "".join(delta.content or "" for delta in deltas)
    rebuilt: Final = litellm.stream_chunk_builder(chunks=chunks).choices[0].message

    assert streamed_text == whole.content
    assert streamed == whole.annotations
    assert [streamed_text[a["start_index"] : a["end_index"]] for a in streamed] == [a["title"] for a in streamed]
    assert len(streamed) == (1 if response_format else 2)
    assert rebuilt.annotations == whole.annotations


def test_chunk_parser_string_output_text_delta_produces_text():
    from litellm.completion_extras.litellm_responses_transformation.transformation import (
        OpenAiResponsesToChatCompletionStreamIterator,
    )
    from litellm.types.utils import ModelResponseStream

    iterator = OpenAiResponsesToChatCompletionStreamIterator(streaming_response=None, sync_stream=True)

    chunk = {"type": "response.output_text.delta", "delta": "literal text"}

    result = iterator.chunk_parser(chunk)

    assert isinstance(result, ModelResponseStream)
    assert len(result.choices) == 1
    choice = result.choices[0]
    assert choice.delta.content == "literal text"
    assert choice.delta.tool_calls is None
    assert choice.finish_reason is None


def test_chunk_parser_enum_output_text_delta_produces_text():
    from litellm.completion_extras.litellm_responses_transformation.transformation import (
        OpenAiResponsesToChatCompletionStreamIterator,
    )
    from litellm.types.llms.openai import ResponsesAPIStreamEvents
    from litellm.types.utils import ModelResponseStream

    iterator = OpenAiResponsesToChatCompletionStreamIterator(streaming_response=None, sync_stream=True)

    chunk = {"type": ResponsesAPIStreamEvents.OUTPUT_TEXT_DELTA, "delta": "enum text"}

    result = iterator.chunk_parser(chunk)

    assert isinstance(result, ModelResponseStream)
    assert len(result.choices) == 1
    choice = result.choices[0]
    assert choice.delta.content == "enum text"
    assert choice.delta.tool_calls is None
    assert choice.finish_reason is None


def test_chunk_parser_function_call_added_produces_tool_use():
    from litellm.completion_extras.litellm_responses_transformation.transformation import (
        OpenAiResponsesToChatCompletionStreamIterator,
    )
    from litellm.types.llms.openai import ResponsesAPIStreamEvents
    from litellm.types.utils import ModelResponseStream

    iterator = OpenAiResponsesToChatCompletionStreamIterator(streaming_response=None, sync_stream=True)

    chunk = {
        "type": ResponsesAPIStreamEvents.OUTPUT_ITEM_ADDED,
        "arguments": '{"key": "value"}',
        "item": {"type": "function_call", "name": "fn", "call_id": "call-42"},
    }

    result = iterator.chunk_parser(chunk)

    assert isinstance(result, ModelResponseStream)
    assert len(result.choices) == 1
    choice = result.choices[0]
    assert choice.delta.tool_calls is not None
    assert len(choice.delta.tool_calls) == 1
    tool_call = choice.delta.tool_calls[0]
    assert tool_call.id == "call-42"
    assert tool_call.type == "function"
    assert tool_call.function.name == "fn"
    assert tool_call.function.arguments == '{"key": "value"}'
    assert choice.finish_reason is None


def test_streamed_function_call_namespace_replays_on_next_turn():
    from unittest.mock import Mock

    from litellm.completion_extras.litellm_responses_transformation.transformation import (
        LiteLLMResponsesTransformationHandler,
        OpenAiResponsesToChatCompletionStreamIterator,
    )
    from litellm.types.llms.openai import ResponsesAPIStreamEvents

    iterator = OpenAiResponsesToChatCompletionStreamIterator(streaming_response=None, sync_stream=True)
    streamed = iterator.chunk_parser(
        {
            "type": ResponsesAPIStreamEvents.OUTPUT_ITEM_ADDED,
            "item": {
                "type": "function_call",
                "name": "get_weather",
                "call_id": "call-ns",
                "arguments": '{"city": "Paris"}',
                "namespace": "get_weather",
            },
        }
    )
    tool_call = streamed.choices[0].delta.tool_calls[0].model_dump(exclude_none=True)

    request = LiteLLMResponsesTransformationHandler().transform_request(
        model="gpt-5.5",
        messages=[
            {"role": "user", "content": "weather in Paris"},
            {"role": "assistant", "content": None, "tool_calls": [tool_call]},
            {"role": "tool", "tool_call_id": "call-ns", "content": "sunny"},
        ],
        optional_params={},
        litellm_params={},
        headers={},
        litellm_logging_obj=Mock(),
    )

    function_calls = [item for item in request["input"] if item.get("type") == "function_call"]
    assert [call["namespace"] for call in function_calls] == ["get_weather"]


def test_function_level_namespace_replays_when_tool_call_level_is_missing():
    from litellm.completion_extras.litellm_responses_transformation.transformation import (
        LiteLLMResponsesTransformationHandler,
    )

    tool_call = {
        "id": "call-ns",
        "type": "function",
        "function": {
            "name": "get_weather",
            "arguments": '{"city": "Paris"}',
            "provider_specific_fields": {"namespace": "get_weather"},
        },
    }

    input_items, _ = LiteLLMResponsesTransformationHandler().convert_chat_completion_messages_to_responses_api(
        [
            {"role": "user", "content": "weather in Paris"},
            {"role": "assistant", "content": None, "tool_calls": [tool_call]},
            {"role": "tool", "tool_call_id": "call-ns", "content": "sunny"},
        ],
        include_namespace=True,
    )

    function_calls = [item for item in input_items if item.get("type") == "function_call"]
    assert [call["namespace"] for call in function_calls] == ["get_weather"]


def test_shared_converter_leaves_tool_search_items_and_namespace_out_by_default():
    from litellm.completion_extras.litellm_responses_transformation.transformation import (
        LiteLLMResponsesTransformationHandler,
    )

    tool_call = {
        "id": "call-ns",
        "type": "function",
        "function": {"name": "get_weather", "arguments": "{}"},
        "provider_specific_fields": {"namespace": "weather"},
    }
    search_items = [
        {"type": "tool_search_call", "id": "tsc_1", "arguments": {"paths": ["weather"]}},
        {"type": "tool_search_output", "id": "tso_1", "tools": [{"type": "function", "name": "get_weather"}]},
    ]

    input_items, _ = LiteLLMResponsesTransformationHandler().convert_chat_completion_messages_to_responses_api(
        [
            {"role": "user", "content": "weather in Paris"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [tool_call],
                "provider_specific_fields": {"tool_search_items": search_items},
            },
            {"role": "tool", "tool_call_id": "call-ns", "content": "sunny"},
        ]
    )

    assert input_items == [
        {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "weather in Paris"}]},
        {"type": "function_call", "call_id": "call-ns", "name": "get_weather", "arguments": "{}"},
        {"type": "function_call_output", "call_id": "call-ns", "output": "sunny"},
    ]


def test_streamed_tool_search_turn_replays_with_its_reasoning_item():
    from unittest.mock import Mock

    import litellm
    from litellm.completion_extras.litellm_responses_transformation.transformation import (
        LiteLLMResponsesTransformationHandler,
        OpenAiResponsesToChatCompletionStreamIterator,
    )
    from litellm.types.llms.openai import ResponsesAPIStreamEvents

    function_call = {
        "type": "function_call",
        "id": "fc_1",
        "name": "get_weather",
        "call_id": "call-ts",
        "arguments": '{"city": "Paris"}',
        "namespace": "get_weather",
        "status": "completed",
    }
    tool_search_call = {
        "type": "tool_search_call",
        "id": "tsc_1",
        "arguments": {"paths": ["get_weather"]},
        "call_id": None,
        "created_by": None,
        "execution": "server",
        "status": "completed",
    }
    tool_search_output = {
        "type": "tool_search_output",
        "id": "tso_1",
        "call_id": None,
        "execution": "server",
        "status": "completed",
        "tools": [{"type": "function", "name": "get_weather", "parameters": {}, "defer_loading": True}],
    }
    reasoning = {"type": "reasoning", "id": "rs_1", "encrypted_content": "enc", "summary": []}
    later_reasoning = {"type": "reasoning", "id": "rs_2", "encrypted_content": "enc_2", "summary": []}
    iterator = OpenAiResponsesToChatCompletionStreamIterator(streaming_response=None, sync_stream=True)
    chunks = [
        iterator.chunk_parser({"type": ResponsesAPIStreamEvents.OUTPUT_ITEM_ADDED, "item": function_call}),
        iterator.chunk_parser(
            {
                "type": "response.completed",
                "response": {
                    "id": "resp_1",
                    "status": "completed",
                    "output": [reasoning, tool_search_call, tool_search_output, later_reasoning, function_call],
                    "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
                },
            }
        ),
    ]
    user = {"role": "user", "content": "weather in Paris"}
    message = litellm.stream_chunk_builder(chunks, messages=[user]).choices[0].message

    request = LiteLLMResponsesTransformationHandler().transform_request(
        model="gpt-5.5",
        messages=[user, message.model_dump(), {"role": "tool", "tool_call_id": "call-ts", "content": "sunny"}],
        optional_params={"tools": [{"type": "tool_search"}]},
        litellm_params={},
        headers={},
        litellm_logging_obj=Mock(),
    )

    assert [(item["type"], item.get("id")) for item in request["input"][1:-1]] == [
        ("reasoning", "rs_1"),
        ("tool_search_call", "tsc_1"),
        ("tool_search_output", "tso_1"),
        ("reasoning", "rs_2"),
        ("function_call", None),
    ]
    assert request["input"][2] == {key: value for key, value in tool_search_call.items() if value is not None}
    assert request["input"][5]["namespace"] == "get_weather"


@pytest.mark.parametrize(
    "answer_item",
    [
        ResponseFunctionToolCall(
            type="function_call", id="fc_1", call_id="call_weather", name="get_weather", arguments="{}"
        ),
        ResponseOutputMessage(
            type="message",
            id="msg_1",
            role="assistant",
            status="completed",
            content=[ResponseOutputText(type="output_text", text="Rain.", annotations=[])],
        ),
    ],
    ids=["tool-call", "message"],
)
def test_every_reasoning_item_before_an_answer_reaches_an_openai_chat_message(answer_item: object) -> None:
    reasoning: Final = tuple(
        ResponseReasoningItem(
            type="reasoning",
            id=f"rs_{name}",
            summary=[Summary(type="summary_text", text=f"{name.title()}.")],
            encrypted_content=f"enc_{name}",
        )
        for name in ("first", "second")
    )

    message: Final = LiteLLMResponsesTransformationHandler._convert_response_output_to_choices(
        [*reasoning, answer_item], replay_openai_history=True
    )[0].message

    assert [item["id"] for item in message.reasoning_items] == ["rs_first", "rs_second"]
    assert message.reasoning_content == "First. Second."


def test_transform_response_with_reasoning_and_output():
    """Test transform_response handles ResponsesAPIResponse with reasoning items and output messages."""
    from unittest.mock import Mock

    from openai.types.responses import ResponseOutputMessage, ResponseOutputText
    from openai.types.responses.response_reasoning_item import (
        ResponseReasoningItem,
        Summary,
    )

    from litellm.completion_extras.litellm_responses_transformation.transformation import (
        LiteLLMResponsesTransformationHandler,
    )
    from litellm.types.llms.openai import (
        InputTokensDetails,
        OutputTokensDetails,
        ResponseAPIUsage,
        ResponsesAPIResponse,
    )
    from litellm.types.utils import ModelResponse, Usage

    handler = LiteLLMResponsesTransformationHandler()

    # Create the reasoning item with summary
    reasoning_summary = Summary(
        text="**Creating a poem**\n\nThe user wants a poem without constraints, which is great! I need to focus on keeping it original and evocative.",
        type="summary_text",
    )
    reasoning_item = ResponseReasoningItem(
        id="rs_04c8021b8b3188a00068e9ae08c2d8819d82268b129351a979",
        summary=[reasoning_summary],
        type="reasoning",
        content=None,
        encrypted_content=None,
        status=None,
    )

    # Create the output message with the poem
    poem_text = """I found a pocket of evening
hidden behind the gutters of the day —
a small, folded sky of blue
that hummed like a hush.

The streetlight rehearsed its first apology,
slowly pulling down the curtain
on the city's impatient laughter.
Windows blinked awake like tired eyes,
and the air remembered rain it once promised.

You walked by with a map of quiet in your hands,
tracing routes that led away from all the clocks.
For a moment the coffee shop's bell
tied our minutes together — bright and accidental —
and the world refined itself to the size of that bell's sound.

We did not name the solitude; we sipped it.
You left a warmth on the bench like a small sun,
and night stitched the rest into blue and shadow.
Tomorrow will bring its petitions and promises,
but for now the city breathes slow and wide,
and I learn to carry this small calm home."""

    output_text = ResponseOutputText(annotations=[], text=poem_text, type="output_text", logprobs=[])
    output_message = ResponseOutputMessage(
        id="msg_04c8021b8b3188a00068e9ae0b92f4819dac64d85b4abb67ec",
        content=[output_text],
        role="assistant",
        status="completed",
        type="message",
    )

    # Create usage information
    usage = ResponseAPIUsage(
        input_tokens=16,
        input_tokens_details=InputTokensDetails(audio_tokens=None, cached_tokens=0, text_tokens=None),
        output_tokens=195,
        output_tokens_details=OutputTokensDetails(reasoning_tokens=0, text_tokens=None),
        total_tokens=211,
        cost=None,
    )

    # Create the full ResponsesAPIResponse
    raw_response = ResponsesAPIResponse(
        id="resp_bGl0ZWxsbTpjdXN0b21fbGxtX3Byb3ZpZGVyOm9wZW5haTttb2RlbF9pZDpOb25lO3Jlc3BvbnNlX2lkOnJlc3BfMDRjODAyMWI4YjMxODhhMDAwNjhlOWFlMDgyYmZjODE5ZDhmNDk0OTI5MWMzMzM4YTc=",
        created_at=1760144904,
        error=None,
        incomplete_details=None,
        instructions=None,
        metadata={},
        model="gpt-5-mini-2025-08-07",
        object="response",
        output=[reasoning_item, output_message],
        parallel_tool_calls=True,
        temperature=1.0,
        tool_choice="auto",
        tools=[],
        top_p=1.0,
        max_output_tokens=None,
        previous_response_id=None,
        reasoning={"effort": "low", "summary": "detailed"},
        status="completed",
        text={"format": {"type": "text"}, "verbosity": "medium"},
        truncation="disabled",
        usage=usage,
        user=None,
        store=True,
        background=False,
        billing={"payer": "developer"},
        max_tool_calls=None,
        prompt_cache_key=None,
        safety_identifier=None,
        service_tier="default",
        top_logprobs=0,
    )

    # Create empty model_response
    model_response = ModelResponse(
        id="chatcmpl-42e863c4-7a31-4229-84f3-4c3a6eeb7610",
        created=1760144904,
        model=None,
        object="chat.completion",
        system_fingerprint=None,
        choices=[],
        usage=Usage(completion_tokens=0, prompt_tokens=0, total_tokens=0),
    )

    # Create mock objects for required parameters
    logging_obj = Mock()
    messages = [{"role": "user", "content": "Think of a poem, and then write it."}]
    request_data = {"model": "gpt-5-mini"}
    optional_params = {"reasoning_effort": "low", "extra_body": {}}
    litellm_params = {"acompletion": False, "api_key": None}
    encoding = Mock()

    # Call transform_response
    result = handler.transform_response(
        model="gpt-5-mini",
        raw_response=raw_response,
        model_response=model_response,
        logging_obj=logging_obj,
        request_data=request_data,
        messages=messages,
        optional_params=optional_params,
        litellm_params=litellm_params,
        encoding=encoding,
        api_key=None,
        json_mode=None,
    )

    # Assertions
    assert result.model == "gpt-5-mini"
    assert len(result.choices) == 1

    # Check the choice
    choice = result.choices[0]
    assert choice.finish_reason == "stop"
    assert choice.index == 0
    assert choice.message.role == "assistant"
    assert choice.message.content == poem_text

    # Check usage
    assert result.usage.prompt_tokens == 16
    assert result.usage.completion_tokens == 195
    assert result.usage.total_tokens == 211

    # Check reasoning content
    assert choice.message.reasoning_content == reasoning_summary.text

    print("✓ transform_response correctly handled reasoning items and output messages")


def _make_empty_responses_api_response(model: str = "gpt-5.4"):
    from litellm.types.llms.openai import ResponseAPIUsage, ResponsesAPIResponse

    return ResponsesAPIResponse(
        id="resp_from_stream",
        created_at=1760144904,
        error=None,
        incomplete_details=None,
        instructions=None,
        metadata={},
        model=model,
        object="response",
        output=[],
        parallel_tool_calls=True,
        temperature=1.0,
        tool_choice="auto",
        tools=[],
        top_p=1.0,
        max_output_tokens=None,
        previous_response_id=None,
        reasoning={"effort": "low", "summary": "detailed"},
        status="completed",
        text={"format": {"type": "text"}, "verbosity": "medium"},
        truncation="disabled",
        usage=ResponseAPIUsage(
            input_tokens=1,
            input_tokens_details=None,
            output_tokens=1,
            output_tokens_details=None,
            total_tokens=2,
            cost=None,
        ),
        user=None,
        store=True,
        background=False,
        billing={"payer": "developer"},
        max_tool_calls=None,
        prompt_cache_key=None,
        safety_identifier=None,
        service_tier="default",
        top_logprobs=0,
    )


def _make_empty_model_response():
    from litellm.types.utils import ModelResponse, Usage

    return ModelResponse(
        id="chatcmpl-test-recovered",
        created=1760144904,
        model=None,
        object="chat.completion",
        system_fingerprint=None,
        choices=[],
        usage=Usage(completion_tokens=0, prompt_tokens=0, total_tokens=0),
    )


def test_transform_response_recovers_empty_output_from_raw_sse():
    from litellm.completion_extras.litellm_responses_transformation.transformation import (
        LiteLLMResponsesTransformationHandler,
    )

    handler = LiteLLMResponsesTransformationHandler()

    raw_sse = "\n".join(
        [
            'data: {"type":"response.output_text.done","output_index":0,"content_index":0,"item_id":"msg_from_stream","text":"Recovered from SSE"}',
            'data: {"type":"response.completed","response":{"id":"resp_from_stream","object":"response","created_at":1760144904,"status":"completed","model":"gpt-5.4","output":[]}}',
            "data: [DONE]",
            "",
        ]
    )

    raw_response = _make_empty_responses_api_response()
    model_response = _make_empty_model_response()
    logging_obj = Mock()
    logging_obj.model_call_details = {"original_response": raw_sse}

    result = handler.transform_response(
        model="gpt-5.4",
        raw_response=raw_response,
        model_response=model_response,
        logging_obj=logging_obj,
        request_data={"model": "gpt-5.4"},
        messages=[{"role": "user", "content": "Reply with exactly: ok"}],
        optional_params={},
        litellm_params={},
        encoding=Mock(),
    )

    assert len(result.choices) == 1
    assert result.choices[0].message.content == "Recovered from SSE"


def test_transform_response_recovers_output_item_done_from_raw_sse():
    from litellm.completion_extras.litellm_responses_transformation.transformation import (
        LiteLLMResponsesTransformationHandler,
    )

    handler = LiteLLMResponsesTransformationHandler()

    raw_sse = "\n".join(
        [
            'data: {"type":"response.output_item.done","output_index":0,"item":{"type":"message","id":"msg_from_item","role":"assistant","status":"completed","content":[{"type":"output_text","text":"Recovered from output item","annotations":[]}]}}',
            'data: {"type":"response.completed","response":{"id":"resp_from_stream","object":"response","created_at":1760144904,"status":"completed","model":"gpt-5.4","output":[]}}',
            "data: [DONE]",
            "",
        ]
    )

    raw_response = _make_empty_responses_api_response()
    model_response = _make_empty_model_response()
    logging_obj = Mock()
    logging_obj.model_call_details = {"original_response": raw_sse}

    result = handler.transform_response(
        model="gpt-5.4",
        raw_response=raw_response,
        model_response=model_response,
        logging_obj=logging_obj,
        request_data={"model": "gpt-5.4"},
        messages=[{"role": "user", "content": "Reply with exactly: ok"}],
        optional_params={},
        litellm_params={},
        encoding=Mock(),
    )

    assert len(result.choices) == 1
    assert result.choices[0].message.content == "Recovered from output item"


def test_transform_response_recovers_output_item_done_from_whitespace_padded_raw_sse():
    from litellm.completion_extras.litellm_responses_transformation.transformation import (
        LiteLLMResponsesTransformationHandler,
    )

    handler = LiteLLMResponsesTransformationHandler()

    output_item_event = {
        "type": "response.output_item.done",
        "output_index": 0,
        "item": {
            "type": "message",
            "id": "msg_from_item",
            "role": "assistant",
            "status": "completed",
            "content": [
                {
                    "type": "output_text",
                    "text": "Recovered from padded output item",
                    "annotations": [],
                }
            ],
        },
    }
    completed_event = {
        "type": "response.completed",
        "response": {
            "id": "resp_from_stream",
            "object": "response",
            "created_at": 1760144904,
            "status": "completed",
            "model": "gpt-5.4",
            "output": [],
        },
    }
    raw_sse = "\n".join(
        [
            f"   data:  {json.dumps(output_item_event)}   ",
            f"\tdata: {json.dumps(completed_event)}",
            "data: [DONE]",
            "",
        ]
    )

    raw_response = _make_empty_responses_api_response()
    model_response = _make_empty_model_response()
    logging_obj = Mock()
    logging_obj.model_call_details = {"original_response": raw_sse}

    result = handler.transform_response(
        model="gpt-5.4",
        raw_response=raw_response,
        model_response=model_response,
        logging_obj=logging_obj,
        request_data={"model": "gpt-5.4"},
        messages=[{"role": "user", "content": "Reply with exactly: ok"}],
        optional_params={},
        litellm_params={},
        encoding=Mock(),
    )

    assert len(result.choices) == 1
    assert result.choices[0].message.content == "Recovered from padded output item"


def test_transform_response_preserves_output_item_when_text_done_arrives_later():
    from litellm.completion_extras.litellm_responses_transformation.transformation import (
        LiteLLMResponsesTransformationHandler,
    )

    handler = LiteLLMResponsesTransformationHandler()

    raw_sse = "\n".join(
        [
            'data: {"type":"response.output_item.done","output_index":0,"item":{"type":"message","id":"msg_from_item","role":"assistant","status":"completed","content":[{"type":"output_text","text":"Complete output item text","annotations":[]}]}}',
            'data: {"type":"response.output_text.done","output_index":0,"content_index":0,"item_id":"msg_from_stream","text":"Late text event"}',
            'data: {"type":"response.completed","response":{"id":"resp_from_stream","object":"response","created_at":1760144904,"status":"completed","model":"gpt-5.4","output":[]}}',
            "data: [DONE]",
            "",
        ]
    )

    raw_response = _make_empty_responses_api_response()
    model_response = _make_empty_model_response()
    logging_obj = Mock()
    logging_obj.model_call_details = {"original_response": raw_sse}

    result = handler.transform_response(
        model="gpt-5.4",
        raw_response=raw_response,
        model_response=model_response,
        logging_obj=logging_obj,
        request_data={"model": "gpt-5.4"},
        messages=[{"role": "user", "content": "Reply with exactly: ok"}],
        optional_params={},
        litellm_params={},
        encoding=Mock(),
    )

    assert len(result.choices) == 1
    assert result.choices[0].message.content == "Complete output item text"


def test_recover_output_items_merges_text_only_items_at_distinct_indices():
    """When OUTPUT_ITEM_DONE covers some indices and OUTPUT_TEXT_DONE covers
    others, both must be preserved instead of treating them as mutually
    exclusive fallbacks."""
    from litellm.completion_extras.litellm_responses_transformation.transformation import (
        LiteLLMResponsesTransformationHandler,
    )

    raw_sse = "\n".join(
        [
            'data: {"type":"response.output_item.done","output_index":0,"item":{"type":"message","id":"msg_item_0","role":"assistant","status":"completed","content":[{"type":"output_text","text":"From OUTPUT_ITEM_DONE","annotations":[]}]}}',
            'data: {"type":"response.output_text.done","output_index":1,"content_index":0,"item_id":"msg_text_1","text":"From OUTPUT_TEXT_DONE only"}',
            "data: [DONE]",
            "",
        ]
    )

    recovered = LiteLLMResponsesTransformationHandler._recover_output_items_from_raw_sse(raw_sse)

    assert len(recovered) == 2
    assert recovered[0]["id"] == "msg_item_0"
    assert recovered[0]["content"][0]["text"] == "From OUTPUT_ITEM_DONE"
    assert recovered[1]["id"] == "msg_text_1"
    assert recovered[1]["content"][0]["text"] == "From OUTPUT_TEXT_DONE only"


def test_recover_output_items_keeps_an_item_whose_text_holds_unicode_line_separators() -> None:
    from litellm.completion_extras.litellm_responses_transformation.transformation import (
        LiteLLMResponsesTransformationHandler,
    )

    item: Final = {
        "type": "message",
        "id": "msg_item_0",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": "From\u2028OUTPUT_ITEM\u2029DONE", "annotations": []}],
    }
    event: Final = {"type": "response.output_item.done", "output_index": 0, "item": item}
    raw_sse: Final = f"data: {json.dumps(event, ensure_ascii=False)}\ndata: [DONE]\n"

    assert LiteLLMResponsesTransformationHandler._recover_output_items_from_raw_sse(raw_sse) == [item]


def test_transform_response_prefers_completed_output_from_raw_sse():
    from litellm.completion_extras.litellm_responses_transformation.transformation import (
        LiteLLMResponsesTransformationHandler,
    )

    handler = LiteLLMResponsesTransformationHandler()

    raw_sse = "\n".join(
        [
            'data: {"type":"response.output_item.done","output_index":0,"item":{"type":"message","id":"msg_from_item","role":"assistant","status":"completed","content":[{"type":"output_text","text":"Earlier stream text","annotations":[]}]}}',
            'data: {"type":"response.completed","response":{"id":"resp_from_stream","object":"response","created_at":1760144904,"status":"completed","model":"gpt-5.4","output":[{"type":"message","id":"msg_from_completed","role":"assistant","status":"completed","content":[{"type":"output_text","text":"Authoritative completed text","annotations":[]}]}]}}',
            "data: [DONE]",
            "",
        ]
    )

    raw_response = _make_empty_responses_api_response()
    model_response = _make_empty_model_response()
    logging_obj = Mock()
    logging_obj.model_call_details = {"original_response": raw_sse}

    result = handler.transform_response(
        model="gpt-5.4",
        raw_response=raw_response,
        model_response=model_response,
        logging_obj=logging_obj,
        request_data={"model": "gpt-5.4"},
        messages=[{"role": "user", "content": "Reply with exactly: ok"}],
        optional_params={},
        litellm_params={},
        encoding=Mock(),
    )

    assert len(result.choices) == 1
    assert result.choices[0].message.content == "Authoritative completed text"


def test_convert_tools_to_responses_format():
    from litellm.completion_extras.litellm_responses_transformation.transformation import (
        LiteLLMResponsesTransformationHandler,
    )

    handler = LiteLLMResponsesTransformationHandler()

    tools = [{"type": "function", "function": {"name": "test", "arguments": "test"}}]

    result = handler._convert_tools_to_responses_format(tools)

    assert result[0]["name"] == "test"


def test_convert_tools_to_responses_format_passes_flat_function_tool_through():
    from litellm.completion_extras.litellm_responses_transformation.transformation import (
        LiteLLMResponsesTransformationHandler,
    )

    handler = LiteLLMResponsesTransformationHandler()
    flat_tool = {
        "type": "function",
        "name": "shell",
        "description": "Run a shell command",
        "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}, "required": ["cmd"]},
    }

    converted = handler._convert_tools_to_responses_format([flat_tool])

    assert converted == [flat_tool]


@pytest.mark.parametrize(
    ("tool", "expected_defer_loading"),
    [
        ({"type": "function", "function": {"name": "lookup"}, "defer_loading": True}, True),
        ({"type": "function", "function": {"name": "lookup", "defer_loading": True}}, True),
        ({"type": "function", "function": {"name": "lookup", "defer_loading": True}, "defer_loading": False}, False),
        ({"type": "function", "function": {"name": "lookup", "defer_loading": True}, "defer_loading": None}, True),
    ],
    ids=["tool-level", "function-level", "tool-level-wins", "null-tool-level-falls-back"],
)
def test_convert_tools_to_responses_format_keeps_defer_loading(tool, expected_defer_loading):
    from litellm.completion_extras.litellm_responses_transformation.transformation import (
        LiteLLMResponsesTransformationHandler,
    )

    converted = LiteLLMResponsesTransformationHandler()._convert_tools_to_responses_format(
        [{"type": "tool_search"}, tool]
    )

    assert converted == [
        {"type": "tool_search"},
        {
            "type": "function",
            "name": "lookup",
            "parameters": None,
            "strict": None,
            "description": None,
            "defer_loading": expected_defer_loading,
        },
    ]


_TOOL_SEARCH: Final = {"type": "tool_search"}


@pytest.mark.parametrize(
    "deferred_tool",
    [
        {"type": "function", "function": {"name": "lookup"}, "defer_loading": True},
        {"type": "function", "function": {"name": "lookup", "defer_loading": True}},
        {"type": "function", "name": "lookup", "defer_loading": True},
    ],
    ids=["tool-level", "function-level", "flat"],
)
@pytest.mark.parametrize(
    ("drop_params", "with_tool_search", "expected_defer_loading"),
    [(True, False, None), (True, True, True), (False, True, True)],
    ids=["drop-params-no-search", "drop-params-with-search", "no-drop-params-with-search"],
)
def test_transform_request_forwards_defer_loading_only_beside_tool_search(
    deferred_tool, drop_params, with_tool_search, expected_defer_loading
):
    tools: Final = [_TOOL_SEARCH, deferred_tool] if with_tool_search else [deferred_tool]

    result = LiteLLMResponsesTransformationHandler().transform_request(
        model="gpt-5.5",
        messages=[{"role": "user", "content": "What is the weather in Paris?"}],
        optional_params={"tools": tools},
        litellm_params={"drop_params": drop_params},
        headers={},
        litellm_logging_obj=Mock(),
    )

    lookup_tool: Final = next(tool for tool in result["tools"] if tool.get("name") == "lookup")
    assert lookup_tool.get("defer_loading") == expected_defer_loading


@pytest.mark.parametrize(
    "deferred_tool",
    [
        {"type": "function", "function": {"name": "lookup"}, "defer_loading": True},
        {"type": "function", "function": {"name": "lookup", "defer_loading": True}},
    ],
    ids=["tool-level", "function-level"],
)
@pytest.mark.parametrize("drop_params", [False, True], ids=["no-drop-params", "drop-params"])
@pytest.mark.parametrize(
    "tool_search_tool",
    [{"type": "tool_search", "execution": "client"}, {"type": "tool_search"}],
    ids=["client-only", "hosted-and-client"],
)
def test_transform_request_drops_defer_loading_beside_client_tool_search(deferred_tool, drop_params, tool_search_tool):
    tool_search_tools: Final = (
        [tool_search_tool]
        if tool_search_tool.get("execution") == "client"
        else [tool_search_tool, {"type": "tool_search", "execution": "client"}]
    )

    result = LiteLLMResponsesTransformationHandler().transform_request(
        model="gpt-5.5",
        messages=[{"role": "user", "content": "What is the weather in Paris?"}],
        optional_params={"tools": [*tool_search_tools, deferred_tool]},
        litellm_params={"drop_params": drop_params},
        headers={},
        litellm_logging_obj=Mock(),
    )

    lookup_tool: Final = next(tool for tool in result["tools"] if tool.get("name") == "lookup")
    assert "defer_loading" not in lookup_tool


@pytest.mark.parametrize("extra_body", ["abc", ["x"]], ids=["string", "list"])
def test_transform_request_rejects_a_non_object_extra_body_without_drop_params(extra_body, monkeypatch):
    monkeypatch.setattr(litellm, "drop_params", False)

    with pytest.raises(litellm.UnsupportedParamsError, match=r"extra_body.*drop_params"):
        LiteLLMResponsesTransformationHandler().transform_request(
            model="gpt-5.5",
            messages=[{"role": "user", "content": "Reply with the single word: ok"}],
            optional_params={"reasoning_effort": "low", "extra_body": extra_body},
            litellm_params={},
            headers={},
            litellm_logging_obj=Mock(),
        )


@pytest.mark.parametrize("extra_body", ["abc", ["x"]], ids=["string", "list"])
@pytest.mark.parametrize(
    ("global_drop_params", "litellm_params"),
    [(False, {"drop_params": True}), (True, {})],
    ids=["request-drop-params", "global-drop-params"],
)
def test_transform_request_drops_a_non_object_extra_body_under_drop_params(
    extra_body, global_drop_params, litellm_params, monkeypatch
):
    monkeypatch.setattr(litellm, "drop_params", global_drop_params)
    logging_obj: Final = Mock()

    def request(optional_params: dict[str, object]) -> dict[str, object]:
        return LiteLLMResponsesTransformationHandler().transform_request(
            model="gpt-5.5",
            messages=[{"role": "user", "content": "Reply with the single word: ok"}],
            optional_params=optional_params,
            litellm_params=dict(litellm_params),
            headers={},
            litellm_logging_obj=logging_obj,
        )

    assert request({"reasoning_effort": "low", "extra_body": extra_body}) == request({"reasoning_effort": "low"})


@pytest.mark.parametrize(
    "extra_body",
    [None, "", [], 0, False],
    ids=["null", "empty-string", "empty-list", "zero", "false"],
)
def test_transform_request_reads_an_empty_extra_body_as_absent_without_drop_params(extra_body, monkeypatch):
    monkeypatch.setattr(litellm, "drop_params", False)
    logging_obj: Final = Mock()

    def request(optional_params: dict[str, object]) -> dict[str, object]:
        return LiteLLMResponsesTransformationHandler().transform_request(
            model="gpt-5.5",
            messages=[{"role": "user", "content": "Reply with the single word: ok"}],
            optional_params=optional_params,
            litellm_params={},
            headers={},
            litellm_logging_obj=logging_obj,
        )

    assert request({"reasoning_effort": "low", "extra_body": extra_body}) == request({"reasoning_effort": "low"})


@pytest.mark.parametrize(
    "deferred_tool",
    [
        {"type": "function", "function": {"name": "lookup"}, "defer_loading": True},
        {"type": "function", "function": {"name": "lookup", "defer_loading": True}},
        {"type": "function", "name": "lookup", "defer_loading": True},
    ],
    ids=["tool-level", "function-level", "flat"],
)
def test_convert_tools_to_responses_format_rejects_deferred_tool_without_tool_search(deferred_tool):
    with pytest.raises(litellm.UnsupportedParamsError, match=r"tool_search.*drop_params"):
        LiteLLMResponsesTransformationHandler()._convert_tools_to_responses_format([deferred_tool])


@pytest.mark.parametrize(
    "tool",
    [
        {"type": "function", "function": {"name": "lookup"}, "defer_loading": False},
        {"type": "function", "name": "lookup", "defer_loading": False},
    ],
    ids=["nested", "flat"],
)
def test_convert_tools_to_responses_format_omits_false_defer_loading_without_tool_search(tool):
    converted: Final = LiteLLMResponsesTransformationHandler()._convert_tools_to_responses_format([tool])

    assert "defer_loading" not in converted[0]


@pytest.mark.parametrize(
    "tool",
    [
        {"type": "function", "function": {"name": "lookup"}, "defer_loading": "true"},
        {"type": "function", "function": {"name": "lookup", "defer_loading": "yes"}},
        {"type": "function", "name": "lookup", "defer_loading": "true"},
    ],
    ids=["tool-level", "function-level", "flat"],
)
def test_convert_tools_to_responses_format_rejects_non_bool_defer_loading_without_drop_params(tool):
    with pytest.raises(litellm.UnsupportedParamsError, match="defer_loading must be a boolean"):
        LiteLLMResponsesTransformationHandler()._convert_tools_to_responses_format([_TOOL_SEARCH, tool])


@pytest.mark.parametrize(
    "tool",
    [
        {"type": "function", "function": {"name": "lookup"}, "defer_loading": "true"},
        {"type": "function", "name": "lookup", "defer_loading": "true"},
    ],
    ids=["nested", "flat"],
)
def test_convert_tools_to_responses_format_drops_non_bool_defer_loading_under_drop_params(tool):
    converted: Final = LiteLLMResponsesTransformationHandler()._convert_tools_to_responses_format(
        [_TOOL_SEARCH, tool], drop_params=True
    )

    lookup_tool: Final = next(item for item in converted if item.get("name") == "lookup")
    assert "defer_loading" not in lookup_tool


def test_extract_extra_body_params_reasoning_effort_override():
    """Test that reasoning_effort from extra_body overrides top-level reasoning_effort"""
    from litellm.completion_extras.litellm_responses_transformation.transformation import (
        LiteLLMResponsesTransformationHandler,
    )

    handler = LiteLLMResponsesTransformationHandler()

    # Test case: reasoning_effort in extra_body (with summary) should override top-level string
    optional_params = {
        "reasoning_effort": "high",  # Top-level string
        "extra_body": {
            "reasoning_effort": {
                "effort": "high",
                "summary": {"type": "summary_text"},
            },  # More complete dict in extra_body
            "store": False,  # Supported param
            "custom_param": "will_stay_in_extra_body",  # Unsupported param
        },
    }

    result = handler._extract_extra_body_params(optional_params)

    # reasoning_effort from extra_body should override top-level
    assert result["reasoning_effort"] == {
        "effort": "high",
        "summary": {"type": "summary_text"},
    }

    # store should be extracted to top-level
    assert result["store"] is False

    # Unsupported keys stay in extra_body
    assert result["extra_body"] == {"custom_param": "will_stay_in_extra_body"}


def test_transform_request_forwards_unknown_extra_body_keys_and_lifts_supported_params():
    from litellm.completion_extras.litellm_responses_transformation.transformation import (
        LiteLLMResponsesTransformationHandler,
    )

    handler = LiteLLMResponsesTransformationHandler()
    caller_extra_body = {
        "store": False,
        "access_programs": {"cyber": "standard"},
    }
    request_data = handler.transform_request(
        model="gpt-6-sol",
        messages=[{"role": "user", "content": "hi"}],
        optional_params={"extra_body": caller_extra_body},
        litellm_params={"custom_llm_provider": "openai"},
        headers={},
        litellm_logging_obj=MagicMock(),
    )

    assert request_data["store"] is False
    assert request_data["extra_body"] == {"access_programs": {"cyber": "standard"}}
    assert caller_extra_body == {"store": False, "access_programs": {"cyber": "standard"}}


def test_transform_request_omits_extra_body_when_all_keys_are_lifted():
    from litellm.completion_extras.litellm_responses_transformation.transformation import (
        LiteLLMResponsesTransformationHandler,
    )

    handler = LiteLLMResponsesTransformationHandler()
    request_data = handler.transform_request(
        model="gpt-6-sol",
        messages=[{"role": "user", "content": "hi"}],
        optional_params={"extra_body": {"store": False}},
        litellm_params={"custom_llm_provider": "openai"},
        headers={},
        litellm_logging_obj=MagicMock(),
    )

    assert request_data["store"] is False
    assert "extra_body" not in request_data


def test_transform_request_merges_litellm_params_and_optional_params_extra_body():
    from litellm.completion_extras.litellm_responses_transformation.transformation import (
        LiteLLMResponsesTransformationHandler,
    )

    handler = LiteLLMResponsesTransformationHandler()
    request_data = handler.transform_request(
        model="gpt-6-sol",
        messages=[{"role": "user", "content": "hi"}],
        optional_params={
            "extra_body": {
                "access_programs": {"cyber": "override"},
                "request_flag": True,
            }
        },
        litellm_params={
            "custom_llm_provider": "openai",
            "extra_body": {
                "access_programs": {"cyber": "standard"},
                "deployment_flag": "kept",
            },
        },
        headers={},
        litellm_logging_obj=MagicMock(),
    )

    assert request_data["extra_body"] == {
        "access_programs": {"cyber": "override"},
        "deployment_flag": "kept",
        "request_flag": True,
    }


def test_transform_request_drops_reserved_keys_from_extra_body():
    from litellm.completion_extras.litellm_responses_transformation.transformation import (
        LiteLLMResponsesTransformationHandler,
    )

    handler = LiteLLMResponsesTransformationHandler()
    request_data = handler.transform_request(
        model="gpt-6-sol",
        messages=[{"role": "user", "content": "hi"}],
        optional_params={
            "extra_body": {
                "conversation": "conv_other_tenant",
                "input": "bypassed_prompt",
                "model": "hijacked-model",
                "access_programs": {"cyber": "standard"},
            }
        },
        litellm_params={
            "custom_llm_provider": "openai",
            "extra_body": {"input": "deployment_injected", "conversation": "conv_deployment"},
        },
        headers={},
        litellm_logging_obj=MagicMock(),
    )

    assert request_data["model"] == "gpt-6-sol"
    assert request_data["extra_body"] == {"access_programs": {"cyber": "standard"}}
    assert "conversation" not in request_data
    assert request_data["input"] == [
        {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hi"}]}
    ]


@pytest.mark.parametrize(
    ("optional_params", "expected_reasoning", "expected_sent_effort"),
    [
        pytest.param({}, None, None, id="no-reasoning"),
        pytest.param({"reasoning_effort": "low"}, {"effort": "low"}, "low", id="effort"),
        pytest.param(
            {"reasoning_effort": "low", "reasoning": {"effort": "high"}},
            {"effort": "high"},
            "high",
            id="reasoning-object-after-effort",
        ),
        pytest.param(
            {"reasoning": {"effort": "high"}, "reasoning_effort": "low"},
            {"effort": "low"},
            "low",
            id="effort-after-reasoning-object",
        ),
        pytest.param(
            {"reasoning_effort": "low", "reasoning": None}, {"effort": "low"}, "low", id="unset-reasoning-object"
        ),
        pytest.param(
            {
                "reasoning_effort": {"effort": "low", "summary": "auto"},
                "extra_body": {"reasoning": {"summary": "auto"}},
            },
            {"summary": "auto"},
            None,
            id="summary-only-reasoning-object-in-extra-body",
        ),
        pytest.param(
            {"reasoning_effort": "low", "extra_body": {"reasoning_effort": "high", "reasoning": {"effort": "medium"}}},
            {"effort": "medium"},
            "medium",
            id="reasoning-object-after-effort-in-extra-body",
        ),
        pytest.param(
            {"extra_body": {"reasoning": {"effort": "medium"}, "reasoning_effort": "high"}},
            {"effort": "high"},
            "high",
            id="effort-after-reasoning-object-in-extra-body",
        ),
        pytest.param(
            {"reasoning_effort": {"summary": "auto"}, "extra_body": {"reasoning_effort": "high"}},
            {"effort": "high", "summary": "auto"},
            "high",
            id="effort-in-extra-body-keeps-the-requested-summary",
        ),
        pytest.param({"extra_body": {"reasoning": "high"}}, "high", None, id="reasoning-that-is-not-an-object"),
    ],
)
def test_sent_reasoning_effort_is_the_effort_transform_request_sends(
    optional_params: Mapping[str, object],
    expected_reasoning: object,
    expected_sent_effort: str | None,
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.delenv("LITELLM_REASONING_AUTO_SUMMARY", raising=False)
    handler: Final = LiteLLMResponsesTransformationHandler()
    bridge_params: Final = copy.deepcopy(dict(optional_params))

    sent_effort: Final = handler.sent_reasoning_effort(bridge_params)
    request: Final = handler.transform_request(
        model="gpt-5.6",
        messages=[{"role": "user", "content": "hello"}],
        optional_params=bridge_params,
        litellm_params={},
        headers={},
        litellm_logging_obj=Mock(),
    )

    assert request.get("reasoning") == expected_reasoning
    assert sent_effort == expected_sent_effort


def test_transform_request_system_only_message_maps_to_system_input_item():
    """System-only requests must not send input=[] to the Responses API.

    OpenAI rejects both input=[] and input="". When the only message is a
    system message, carry it as a system-role input item (single copy, correct
    role) rather than leaving input empty or duplicating it into instructions.
    """
    handler = LiteLLMResponsesTransformationHandler()
    logging_obj = Mock()
    messages = [{"role": "system", "content": "You are a helpful assistant."}]

    result = handler.transform_request(
        model="gpt-5.3-codex",
        messages=messages,
        optional_params={},
        litellm_params={},
        headers={},
        litellm_logging_obj=logging_obj,
    )

    assert result["input"] == [
        {
            "type": "message",
            "role": "system",
            "content": [{"type": "input_text", "text": "You are a helpful assistant."}],
        }
    ]
    # System content lives in input only; not duplicated into instructions.
    assert not result.get("instructions")


_JSON_SYSTEM_PROMPT: Final = "You output JSON objects."
_PLAIN_USER_ITEM: Final = {
    "type": "message",
    "role": "user",
    "content": [{"type": "input_text", "text": "List three colors."}],
}
_COLORS_SCHEMA: Final = {
    "type": "json_schema",
    "json_schema": {"name": "colors", "schema": {"type": "object", "properties": {}}},
}


@pytest.mark.parametrize(
    ("response_format", "expected_input", "expected_instructions"),
    [
        (
            {"type": "json_object"},
            [
                {"type": "message", "role": "system", "content": [{"type": "input_text", "text": _JSON_SYSTEM_PROMPT}]},
                _PLAIN_USER_ITEM,
            ],
            None,
        ),
        (
            _COLORS_SCHEMA,
            [
                {"type": "message", "role": "system", "content": [{"type": "input_text", "text": _JSON_SYSTEM_PROMPT}]},
                _PLAIN_USER_ITEM,
            ],
            None,
        ),
    ],
    ids=["json_object_keeps_system_in_input", "json_schema_keeps_system_in_input"],
)
def test_transform_request_json_object_keeps_system_prompt_where_the_json_word_check_reads_it(
    response_format, expected_input, expected_instructions
):
    result = LiteLLMResponsesTransformationHandler().transform_request(
        model="gpt-5.4-mini",
        messages=[
            {"role": "system", "content": _JSON_SYSTEM_PROMPT},
            {"role": "user", "content": "List three colors."},
        ],
        optional_params={"store": False, "response_format": response_format},
        litellm_params={"custom_llm_provider": "openai"},
        headers={},
        litellm_logging_obj=Mock(),
    )

    assert (result["input"], result.get("instructions")) == (expected_input, expected_instructions), result


def test_transform_request_single_char_keys_not_matched():
    """Test that single-character keys are not incorrectly matched to 'metadata' or 'previous_response_id'

    This is a regression test for a bug where:
    - key in ("metadata") was used instead of key == "metadata"
    - In Python, ("metadata") is a string, not a tuple
    - So "m" in ("metadata") returns True (character in string)
    - This caused single-char keys like "m", "e", "t", etc. to incorrectly match
    """
    from litellm.completion_extras.litellm_responses_transformation.transformation import (
        LiteLLMResponsesTransformationHandler,
    )

    handler = LiteLLMResponsesTransformationHandler()

    # Create mock objects
    logging_obj = Mock()

    messages = [{"role": "user", "content": "test"}]

    # Test with single-character keys that are in "metadata" string
    # These should NOT be treated as metadata
    optional_params = {
        "m": "should_not_be_metadata",  # "m" is in "metadata"
        "e": "should_not_be_metadata",  # "e" is in "metadata"
        "t": "should_not_be_metadata",  # "t" is in "metadata"
        "p": "should_not_be_previous_response_id",  # "p" is in "previous_response_id"
        "r": "should_not_be_previous_response_id",  # "r" is in "previous_response_id"
    }

    litellm_params = {}
    headers = {}

    result = handler.transform_request(
        model="gpt-4",
        messages=messages,
        optional_params=optional_params,
        litellm_params=litellm_params,
        headers=headers,
        litellm_logging_obj=logging_obj,
    )

    # Verify that single-char keys were NOT mapped to metadata or previous_response_id
    assert result.get("metadata") != "should_not_be_metadata"
    assert result.get("previous_response_id") != "should_not_be_previous_response_id"

    # Now test that the actual keys DO work correctly
    optional_params_correct = {"metadata": {"user_id": "123"}}

    result_correct = handler.transform_request(
        model="gpt-4",
        messages=messages,
        optional_params=optional_params_correct,
        litellm_params=litellm_params,
        headers=headers,
        litellm_logging_obj=logging_obj,
    )

    # Verify that the correct keys ARE mapped properly
    assert result_correct.get("metadata") == {"user_id": "123"}

    print("✓ Single-character keys are not incorrectly matched to metadata/previous_response_id")


# =============================================================================
# Tests for issue #17246: Streaming tool_calls dropped when text + tool_calls
# =============================================================================


def test_message_done_does_not_emit_is_finished():
    """
    Test that OUTPUT_ITEM_DONE for a message does NOT emit is_finished=True.
    This is the core fix for issue #17246.

    Before fix: message completion emitted is_finished=True, causing tool_calls
    that came after to be dropped.
    """
    from litellm.completion_extras.litellm_responses_transformation.transformation import (
        OpenAiResponsesToChatCompletionStreamIterator,
    )

    iterator = OpenAiResponsesToChatCompletionStreamIterator(streaming_response=None, sync_stream=True)

    chunk = {
        "type": "response.output_item.done",
        "item": {"type": "message", "content": []},
    }

    result = iterator.chunk_parser(chunk)

    # After the fix, message completion should NOT set finish_reason
    # ModelResponseStream doesn't have is_finished - check finish_reason instead
    assert len(result.choices) > 0, "result should have choices"
    assert result.choices[0].finish_reason is None or result.choices[0].finish_reason == "", (
        "message completion should not emit finish_reason"
    )


def test_response_completed_emits_is_finished():
    """
    Test that response.completed DOES emit is_finished=True.
    This ensures streaming ends properly after ALL output items are sent.
    """
    from litellm.completion_extras.litellm_responses_transformation.transformation import (
        OpenAiResponsesToChatCompletionStreamIterator,
    )

    iterator = OpenAiResponsesToChatCompletionStreamIterator(streaming_response=None, sync_stream=True)

    chunk = {"type": "response.completed"}

    result = iterator.chunk_parser(chunk)

    # response.completed should emit finish_reason='stop'
    assert len(result.choices) > 0, "result should have choices"
    assert result.choices[0].finish_reason == "stop", "response.completed should emit finish_reason='stop'"


_BRIDGED_PROMPT: Final = "What is the capital of France?"
_BRIDGED_REPLY: Final = "The capital of France is Paris."


def _bridged_responses_sse(
    usage: Mapping[str, object],
    early_usage: Mapping[str, object] | None = None,
    terminal_type: str = "response.completed",
) -> bytes:
    response: Final = {
        "id": "resp_bridged",
        "object": "response",
        "created_at": 1,
        "model": "gpt-4o-mini",
        "output": [],
    }
    in_progress: Final = {
        **response,
        "status": "in_progress",
        **({} if early_usage is None else {"usage": early_usage}),
    }
    events: Final = (
        {"type": "response.created", "sequence_number": 0, "response": in_progress},
        {"type": "response.in_progress", "sequence_number": 1, "response": in_progress},
        {
            "type": "response.output_text.delta",
            "sequence_number": 2,
            "item_id": "msg_1",
            "output_index": 0,
            "content_index": 0,
            "delta": _BRIDGED_REPLY,
        },
        {
            "type": terminal_type,
            "sequence_number": 3,
            "response": {**response, "status": terminal_type.removeprefix("response."), "usage": usage},
        },
    )
    return b"".join(f"data: {json.dumps(event)}\n\n".encode() for event in events)


class _ThreadRecordingEstimator:
    def __init__(self) -> None:
        self.threads: tuple[int, ...] = ()

    def __call__(
        self,
        model: str,
        request_input: object,
        responses_api_request: Mapping[str, object],
        generated_text: str,
        *,
        generated_reasoning: str,
        use_default_image_token_count: bool,
    ) -> ResponseAPIUsage | None:
        self.threads = (*self.threads, threading.get_ident())
        return _estimate_usage_safely(
            model,
            request_input,
            responses_api_request,
            generated_text,
            generated_reasoning=generated_reasoning,
            use_default_image_token_count=use_default_image_token_count,
        )


class _ProviderStreamThatSendsItsWholeAnswerAtOnce(httpx.SyncByteStream, httpx.AsyncByteStream):
    def __init__(self) -> None:
        self.closed = False

    @staticmethod
    def _frames() -> tuple[bytes, ...]:
        created: Final = {
            "type": "response.created",
            "sequence_number": 0,
            "response": {
                "id": "resp_cut",
                "object": "response",
                "created_at": 1700000000,
                "model": "gpt-4o-mini",
                "status": "in_progress",
                "output": [],
                "parallel_tool_calls": True,
                "tool_choice": "auto",
                "tools": [],
            },
        }
        deltas: Final = tuple(
            {
                "type": "response.output_text.delta",
                "sequence_number": sequence_number,
                "item_id": "msg_cut",
                "output_index": 0,
                "content_index": 0,
                "delta": f"word {sequence_number} ",
            }
            for sequence_number in range(1, 50)
        )
        return tuple(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n".encode() for event in (created, *deltas))

    def __iter__(self) -> Iterator[bytes]:
        yield from self._frames()

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for frame in self._frames():
            yield frame

    def close(self) -> None:
        self.closed = True

    async def aclose(self) -> None:
        self.closed = True


def _bridged_chat_stream(
    provider_stream: _ProviderStreamThatSendsItsWholeAnswerAtOnce, sync: bool
) -> CustomStreamWrapper:
    from litellm.completion_extras.litellm_responses_transformation.transformation import (
        OpenAiResponsesToChatCompletionStreamIterator,
    )
    from litellm.litellm_core_utils.litellm_logging import Logging as LitellmLogging
    from litellm.llms.openai.responses.transformation import OpenAIResponsesAPIConfig
    from litellm.responses.streaming_iterator import (
        ResponsesAPIStreamingIterator,
        SyncResponsesAPIStreamingIterator,
    )

    logging_obj: Final = LitellmLogging(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "tell me a story"}],
        stream=True,
        call_type="completion" if sync else "acompletion",
        start_time=datetime.datetime(2026, 1, 1),
        litellm_call_id="bridged-chat-cut",
        function_id="bridged-chat-cut",
    )
    responses_stream_type: Final = SyncResponsesAPIStreamingIterator if sync else ResponsesAPIStreamingIterator
    return CustomStreamWrapper(
        completion_stream=OpenAiResponsesToChatCompletionStreamIterator(
            streaming_response=responses_stream_type(
                response=httpx.Response(200, stream=provider_stream),
                model="gpt-4o-mini",
                responses_api_provider_config=OpenAIResponsesAPIConfig(),
                logging_obj=logging_obj,
                request_data={"model": "gpt-4o-mini", "input": "tell me a story"},
                custom_llm_provider="openai",
            ),
            sync_stream=sync,
        ),
        model="gpt-4o-mini",
        custom_llm_provider="openai",
        logging_obj=logging_obj,
    )


@pytest.mark.asyncio
async def test_closing_a_bridged_chat_stream_mid_answer_closes_the_provider_stream_it_relays() -> None:
    provider_stream: Final = _ProviderStreamThatSendsItsWholeAnswerAtOnce()
    chat_stream: Final = _bridged_chat_stream(provider_stream, sync=False)

    first_chunk: Final = await chat_stream.__anext__()
    await chat_stream.aclose()

    assert first_chunk.choices[0].delta.content == "word 1 "
    assert provider_stream.closed is True


def test_closing_a_sync_bridged_chat_stream_mid_answer_closes_the_provider_stream_it_relays() -> None:
    provider_stream: Final = _ProviderStreamThatSendsItsWholeAnswerAtOnce()
    chat_stream: Final = _bridged_chat_stream(provider_stream, sync=True)

    first_chunk: Final = next(chat_stream)
    chat_stream.close()

    assert first_chunk.choices[0].delta.content == "word 1 "
    assert provider_stream.closed is True


async def _relayed(stream: AsyncIterator[object]) -> AsyncIterator[object]:
    async for event in stream:
        yield event


def _served_by_router(served: BaseResponsesAPIStreamingIterator, primary: BaseResponsesAPIStreamingIterator) -> object:
    from litellm.router_rust.invoke.streaming import FallbackResponsesStreamWrapper

    wrapper: Final = FallbackResponsesStreamWrapper(
        async_generator=_relayed(served), attempt=Mock(), source_iterator=primary
    )
    if served is not primary:
        wrapper.adopt_fallback_headers(served)
    return wrapper


@pytest.mark.parametrize(
    "router", [None, "primary", "fallback"], ids=["direct", "router_served_primary", "router_served_fallback"]
)
@pytest.mark.parametrize("terminal_type", ["response.completed", "response.incomplete"])
@pytest.mark.parametrize(
    "early_usage",
    [None, {"input_tokens": None, "output_tokens": None, "total_tokens": None}],
    ids=["early_events_without_usage", "early_events_with_null_counts"],
)
@pytest.mark.parametrize(
    ("usage", "served", "estimates"),
    [
        ({"input_tokens": 12, "output_tokens": None, "total_tokens": 30}, lambda estimated_output: (12, 18, 30), 0),
        ({"input_tokens": "many", "output_tokens": 6, "total_tokens": 30}, lambda estimated_output: (24, 6, 30), 0),
        (
            {"input_tokens": 12, "output_tokens": 2.5, "total_tokens": None},
            lambda estimated_output: (12, estimated_output, 12 + estimated_output),
            1,
        ),
    ],
    ids=["null_output_with_total", "unparseable_input_with_total", "fractional_output_without_total"],
)
async def test_chat_stream_bridged_to_the_responses_api_serves_missing_usage_counts_filled(
    usage: Mapping[str, object],
    served: Callable[[int], tuple[int, int, int]],
    estimates: int,
    early_usage: Mapping[str, object] | None,
    terminal_type: str,
    router: str | None,
) -> None:
    from litellm.completion_extras.litellm_responses_transformation.transformation import (
        OpenAiResponsesToChatCompletionStreamIterator,
    )
    from litellm.litellm_core_utils.litellm_logging import Logging as LitellmLogging
    from litellm.llms.openai.responses.transformation import OpenAIResponsesAPIConfig
    from litellm.responses.streaming_iterator import ResponsesAPIStreamingIterator

    estimated_output: Final = litellm.token_counter(
        model="gpt-4o-mini", text=_BRIDGED_REPLY, count_response_tokens=True
    )
    estimator: Final = _ThreadRecordingEstimator()
    logging_obj: Final = LitellmLogging(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": _BRIDGED_PROMPT}],
        stream=True,
        call_type="acompletion",
        start_time=datetime.datetime(2026, 1, 1),
        litellm_call_id="bridged-chat-usage",
        function_id="bridged-chat-usage",
    )
    responses_stream: Final = ResponsesAPIStreamingIterator(
        response=httpx.Response(200, content=_bridged_responses_sse(usage, early_usage, terminal_type)),
        model="gpt-4o-mini",
        responses_api_provider_config=OpenAIResponsesAPIConfig(),
        logging_obj=logging_obj,
        request_data={"model": "gpt-4o-mini", "input": _BRIDGED_PROMPT},
        custom_llm_provider="openai",
        estimate_usage=estimator,
    )
    failed_primary: Final = ResponsesAPIStreamingIterator(
        response=httpx.Response(200, content=b""),
        model="gpt-4o-mini",
        responses_api_provider_config=OpenAIResponsesAPIConfig(),
        logging_obj=logging_obj,
        request_data={"model": "gpt-4o-mini", "input": _BRIDGED_PROMPT},
        custom_llm_provider="openai",
    )
    bridge: Final = OpenAiResponsesToChatCompletionStreamIterator(
        streaming_response=(
            responses_stream
            if router is None
            else _served_by_router(responses_stream, responses_stream if router == "primary" else failed_primary)
        ),
        sync_stream=False,
    )

    served_usages: Final = [chunk.usage async for chunk in bridge if getattr(chunk, "usage", None) is not None]

    assert estimated_output > 0
    assert [(chunk.prompt_tokens, chunk.completion_tokens, chunk.total_tokens) for chunk in served_usages] == [
        served(estimated_output)
    ]
    assert len(estimator.threads) == estimates
    assert threading.get_ident() not in estimator.threads


def test_response_completed_with_function_calls_emits_tool_calls_finish_reason():
    """
    Test that response.completed with function_call items in output emits finish_reason='tool_calls'.

    This is a regression test for an issue where response.completed always returned
    finish_reason='stop' even when the response contained tool calls, causing agents
    like OpenCode to incorrectly conclude the stream ended without tools to execute.

    When the response.completed event includes function_call items in its output,
    the finish_reason should be 'tool_calls' to signal the client that tools need
    to be executed.
    """
    from litellm.completion_extras.litellm_responses_transformation.transformation import (
        OpenAiResponsesToChatCompletionStreamIterator,
    )

    iterator = OpenAiResponsesToChatCompletionStreamIterator(streaming_response=None, sync_stream=True)

    # Simulate a response.completed event with function_call in output
    # This matches what Azure/OpenAI sends for gpt-5.1-codex-mini and similar models
    chunk = {
        "type": "response.completed",
        "response": {
            "id": "resp_123",
            "status": "completed",
            "output": [
                {
                    "type": "function_call",
                    "id": "call_abc123",
                    "call_id": "call_abc123",
                    "name": "read_file",
                    "arguments": '{"path": "/tmp/test.py"}',
                    "status": "completed",
                }
            ],
        },
    }

    result = iterator.chunk_parser(chunk)

    # response.completed with function_call should emit finish_reason='tool_calls'
    assert len(result.choices) > 0, "result should have choices"
    assert result.choices[0].finish_reason == "tool_calls", (
        "response.completed with function_call output should emit finish_reason='tool_calls'"
    )


def test_response_completed_with_message_only_emits_stop_finish_reason():
    """
    Test that response.completed with only message output (no function_call) emits finish_reason='stop'.
    """
    from litellm.completion_extras.litellm_responses_transformation.transformation import (
        OpenAiResponsesToChatCompletionStreamIterator,
    )

    iterator = OpenAiResponsesToChatCompletionStreamIterator(streaming_response=None, sync_stream=True)

    # Simulate a response.completed event with only message output
    chunk = {
        "type": "response.completed",
        "response": {
            "id": "resp_456",
            "status": "completed",
            "output": [
                {
                    "type": "message",
                    "id": "msg_xyz",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "Hello, world!"}],
                    "status": "completed",
                }
            ],
        },
    }

    result = iterator.chunk_parser(chunk)

    # response.completed with only message should emit finish_reason='stop'
    assert len(result.choices) > 0, "result should have choices"
    assert result.choices[0].finish_reason == "stop", (
        "response.completed with only message output should emit finish_reason='stop'"
    )


def test_response_completed_preserves_usage_with_cached_tokens():
    """
    Test that response.completed correctly translates Responses API usage
    (input_tokens_details) to chat completion usage (prompt_tokens_details).

    This is a regression test for an issue where streaming with models that
    use the Responses API bridge (e.g. gpt-5.2-codex) would drop
    prompt_tokens_details, causing cached_tokens to always be None.
    """
    from litellm.completion_extras.litellm_responses_transformation.transformation import (
        OpenAiResponsesToChatCompletionStreamIterator,
    )

    iterator = OpenAiResponsesToChatCompletionStreamIterator(streaming_response=None, sync_stream=True)

    chunk = {
        "type": "response.completed",
        "response": {
            "id": "resp_789",
            "status": "completed",
            "output": [
                {
                    "type": "message",
                    "id": "msg_abc",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "Six"}],
                    "status": "completed",
                }
            ],
            "usage": {
                "input_tokens": 1226,
                "output_tokens": 5,
                "total_tokens": 1231,
                "input_tokens_details": {"cached_tokens": 1024},
                "output_tokens_details": {"reasoning_tokens": 0},
            },
        },
    }

    result = iterator.chunk_parser(chunk)

    assert result.usage is not None, "usage should be set on response.completed chunk"
    assert result.usage.prompt_tokens == 1226, "prompt_tokens should map from input_tokens"
    assert result.usage.completion_tokens == 5, "completion_tokens should map from output_tokens"
    assert result.usage.prompt_tokens_details is not None, "prompt_tokens_details should be set"
    assert result.usage.prompt_tokens_details.cached_tokens == 1024, (
        "cached_tokens should be preserved from input_tokens_details"
    )


def test_function_call_done_emits_is_finished():
    """
    Test that OUTPUT_ITEM_DONE for a function_call does NOT emit finish_reason.
    The response.completed event handles the terminal finish_reason correctly.
    Emitting finish_reason here would prematurely terminate the stream in multi-tool
    scenarios (same fix as #17246 for the message-type branch).
    """
    from litellm.completion_extras.litellm_responses_transformation.transformation import (
        OpenAiResponsesToChatCompletionStreamIterator,
    )

    iterator = OpenAiResponsesToChatCompletionStreamIterator(streaming_response=None, sync_stream=True)

    chunk = {
        "type": "response.output_item.done",
        "item": {
            "type": "function_call",
            "name": "get_weather",
            "call_id": "call_123",
            "arguments": '{"location": "Tokyo"}',
        },
    }

    result = iterator.chunk_parser(chunk)

    # function_call completion should NOT emit finish_reason — response.completed handles it
    assert len(result.choices) > 0, "result should have choices"
    assert result.choices[0].finish_reason is None, (
        "output_item.done for function_call must not emit finish_reason; "
        "response.completed is responsible for the terminal finish_reason"
    )
    assert not result.choices[0].delta.tool_calls, (
        "output_item.done for function_call must not include a duplicate tool_calls delta"
    )


def _tool_item(output_index: int, arguments: str) -> dict[str, object]:
    return {
        "type": "function_call",
        "id": f"fc_{output_index}",
        "call_id": f"call_{output_index}",
        "name": "simple_add",
        "arguments": arguments,
    }


def _custom_tool_item(output_index: int, tool_input: str) -> dict[str, object]:
    return {
        "type": "custom_tool_call",
        "id": f"ctc_{output_index}",
        "call_id": f"call_{output_index}",
        "name": "apply_patch",
        "input": tool_input,
    }


def _item_event(event_type: str, output_index: int, item: dict[str, object]) -> dict[str, object]:
    return {"type": event_type, "output_index": output_index, "item": item}


def _tool_added(output_index: int) -> dict[str, object]:
    return _item_event("response.output_item.added", output_index, _tool_item(output_index, ""))


def _tool_arguments_delta(output_index: int, delta: str) -> dict[str, object]:
    return {"type": "response.function_call_arguments.delta", "output_index": output_index, "delta": delta}


def _tool_arguments_done(output_index: int, arguments: str) -> dict[str, object]:
    return {"type": "response.function_call_arguments.done", "output_index": output_index, "arguments": arguments}


def _tool_item_done(output_index: int, arguments: str) -> dict[str, object]:
    return _item_event("response.output_item.done", output_index, _tool_item(output_index, arguments))


def _custom_tool_added(output_index: int) -> dict[str, object]:
    return _item_event("response.output_item.added", output_index, _custom_tool_item(output_index, ""))


def _custom_tool_input_delta(output_index: int, delta: str) -> dict[str, object]:
    return {"type": "response.custom_tool_call_input.delta", "output_index": output_index, "delta": delta}


def _custom_tool_input_done(output_index: int, tool_input: str) -> dict[str, object]:
    return {"type": "response.custom_tool_call_input.done", "output_index": output_index, "input": tool_input}


def _custom_tool_item_done(output_index: int, tool_input: str) -> dict[str, object]:
    return _item_event("response.output_item.done", output_index, _custom_tool_item(output_index, tool_input))


_ADD_5_7: Final = '{"a":5,"b":7}'
_ADD_1_2: Final = '{"a":1,"b":2}'
_PATCH: Final = "*** Begin Patch\n*** End Patch"


@pytest.mark.parametrize(
    "events, expected_arguments",
    [
        pytest.param(
            [_tool_added(1), _tool_arguments_done(1, _ADD_5_7), _tool_item_done(1, _ADD_5_7)],
            {0: _ADD_5_7},
            id="arguments_only_in_done_events",
        ),
        pytest.param(
            [_tool_added(0), _tool_item_done(0, _ADD_5_7)],
            {0: _ADD_5_7},
            id="arguments_only_in_output_item_done",
        ),
        pytest.param(
            [
                _tool_added(0),
                _tool_arguments_delta(0, '{"a":5,'),
                _tool_arguments_delta(0, '"b":7}'),
                _tool_arguments_done(0, _ADD_5_7),
                _tool_item_done(0, _ADD_5_7),
            ],
            {0: _ADD_5_7},
            id="streamed_deltas_are_not_repeated_by_done_events",
        ),
        pytest.param(
            [
                _tool_added(0),
                _tool_arguments_delta(0, _ADD_5_7),
                _tool_arguments_done(0, _ADD_5_7),
                _tool_item_done(0, _ADD_5_7),
                _tool_added(1),
                _tool_arguments_done(1, _ADD_1_2),
                _tool_item_done(1, _ADD_1_2),
            ],
            {0: _ADD_5_7, 1: _ADD_1_2},
            id="one_call_with_deltas_and_one_without",
        ),
        pytest.param(
            [_custom_tool_added(0), _custom_tool_input_done(0, _PATCH), _custom_tool_item_done(0, _PATCH)],
            {0: _PATCH},
            id="custom_tool_input_only_in_done_events",
        ),
        pytest.param(
            [_custom_tool_added(0), _custom_tool_item_done(0, _PATCH)],
            {0: _PATCH},
            id="custom_tool_input_only_in_output_item_done",
        ),
        pytest.param(
            [
                _custom_tool_added(0),
                _custom_tool_input_delta(0, _PATCH),
                _custom_tool_input_done(0, _PATCH),
                _custom_tool_item_done(0, _PATCH),
            ],
            {0: _PATCH},
            id="custom_tool_streamed_input_is_not_repeated_by_done_events",
        ),
        pytest.param(
            [
                _tool_added(0),
                _tool_arguments_delta(0, ""),
                _tool_arguments_delta(0, '{"a":5,'),
                _tool_arguments_delta(0, '"b":7}'),
                _tool_arguments_done(0, _ADD_5_7),
                _tool_item_done(0, _ADD_5_7),
            ],
            {0: _ADD_5_7},
            id="empty_arguments_delta_before_streamed_deltas",
        ),
        pytest.param(
            [
                _tool_added(0),
                _tool_arguments_delta(0, ""),
                _tool_arguments_done(0, _ADD_5_7),
                _tool_item_done(0, _ADD_5_7),
            ],
            {0: _ADD_5_7},
            id="empty_arguments_delta_before_arguments_only_in_done_events",
        ),
        pytest.param(
            [
                _custom_tool_added(0),
                _custom_tool_input_delta(0, ""),
                _custom_tool_input_delta(0, _PATCH),
                _custom_tool_input_done(0, _PATCH),
                _custom_tool_item_done(0, _PATCH),
            ],
            {0: _PATCH},
            id="empty_custom_tool_input_delta_before_streamed_input",
        ),
    ],
)
def test_streamed_tool_call_arguments_match_upstream_whichever_event_carries_them(
    events: list[dict[str, object]], expected_arguments: dict[int, str]
) -> None:
    from litellm.completion_extras.litellm_responses_transformation.transformation import (
        OpenAiResponsesToChatCompletionStreamIterator,
    )

    iterator: Final = OpenAiResponsesToChatCompletionStreamIterator(streaming_response=None, sync_stream=True)
    chunks: Final = [iterator.chunk_parser(event) for event in events]
    tool_call_deltas: Final = list(
        itertools.chain.from_iterable(chunk.choices[0].delta.tool_calls or [] for chunk in chunks)
    )

    assembled: Final = {
        index: "".join(tc.function.arguments or "" for tc in tool_call_deltas if tc.index == index)
        for index in {tc.index for tc in tool_call_deltas}
    }
    assert assembled == expected_arguments


@pytest.mark.parametrize(
    "event_type", ["response.function_call_arguments.delta", "response.custom_tool_call_input.delta"]
)
def test_tool_arguments_delta_event_without_a_delta_is_rejected(event_type: str) -> None:
    from litellm.completion_extras.litellm_responses_transformation.transformation import (
        OpenAiResponsesToChatCompletionStreamIterator,
    )

    iterator: Final = OpenAiResponsesToChatCompletionStreamIterator(streaming_response=None, sync_stream=True)
    iterator.chunk_parser(_tool_added(0))

    with pytest.raises(ValueError, match="Invalid function argument delta"):
        iterator.chunk_parser({"type": event_type, "output_index": 0})


def test_text_plus_tool_calls_sequence():
    """
    Test the full sequence when model returns text + tool_calls.
    This is the main scenario for issue #17246.

    Expected: is_finished=True should NOT appear until function_call is done,
    not when message is done.
    """
    from litellm.completion_extras.litellm_responses_transformation.transformation import (
        OpenAiResponsesToChatCompletionStreamIterator,
    )

    iterator = OpenAiResponsesToChatCompletionStreamIterator(streaming_response=None, sync_stream=True)

    # Simulate the sequence from OpenAI Responses API
    chunks = [
        {"type": "response.output_text.delta", "delta": "Hello"},
        {"type": "response.output_text.delta", "delta": "!"},
        {
            "type": "response.output_item.done",
            "item": {"type": "message", "content": []},
        },  # message done
        {
            "type": "response.output_item.added",
            "item": {
                "type": "function_call",
                "name": "get_weather",
                "call_id": "call_123",
            },
        },
        {
            "type": "response.function_call_arguments.delta",
            "delta": '{"location":"Tokyo"}',
        },
        {
            "type": "response.output_item.done",
            "item": {
                "type": "function_call",
                "name": "get_weather",
                "call_id": "call_123",
                "arguments": '{"location":"Tokyo"}',
            },
        },
        {"type": "response.completed"},
    ]

    results = [iterator.chunk_parser(chunk) for chunk in chunks]

    # Check message done (index 2) does NOT have finish_reason set
    message_done_result = results[2]
    assert len(message_done_result.choices) > 0, "message done should have choices"
    assert message_done_result.choices[0].finish_reason is None or message_done_result.choices[0].finish_reason == "", (
        "message done should not have finish_reason"
    )

    # Check function_call done (index 5) does NOT have finish_reason set
    # (response.completed is responsible for the terminal finish_reason)
    function_done_result = results[5]
    assert len(function_done_result.choices) > 0, "function_call done should have choices"
    assert function_done_result.choices[0].finish_reason is None, (
        "output_item.done for function_call must not emit finish_reason"
    )

    # Check response.completed (index 6) has finish_reason='stop'
    # (the mock chunk has no nested 'response' data, so has_function_calls is False → 'stop')
    completed_result = results[6]
    assert len(completed_result.choices) > 0, "response.completed should have choices"
    assert completed_result.choices[0].finish_reason == "stop", "response.completed should have finish_reason='stop'"


# =============================================================================
# Tests for issue #18201: Tool calls transformation fixes
# =============================================================================


def test_developer_message_content_uses_input_text():
    handler = LiteLLMResponsesTransformationHandler()

    input_items, instructions = handler.convert_chat_completion_messages_to_responses_api(
        [{"role": "developer", "content": "Always answer in French."}]
    )

    assert instructions is None
    assert input_items == [
        {
            "type": "message",
            "role": "developer",
            "content": [{"type": "input_text", "text": "Always answer in French."}],
        }
    ]


@pytest.mark.parametrize(
    ("tool_content", "expected_output"),
    [
        pytest.param('{"temperature": 15}', '{"temperature": 15}', id="string"),
        pytest.param("", "", id="empty-string"),
        pytest.param(None, "", id="none"),
        pytest.param(15, "15", id="non-string-scalar"),
        pytest.param(
            [{"type": "text", "text": "15 degrees"}],
            [{"type": "input_text", "text": "15 degrees"}],
            id="content-parts",
        ),
    ],
)
def test_tool_message_output_stays_a_string_unless_it_is_content_parts(
    tool_content: str | int | list[dict[str, str]] | None, expected_output: str | list[dict[str, str]]
) -> None:
    handler = LiteLLMResponsesTransformationHandler()

    messages = [
        {"role": "user", "content": "What's the weather?"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_abc123",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": '{"location": "Paris"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_abc123", "content": tool_content},
    ]

    response, _ = handler.convert_chat_completion_messages_to_responses_api(messages)

    function_call_output = next(item for item in response if item.get("type") == "function_call_output")
    assert function_call_output["output"] == expected_output


def test_multiple_tool_calls_in_single_choice():
    """
    Test that multiple tool calls are grouped into a single choice.

    This is a regression test for a bug where each tool call was put in its own
    Choice with separate indices:
        choices = [
            {"index": 0, "message": {"tool_calls": [tc1]}},
            {"index": 1, "message": {"tool_calls": [tc2]}},
            {"index": 2, "message": {"tool_calls": [tc3]}},
        ]

    But Chat Completions API expects all tool calls in a single choice:
        choices = [
            {"index": 0, "message": {"tool_calls": [tc1, tc2, tc3]}},
        ]
    """
    from unittest.mock import Mock

    from openai.types.responses import ResponseFunctionToolCall

    from litellm.completion_extras.litellm_responses_transformation.transformation import (
        LiteLLMResponsesTransformationHandler,
    )
    from litellm.types.llms.openai import (
        InputTokensDetails,
        OutputTokensDetails,
        ResponseAPIUsage,
        ResponsesAPIResponse,
    )
    from litellm.types.utils import ModelResponse, Usage

    handler = LiteLLMResponsesTransformationHandler()

    # Create multiple function tool calls (simulating parallel tool calls)
    tool_call_1 = ResponseFunctionToolCall(
        id="fc_1",
        type="function_call",
        status="completed",
        arguments='{"location": "Paris"}',
        call_id="call_paris",
        name="get_weather",
    )
    tool_call_2 = ResponseFunctionToolCall(
        id="fc_2",
        type="function_call",
        status="completed",
        arguments='{"location": "Tokyo"}',
        call_id="call_tokyo",
        name="get_weather",
    )
    tool_call_3 = ResponseFunctionToolCall(
        id="fc_3",
        type="function_call",
        status="completed",
        arguments='{"sign": "Leo"}',
        call_id="call_horoscope",
        name="get_horoscope",
    )

    usage = ResponseAPIUsage(
        input_tokens=50,
        input_tokens_details=InputTokensDetails(cached_tokens=0),
        output_tokens=100,
        output_tokens_details=OutputTokensDetails(reasoning_tokens=0),
        total_tokens=150,
    )

    raw_response = ResponsesAPIResponse(
        id="resp_test",
        created_at=1234567890,
        error=None,
        incomplete_details=None,
        instructions=None,
        metadata={},
        model="gpt-4o",
        object="response",
        output=[tool_call_1, tool_call_2, tool_call_3],
        parallel_tool_calls=True,
        temperature=1.0,
        tool_choice="auto",
        tools=[],
        top_p=1.0,
        max_output_tokens=None,
        previous_response_id=None,
        reasoning=None,
        status="completed",
        text=None,
        truncation="disabled",
        usage=usage,
        user=None,
        store=True,
        background=False,
    )

    model_response = ModelResponse(
        id="chatcmpl-test",
        created=1234567890,
        model=None,
        object="chat.completion",
        choices=[],
        usage=Usage(completion_tokens=0, prompt_tokens=0, total_tokens=0),
    )

    logging_obj = Mock()

    result = handler.transform_response(
        model="gpt-4o",
        raw_response=raw_response,
        model_response=model_response,
        logging_obj=logging_obj,
        request_data={"model": "gpt-4o"},
        messages=[{"role": "user", "content": "test"}],
        optional_params={},
        litellm_params={},
        encoding=Mock(),
    )

    # Should have exactly ONE choice
    assert len(result.choices) == 1, f"Expected 1 choice, got {len(result.choices)}"

    choice = result.choices[0]
    assert choice.index == 0
    assert choice.finish_reason == "tool_calls"

    # That one choice should have ALL THREE tool calls
    tool_calls = choice.message.tool_calls
    assert tool_calls is not None, "tool_calls should not be None"
    assert len(tool_calls) == 3, f"Expected 3 tool_calls, got {len(tool_calls)}"

    # Verify each tool call
    assert tool_calls[0]["id"] == "call_paris"
    assert tool_calls[0]["function"]["name"] == "get_weather"

    assert tool_calls[1]["id"] == "call_tokyo"
    assert tool_calls[1]["function"]["name"] == "get_weather"

    assert tool_calls[2]["id"] == "call_horoscope"
    assert tool_calls[2]["function"]["name"] == "get_horoscope"

    print("✓ Multiple tool calls are correctly grouped in a single choice")


def test_map_reasoning_effort_adds_summary_detailed(monkeypatch):
    """
    Test that _map_reasoning_effort behavior with reasoning_auto_summary flag.

    By default (flag=False), summary should NOT be added to avoid:
    1. Breaking for users without verified OpenAI orgs (400 errors)
    2. Making requests more expensive by including summary reasoning tokens

    When flag is enabled (flag=True or env var), summary="detailed" is added.
    """

    import litellm
    from litellm.completion_extras.litellm_responses_transformation.transformation import (
        LiteLLMResponsesTransformationHandler,
    )

    handler = LiteLLMResponsesTransformationHandler()

    # Test all string effort levels - DEFAULT BEHAVIOR (no summary)
    effort_levels = ["none", "low", "medium", "high", "xhigh", "minimal"]

    # Save original flag value
    original_flag = litellm.reasoning_auto_summary
    original_env = os.environ.get("LITELLM_REASONING_AUTO_SUMMARY")

    try:
        # Test 1: Default behavior (flag=False, no env var) - NO summary
        litellm.reasoning_auto_summary = False
        if "LITELLM_REASONING_AUTO_SUMMARY" in os.environ:
            del os.environ["LITELLM_REASONING_AUTO_SUMMARY"]

        for effort in effort_levels:
            result = handler.map_reasoning_effort(effort)

            assert result is not None, f"Result should not be None for effort={effort}"
            assert result["effort"] == effort, f"Effort should be {effort}"
            assert "summary" not in result, f"Summary should NOT be present by default for effort={effort}"

            print(f"✓ reasoning_effort='{effort}' correctly maps to effort='{effort}' (no summary by default)")

        # Test 2: With flag enabled - summary IS added
        litellm.reasoning_auto_summary = True

        for effort in effort_levels:
            result = handler.map_reasoning_effort(effort)

            assert result is not None, f"Result should not be None for effort={effort}"
            assert result["effort"] == effort, f"Effort should be {effort}"
            assert result["summary"] == "detailed", (
                f"Summary should be 'detailed' when flag is enabled for effort={effort}"
            )

            print(
                f"✓ reasoning_effort='{effort}' correctly maps to effort='{effort}', summary='detailed' (flag enabled)"
            )

        # Test 3: With env var enabled (flag disabled) - summary IS added
        litellm.reasoning_auto_summary = False
        monkeypatch.setenv("LITELLM_REASONING_AUTO_SUMMARY", "true")

        result = handler.map_reasoning_effort("high")
        assert result["summary"] == "detailed", "Summary should be 'detailed' when env var is enabled"
        print("✓ LITELLM_REASONING_AUTO_SUMMARY env var works correctly")

        # Test 4: Dict input is passed through as-is (no modification)
        litellm.reasoning_auto_summary = False
        if "LITELLM_REASONING_AUTO_SUMMARY" in os.environ:
            del os.environ["LITELLM_REASONING_AUTO_SUMMARY"]

        dict_input = {"effort": "high", "summary": "custom_summary"}
        result_dict = handler.map_reasoning_effort(dict_input)
        assert result_dict["effort"] == "high"
        assert result_dict["summary"] == "custom_summary"
        print("✓ Dict input is passed through without modification")

        print("✓ All reasoning_effort behaviors work correctly with flag/env var control")

    finally:
        # Restore original values
        litellm.reasoning_auto_summary = original_flag
        if original_env is not None:
            monkeypatch.setenv("LITELLM_REASONING_AUTO_SUMMARY", original_env)
        elif "LITELLM_REASONING_AUTO_SUMMARY" in os.environ:
            del os.environ["LITELLM_REASONING_AUTO_SUMMARY"]


def test_transform_response_preserves_annotations():
    """
    Test that annotations from Responses API are preserved when transforming to Chat Completions format.

    This is a regression test for the bug where annotations (like url_citation) were being
    dropped during the transformation from ResponsesAPIResponse to ModelResponse.

    The fix ensures annotations are extracted from ResponseOutputText content items and
    passed through to the Message object in the Chat Completions response.
    """
    from unittest.mock import Mock

    from openai.types.responses import ResponseOutputMessage, ResponseOutputText

    from litellm.completion_extras.litellm_responses_transformation.transformation import (
        LiteLLMResponsesTransformationHandler,
    )
    from litellm.types.llms.openai import (
        InputTokensDetails,
        OutputTokensDetails,
        ResponseAPIUsage,
        ResponsesAPIResponse,
    )
    from litellm.types.utils import ModelResponse, Usage

    handler = LiteLLMResponsesTransformationHandler()

    # Create annotations similar to what OpenAI Responses API returns
    annotations = [
        {
            "type": "url_citation",
            "start_index": 0,
            "end_index": 100,
            "title": "Example Article",
            "url": "https://example.com/article",
        },
        {
            "type": "url_citation",
            "start_index": 101,
            "end_index": 200,
            "title": "Another Source",
            "url": "https://example.com/source",
        },
    ]

    # Create output text with annotations
    output_text = ResponseOutputText(
        annotations=annotations,
        text="Here is some information with citations.",
        type="output_text",
        logprobs=[],
    )

    # Create output message
    output_message = ResponseOutputMessage(
        id="msg_test123",
        content=[output_text],
        role="assistant",
        status="completed",
        type="message",
    )

    # Create usage information
    usage = ResponseAPIUsage(
        input_tokens=10,
        input_tokens_details=InputTokensDetails(audio_tokens=None, cached_tokens=0, text_tokens=None),
        output_tokens=20,
        output_tokens_details=OutputTokensDetails(reasoning_tokens=0, text_tokens=None),
        total_tokens=30,
        cost=None,
    )

    # Create the full ResponsesAPIResponse
    raw_response = ResponsesAPIResponse(
        id="resp_test123",
        created_at=1234567890,
        error=None,
        incomplete_details=None,
        instructions=None,
        metadata={},
        model="gpt-5.1",
        object="response",
        output=[output_message],
        parallel_tool_calls=True,
        temperature=1.0,
        tool_choice="auto",
        tools=[],
        top_p=1.0,
        max_output_tokens=None,
        previous_response_id=None,
        reasoning=None,
        status="completed",
        text={"format": {"type": "text"}, "verbosity": "medium"},
        truncation="disabled",
        usage=usage,
        user=None,
        store=True,
        background=False,
        billing={"payer": "openai"},
        max_tool_calls=None,
        prompt_cache_key=None,
        safety_identifier=None,
        service_tier="default",
        top_logprobs=0,
    )

    # Create empty model_response
    model_response = ModelResponse(
        id="chatcmpl-test123",
        created=1234567890,
        model=None,
        object="chat.completion",
        system_fingerprint=None,
        choices=[],
        usage=Usage(completion_tokens=0, prompt_tokens=0, total_tokens=0),
    )

    # Create mock objects for required parameters
    logging_obj = Mock()
    messages = [{"role": "user", "content": "Tell me about AI"}]
    request_data = {"model": "gpt-5.1"}
    optional_params = {}
    litellm_params = {"acompletion": False, "api_key": None}
    encoding = Mock()

    # Call transform_response
    result = handler.transform_response(
        model="gpt-5.1",
        raw_response=raw_response,
        model_response=model_response,
        logging_obj=logging_obj,
        request_data=request_data,
        messages=messages,
        optional_params=optional_params,
        litellm_params=litellm_params,
        encoding=encoding,
        api_key=None,
        json_mode=None,
    )

    # Assertions
    assert result.model == "gpt-5.1"
    assert len(result.choices) == 1

    # Check the choice
    choice = result.choices[0]
    assert choice.finish_reason == "stop"
    assert choice.index == 0
    assert choice.message.role == "assistant"
    assert choice.message.content == "Here is some information with citations."

    # Check that annotations are preserved
    assert hasattr(choice.message, "annotations"), "Message should have annotations attribute"
    assert choice.message.annotations is not None, "Annotations should not be None"
    assert len(choice.message.annotations) == 2, f"Expected 2 annotations, got {len(choice.message.annotations)}"

    # Verify annotation content
    annotation1 = choice.message.annotations[0]
    assert annotation1["type"] == "url_citation"
    assert annotation1["title"] == "Example Article"
    assert annotation1["url"] == "https://example.com/article"
    assert annotation1["start_index"] == 0
    assert annotation1["end_index"] == 100

    annotation2 = choice.message.annotations[1]
    assert annotation2["type"] == "url_citation"
    assert annotation2["title"] == "Another Source"
    assert annotation2["url"] == "https://example.com/source"
    assert annotation2["start_index"] == 101
    assert annotation2["end_index"] == 200

    # Check usage
    assert result.usage.prompt_tokens == 10
    assert result.usage.completion_tokens == 20
    assert result.usage.total_tokens == 30

    print("✓ Annotations from Responses API are correctly preserved in Chat Completions format")


def test_apply_patch_tool_call_converted_to_chat_completion_tool_call():
    """
    Test that ResponseApplyPatchToolCall items from the Responses API are
    correctly converted to ChatCompletions-style tool calls by the bridge.

    This is a regression test for a bug where litellm.completion() with a
    responses/ model prefix crashed when the model returned an
    apply_patch_call, because _convert_response_output_to_choices did not
    handle ResponseApplyPatchToolCall items. The model DID use the tool,
    but the bridge silently dropped it (or raised an error), while the
    native litellm.responses() path worked correctly.
    """
    pytest.importorskip("openai.types.responses.response_apply_patch_tool_call")

    import json
    from unittest.mock import Mock

    from openai.types.responses.response_apply_patch_tool_call import (
        OperationCreateFile,
    )
    from openai.types.responses.response_output_item import (
        ResponseApplyPatchToolCall,
    )

    from litellm.completion_extras.litellm_responses_transformation.transformation import (
        LiteLLMResponsesTransformationHandler,
    )
    from litellm.types.llms.openai import (
        InputTokensDetails,
        OutputTokensDetails,
        ResponseAPIUsage,
        ResponsesAPIResponse,
    )
    from litellm.types.utils import ModelResponse, Usage

    handler = LiteLLMResponsesTransformationHandler()

    # Build an apply_patch_call item like the model would return
    operation = OperationCreateFile(
        diff="--- /dev/null\n+++ b/hello.py\n@@ -0,0 +1 @@\n+print('hello world')\n",
        path="hello.py",
        type="create_file",
    )
    apply_patch_item = ResponseApplyPatchToolCall(
        id="apc_001",
        call_id="call_patch_hello",
        operation=operation,
        status="completed",
        type="apply_patch_call",
    )

    # Minimal usage
    usage = ResponseAPIUsage(
        input_tokens=30,
        input_tokens_details=InputTokensDetails(cached_tokens=0),
        output_tokens=40,
        output_tokens_details=OutputTokensDetails(reasoning_tokens=0),
        total_tokens=70,
    )

    raw_response = ResponsesAPIResponse(
        id="resp_apply_patch_test",
        created_at=1234567890,
        error=None,
        incomplete_details=None,
        instructions=None,
        metadata={},
        model="gpt-5.2-codex",
        object="response",
        output=[apply_patch_item],
        parallel_tool_calls=True,
        temperature=1.0,
        tool_choice="auto",
        tools=[],
        top_p=1.0,
        max_output_tokens=None,
        previous_response_id=None,
        reasoning=None,
        status="completed",
        text=None,
        truncation="disabled",
        usage=usage,
        user=None,
        store=True,
        background=False,
    )

    model_response = ModelResponse(
        id="chatcmpl-apply-patch",
        created=1234567890,
        model=None,
        object="chat.completion",
        choices=[],
        usage=Usage(completion_tokens=0, prompt_tokens=0, total_tokens=0),
    )

    logging_obj = Mock()

    result = handler.transform_response(
        model="gpt-5.2-codex",
        raw_response=raw_response,
        model_response=model_response,
        logging_obj=logging_obj,
        request_data={"model": "gpt-5.2-codex"},
        messages=[
            {"role": "system", "content": "You are a coding assistant."},
            {"role": "user", "content": "Create hello.py"},
        ],
        optional_params={},
        litellm_params={},
        encoding=Mock(),
    )

    # Should have exactly one choice with finish_reason="tool_calls"
    assert len(result.choices) == 1, f"Expected 1 choice, got {len(result.choices)}"

    choice = result.choices[0]
    assert choice.finish_reason == "tool_calls"

    # The choice should contain one tool call for apply_patch
    tool_calls = choice.message.tool_calls
    assert tool_calls is not None, "tool_calls should not be None"
    assert len(tool_calls) == 1, f"Expected 1 tool_call, got {len(tool_calls)}"

    tc = tool_calls[0]
    assert tc["id"] == "call_patch_hello"
    assert tc["type"] == "function"
    assert tc["function"]["name"] == "apply_patch"

    # The operation should be serialised as JSON in arguments
    args = json.loads(tc["function"]["arguments"])
    assert args["type"] == "create_file"
    assert args["path"] == "hello.py"
    assert "print('hello world')" in args["diff"]


def test_multi_tool_call_stream_no_premature_finish():
    """
    Regression test for multi-tool-call streaming bug.

    When a response contains multiple tool calls, the stream used to be prematurely
    terminated after the first output_item.done event because that handler emitted
    finish_reason="tool_calls". This caused ~58% of streaming requests with multiple
    tool calls to fail.

    The fix: output_item.done for function_call emits delta=Delta() and finish_reason=None.
    Only response.completed emits the terminal finish_reason.

    Synthetic event sequence:
      response.created
      response.output_item.added   (function_call: read_file,  call_id: call_1)
      response.function_call_arguments.delta  (read_file args)
      response.output_item.done    (function_call: read_file)   <- must NOT end stream
      response.output_item.added   (function_call: list_dir,   call_id: call_2)
      response.function_call_arguments.delta  (list_dir args)
      response.output_item.done    (function_call: list_dir)    <- must NOT end stream
      response.completed           (response with 2 function_call outputs)  <- terminal
    """
    from litellm.completion_extras.litellm_responses_transformation.transformation import (
        OpenAiResponsesToChatCompletionStreamIterator,
    )

    iterator = OpenAiResponsesToChatCompletionStreamIterator(streaming_response=None, sync_stream=True)

    chunks = [
        # 0: response created
        {
            "type": "response.created",
            "response": {"id": "resp_001", "status": "in_progress"},
        },
        # 1: first tool call added
        {
            "type": "response.output_item.added",
            "item": {"type": "function_call", "name": "read_file", "call_id": "call_1"},
        },
        # 2: first tool call arguments delta
        {
            "type": "response.function_call_arguments.delta",
            "delta": '{"path":"/etc/hostname"}',
        },
        # 3: first tool call done  ← must NOT emit finish_reason
        {
            "type": "response.output_item.done",
            "item": {
                "type": "function_call",
                "name": "read_file",
                "call_id": "call_1",
                "arguments": '{"path":"/etc/hostname"}',
            },
        },
        # 4: second tool call added
        {
            "type": "response.output_item.added",
            "item": {"type": "function_call", "name": "list_dir", "call_id": "call_2"},
        },
        # 5: second tool call arguments delta
        {"type": "response.function_call_arguments.delta", "delta": '{"path":"/tmp"}'},
        # 6: second tool call done  ← must NOT emit finish_reason
        {
            "type": "response.output_item.done",
            "item": {
                "type": "function_call",
                "name": "list_dir",
                "call_id": "call_2",
                "arguments": '{"path":"/tmp"}',
            },
        },
        # 7: response completed with both tool calls in output  ← ONLY terminal chunk
        {
            "type": "response.completed",
            "response": {
                "id": "resp_001",
                "status": "completed",
                "output": [
                    {
                        "type": "function_call",
                        "name": "read_file",
                        "call_id": "call_1",
                        "arguments": '{"path":"/etc/hostname"}',
                    },
                    {
                        "type": "function_call",
                        "name": "list_dir",
                        "call_id": "call_2",
                        "arguments": '{"path":"/tmp"}',
                    },
                ],
            },
        },
    ]

    results = [iterator.chunk_parser(chunk) for chunk in chunks]

    # 1. output_item.done events (indices 3 and 6) must NOT emit finish_reason
    for done_idx, label in [(3, "read_file done"), (6, "list_dir done")]:
        r = results[done_idx]
        assert r is not None, f"{label}: chunk_parser must return a result"
        assert len(r.choices) > 0, f"{label}: result must have choices"
        assert r.choices[0].finish_reason is None, (
            f"{label}: output_item.done must not emit finish_reason (stream would terminate prematurely)"
        )
        assert not r.choices[0].delta.tool_calls, (
            f"{label}: output_item.done must not include a duplicate tool_calls delta"
        )

    # 2. output_item.added events (indices 1 and 4) should carry name + call_id
    for added_idx, expected_name, expected_call_id in [
        (1, "read_file", "call_1"),
        (4, "list_dir", "call_2"),
    ]:
        r = results[added_idx]
        if r is not None and r.choices and r.choices[0].delta.tool_calls:
            tc = r.choices[0].delta.tool_calls[0]
            assert tc.function.name == expected_name, f"output_item.added for {expected_name}: tool_call name mismatch"
            assert tc.id == expected_call_id, f"output_item.added for {expected_name}: call_id mismatch"

    # 3. argument delta events (indices 2 and 5) should carry arguments
    for delta_idx, expected_args, label in [
        (2, '{"path":"/etc/hostname"}', "read_file args"),
        (5, '{"path":"/tmp"}', "list_dir args"),
    ]:
        r = results[delta_idx]
        if r is not None and r.choices and r.choices[0].delta.tool_calls:
            tc = r.choices[0].delta.tool_calls[0]
            assert tc.function.arguments == expected_args, f"{label}: argument delta mismatch"

    # 4. Only response.completed (index 7) emits the terminal finish_reason
    completed_result = results[7]
    assert completed_result is not None, "response.completed must return a result"
    assert len(completed_result.choices) > 0, "response.completed must have choices"
    assert completed_result.choices[0].finish_reason == "tool_calls", (
        "response.completed with function_call outputs must emit finish_reason='tool_calls'"
    )

    # 5. No chunk before the last one should have finish_reason set
    for idx, r in enumerate(results[:-1]):
        if r is not None and r.choices:
            assert r.choices[0].finish_reason is None, (
                f"Chunk at index {idx} (type={chunks[idx]['type']!r}) must not emit finish_reason "
                f"— only response.completed should terminate the stream"
            )

    print("✓ Multi-tool-call stream completes without premature finish_reason termination")


# =============================================================================
# Tests for issue #21331: Parallel tool call indices in streaming
# =============================================================================


def test_streaming_parallel_tool_calls_have_distinct_indices():
    """
    Test that parallel tool calls get distinct indices matching output_index
    from the Responses API streaming chunks.

    Regression test for issue #21331 where all tool calls were emitted with
    index=0, making it impossible to distinguish parallel calls.
    """
    from litellm.completion_extras.litellm_responses_transformation.transformation import (
        OpenAiResponsesToChatCompletionStreamIterator,
    )

    # Simulate two parallel tool calls with output_index 0 and 1
    chunks = [
        {
            "type": "response.output_item.added",
            "output_index": 0,
            "item": {
                "type": "function_call",
                "id": "fc_001",
                "call_id": "call_abc",
                "name": "get_weather",
                "arguments": "",
            },
        },
        {
            "type": "response.function_call_arguments.delta",
            "output_index": 0,
            "item_id": "fc_001",
            "delta": '{"city": "SF"}',
        },
        {
            "type": "response.output_item.done",
            "output_index": 0,
            "item": {
                "type": "function_call",
                "id": "fc_001",
                "call_id": "call_abc",
                "name": "get_weather",
                "arguments": '{"city": "SF"}',
            },
        },
        {
            "type": "response.output_item.added",
            "output_index": 1,
            "item": {
                "type": "function_call",
                "id": "fc_002",
                "call_id": "call_def",
                "name": "get_weather",
                "arguments": "",
            },
        },
        {
            "type": "response.function_call_arguments.delta",
            "output_index": 1,
            "item_id": "fc_002",
            "delta": '{"city": "NY"}',
        },
        {
            "type": "response.output_item.done",
            "output_index": 1,
            "item": {
                "type": "function_call",
                "id": "fc_002",
                "call_id": "call_def",
                "name": "get_weather",
                "arguments": '{"city": "NY"}',
            },
        },
    ]

    for chunk in chunks:
        result = OpenAiResponsesToChatCompletionStreamIterator.translate_responses_chunk_to_openai_stream(chunk)
        expected_index = chunk["output_index"]
        for choice in result.choices:
            if choice.delta.tool_calls:
                for tc in choice.delta.tool_calls:
                    assert tc.index == expected_index, (
                        f"Event {chunk['type']}: expected tool_call.index={expected_index}, got {tc.index}"
                    )


# =============================================================================
# Comprehensive integration test: parallel tool calls with split argument deltas
# =============================================================================


def test_parallel_tool_calls_comprehensive_streaming_integration():
    """
    Comprehensive integration test for parallel tool calls via Responses API streaming.

    Regression test combining all fix invariants in a single end-to-end scenario
    with split argument deltas — the exact event sequence that was broken before
    the fix to output_item.done.

    Synthesized SSE event sequence:
      response.created
      response.output_item.added   {output_index:0, type:function_call, call_id:call_1, name:read_file}
      response.function_call_arguments.delta  {output_index:0, delta:'{"path"'}
      response.function_call_arguments.delta  {output_index:0, delta:'":"/etc/foo"}'}
      response.output_item.done    {output_index:0, item:{type:function_call, call_id:call_1}}
      response.output_item.added   {output_index:1, type:function_call, call_id:call_2, name:list_dir}
      response.function_call_arguments.delta  {output_index:1, delta:'{"path"'}
      response.function_call_arguments.delta  {output_index:1, delta:'":"/tmp"}'}
      response.output_item.done    {output_index:1, item:{type:function_call, call_id:call_2}}
      response.completed           {response:{status:completed, output:[call_1, call_2]}}

    Asserts:
    1. No output_item.done chunk emits finish_reason (no premature stream termination)
    2. Each call_id appears exactly once in assembled tool_call IDs (no duplicates)
    3. Final assembled arguments are correct — split deltas concatenate to valid JSON
    4. Exactly one finish event, at the final response.completed chunk
    5. Two parallel tool calls have distinct indices (output_index 0 and 1)
    """
    from litellm.completion_extras.litellm_responses_transformation.transformation import (
        OpenAiResponsesToChatCompletionStreamIterator,
    )

    chunks = [
        # 0: response.created
        {
            "type": "response.created",
            "response": {"id": "resp_001", "status": "in_progress"},
        },
        # 1: call_1 (read_file) added — output_index=0
        {
            "type": "response.output_item.added",
            "output_index": 0,
            "item": {"type": "function_call", "name": "read_file", "call_id": "call_1"},
        },
        # 2: call_1 argument delta part 1 — split across two deltas
        {
            "type": "response.function_call_arguments.delta",
            "output_index": 0,
            "delta": '{"path":',
        },
        # 3: call_1 argument delta part 2
        {
            "type": "response.function_call_arguments.delta",
            "output_index": 0,
            "delta": '"/etc/foo"}',
        },
        # 4: call_1 done — must NOT emit finish_reason or duplicate tool_call chunk
        {
            "type": "response.output_item.done",
            "output_index": 0,
            "item": {
                "type": "function_call",
                "name": "read_file",
                "call_id": "call_1",
                "arguments": '{"path":"/etc/foo"}',  # full JSON, assembled from the two deltas
            },
        },
        # 5: call_2 (list_dir) added — output_index=1
        {
            "type": "response.output_item.added",
            "output_index": 1,
            "item": {"type": "function_call", "name": "list_dir", "call_id": "call_2"},
        },
        # 6: call_2 argument delta part 1
        {
            "type": "response.function_call_arguments.delta",
            "output_index": 1,
            "delta": '{"path":',
        },
        # 7: call_2 argument delta part 2
        {
            "type": "response.function_call_arguments.delta",
            "output_index": 1,
            "delta": '"/tmp"}',
        },
        # 8: call_2 done — must NOT emit finish_reason or duplicate tool_call chunk
        {
            "type": "response.output_item.done",
            "output_index": 1,
            "item": {
                "type": "function_call",
                "name": "list_dir",
                "call_id": "call_2",
                "arguments": '{"path":"/tmp"}',
            },
        },
        # 9: response.completed — the ONLY terminal chunk
        {
            "type": "response.completed",
            "response": {
                "id": "resp_001",
                "status": "completed",
                "output": [
                    {
                        "type": "function_call",
                        "name": "read_file",
                        "call_id": "call_1",
                        "arguments": '{"path":"/etc/foo"}',
                    },
                    {
                        "type": "function_call",
                        "name": "list_dir",
                        "call_id": "call_2",
                        "arguments": '{"path":"/tmp"}',
                    },
                ],
            },
        },
    ]

    iterator = OpenAiResponsesToChatCompletionStreamIterator(streaming_response=None, sync_stream=True)
    results = [iterator.chunk_parser(chunk) for chunk in chunks]

    # 1. output_item.done events (indices 4 and 8) must NOT emit finish_reason
    for done_idx, label in [(4, "read_file done"), (8, "list_dir done")]:
        r = results[done_idx]
        assert r is not None, f"{label}: chunk_parser must return a result"
        assert len(r.choices) > 0, f"{label}: result must have choices"
        assert r.choices[0].finish_reason is None, (
            f"{label}: output_item.done must not emit finish_reason "
            f"(would prematurely terminate stream before subsequent tool calls arrive)"
        )
        assert not r.choices[0].delta.tool_calls, (
            f"{label}: output_item.done must not emit a duplicate tool_calls delta"
        )

    # 2. Each call_id appears exactly once in assembled tool_call IDs
    # Only output_item.added emits id-bearing tool_call chunks; output_item.done emits Delta()
    all_tool_call_ids = [
        tc.id
        for r in results
        if r is not None and r.choices and r.choices[0].delta.tool_calls
        for tc in r.choices[0].delta.tool_calls
        if tc.id
    ]
    assert all_tool_call_ids.count("call_1") == 1, (
        f"call_1 must appear exactly once in assembled tool_call IDs, "
        f"got {all_tool_call_ids.count('call_1')} (duplicates indicate output_item.done still emits tool_call)"
    )
    assert all_tool_call_ids.count("call_2") == 1, (
        f"call_2 must appear exactly once in assembled tool_call IDs, "
        f"got {all_tool_call_ids.count('call_2')} (duplicates indicate output_item.done still emits tool_call)"
    )

    # 3. Final assembled arguments are correct when split deltas are concatenated
    # output_item.added emits arguments="" (empty); the two deltas provide the content
    assembled_args: dict = {}
    for r in results:
        if r is None or not r.choices:
            continue
        tool_calls = r.choices[0].delta.tool_calls
        if not tool_calls:
            continue
        for tc in tool_calls:
            if tc.function and tc.function.arguments:
                idx = tc.index
                assembled_args[idx] = assembled_args.get(idx, "") + tc.function.arguments

    # delta 1 = '{"path":' + delta 2 = '"/etc/foo"}' → '{"path":"/etc/foo"}'
    assert assembled_args.get(0) == '{"path":"/etc/foo"}', (
        f"Assembled args for index 0 (read_file): expected '{{\"path\":\"/etc/foo\"}}', got '{assembled_args.get(0)}'"
    )
    # delta 1 = '{"path":' + delta 2 = '"/tmp"}' → '{"path":"/tmp"}'
    assert assembled_args.get(1) == '{"path":"/tmp"}', (
        f"Assembled args for index 1 (list_dir): expected '{{\"path\":\"/tmp\"}}', got '{assembled_args.get(1)}'"
    )

    # 4. Stream terminates with exactly one finish event, at the final response.completed chunk
    finish_events = [
        (i, r.choices[0].finish_reason)
        for i, r in enumerate(results)
        if r is not None and r.choices and r.choices[0].finish_reason
    ]
    assert len(finish_events) == 1, f"Expected exactly 1 finish event, got {len(finish_events)}: {finish_events}"
    assert finish_events[0][0] == len(chunks) - 1, (
        f"Finish event must be at the last chunk (index {len(chunks) - 1}), but was at index {finish_events[0][0]}"
    )
    assert finish_events[0][1] == "tool_calls", (
        f"Terminal finish_reason must be 'tool_calls', got '{finish_events[0][1]}'"
    )

    # 5. Parallel tool calls have distinct indices matching output_index (0 and 1)
    # Collect indices from output_item.added chunks only (they carry the call id)
    added_tool_call_indices = [
        tc.index
        for r in results
        if r is not None and r.choices and r.choices[0].delta.tool_calls
        for tc in r.choices[0].delta.tool_calls
        if tc.id  # output_item.added chunks carry the id; argument deltas do not
    ]
    assert set(added_tool_call_indices) == {
        0,
        1,
    }, f"Parallel tool calls must have distinct indices {{0, 1}}, got: {set(added_tool_call_indices)}"

    print("✓ Parallel tool calls with split argument deltas stream correctly end-to-end")


def test_map_optional_params_preserves_reasoning_summary():
    """Test that reasoning_effort dict with summary field is preserved.

    Regression test for: User reported that summary field was being dropped
    when routing to Responses API. The dict format should be fully preserved.
    """
    from litellm.completion_extras.litellm_responses_transformation.transformation import (
        LiteLLMResponsesTransformationHandler,
    )
    from litellm.types.llms.openai import ResponsesAPIOptionalRequestParams

    handler = LiteLLMResponsesTransformationHandler()

    optional_params = {
        "stream": False,
        "tools": [{"type": "function", "function": {"name": "test_tool"}}],
        "tool_choice": "auto",
        "reasoning_effort": {"effort": "high", "summary": "detailed"},
    }

    responses_api_request = ResponsesAPIOptionalRequestParams()
    handler._map_optional_params_to_responses_api_request(optional_params, responses_api_request)

    # Verify reasoning_effort dict with summary was fully preserved
    assert "reasoning" in responses_api_request
    assert responses_api_request["reasoning"] == {
        "effort": "high",
        "summary": "detailed",
    }
    assert responses_api_request["reasoning"]["effort"] == "high"
    assert responses_api_request["reasoning"]["summary"] == "detailed"


@pytest.mark.parametrize("reasoning_effort", ["max", "high"])
def test_transform_request_bedrock_mantle_tools_keeps_reasoning_effort(monkeypatch, reasoning_effort):
    """Regression for reasoning_effort=max being dropped on the chat -> Responses bridge (issue #38084)."""
    from litellm.completion_extras.litellm_responses_transformation.transformation import (
        LiteLLMResponsesTransformationHandler,
    )

    monkeypatch.setattr(litellm, "reasoning_auto_summary", False)
    monkeypatch.delenv("LITELLM_REASONING_AUTO_SUMMARY", raising=False)
    handler: Final = LiteLLMResponsesTransformationHandler()

    result: Final = handler.transform_request(
        model="openai.gpt-5.6-sol",
        messages=[{"role": "user", "content": "Say pong"}],
        optional_params={
            "reasoning_effort": reasoning_effort,
            "tools": [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}],
        },
        litellm_params={"custom_llm_provider": "bedrock_mantle"},
        headers={},
        litellm_logging_obj=Mock(),
    )

    assert result["reasoning"] == {"effort": reasoning_effort}


@pytest.mark.parametrize(
    "reasoning_effort",
    [5, ["low"], "hgih", "", {"effort": 5}, {"effort": "max"}, *get_args(REASONING_EFFORT)],
)
def test_transform_request_never_drops_reasoning_effort(
    monkeypatch: pytest.MonkeyPatch, reasoning_effort: int | list[str] | str | dict[str, object]
):
    monkeypatch.setattr(litellm, "reasoning_auto_summary", False)
    monkeypatch.delenv("LITELLM_REASONING_AUTO_SUMMARY", raising=False)
    handler: Final = LiteLLMResponsesTransformationHandler()
    expected_effort: Final = reasoning_effort["effort"] if isinstance(reasoning_effort, dict) else reasoning_effort

    result: Final = handler.transform_request(
        model="gpt-5.4",
        messages=[{"role": "user", "content": "hi"}],
        optional_params={"reasoning_effort": reasoning_effort},
        litellm_params={"custom_llm_provider": "openai"},
        headers={},
        litellm_logging_obj=Mock(),
    )

    assert result["reasoning"]["effort"] == expected_effort


def test_map_optional_params_tool_choice_chat_nested_to_responses_api():
    """Chat tool_choice must become Responses ToolChoiceFunction (top-level name)."""
    from litellm.completion_extras.litellm_responses_transformation.transformation import (
        LiteLLMResponsesTransformationHandler,
    )
    from litellm.types.llms.openai import ResponsesAPIOptionalRequestParams

    handler = LiteLLMResponsesTransformationHandler()
    responses_api_request = ResponsesAPIOptionalRequestParams()
    handler._map_optional_params_to_responses_api_request(
        {
            "stream": False,
            "tool_choice": {
                "type": "function",
                "function": {"name": "Echo"},
            },
        },
        responses_api_request,
    )
    assert responses_api_request["tool_choice"] == {
        "type": "function",
        "name": "Echo",
    }


@pytest.mark.parametrize(
    ("tool_choice", "expected"),
    [
        ("auto", "auto"),
        ("none", "none"),
        (
            {"type": "function", "name": "Echo"},
            {"type": "function", "name": "Echo"},
        ),
        (
            {"type": "function", "name": "foo", "function": {"name": "bar"}},
            {"type": "function", "name": "foo"},
        ),
        ({"type": "auto"}, "auto"),
        ({"type": "none"}, "none"),
        ({"type": "required"}, "required"),
        (
            {"type": "custom", "custom": {"name": "ApplyPatch"}},
            {"type": "custom", "name": "ApplyPatch"},
        ),
        (
            {"type": "custom", "name": "ApplyPatch"},
            {"type": "custom", "name": "ApplyPatch"},
        ),
        ({"type": "custom"}, {"type": "custom"}),
        (
            {
                "type": "allowed_tools",
                "allowed_tools": {
                    "mode": "required",
                    "tools": [
                        {"type": "function", "function": {"name": "get_time"}},
                        {"type": "custom", "custom": {"name": "apply_patch"}},
                        {"type": "mcp", "server_label": "docs"},
                        {"type": "function", "name": "already_flat"},
                    ],
                },
            },
            {
                "type": "allowed_tools",
                "mode": "required",
                "tools": [
                    {"type": "function", "name": "get_time"},
                    {"type": "custom", "name": "apply_patch"},
                    {"type": "mcp", "server_label": "docs"},
                    {"type": "function", "name": "already_flat"},
                ],
            },
        ),
        (
            {"type": "allowed_tools", "allowed_tools": {"mode": "auto", "tools": [{"type": "function"}]}},
            {"type": "allowed_tools", "allowed_tools": {"mode": "auto", "tools": [{"type": "function"}]}},
        ),
        (
            {"type": "allowed_tools", "mode": "auto", "tools": [{"type": "function", "name": "get_time"}]},
            {"type": "allowed_tools", "mode": "auto", "tools": [{"type": "function", "name": "get_time"}]},
        ),
    ],
)
def test_normalize_tool_choice_for_responses_api(tool_choice, expected):
    from litellm.completion_extras.litellm_responses_transformation.transformation import (
        LiteLLMResponsesTransformationHandler,
    )

    handler = LiteLLMResponsesTransformationHandler()
    assert handler._normalize_tool_choice_for_responses_api(tool_choice) == expected


def test_convert_chat_completion_file_type_to_input_file():
    """
    Test that Chat Completion content with type 'file' is correctly mapped
    to Responses API 'input_file' format, not stringified as 'input_text'.

    Regression test for https://github.com/BerriAI/litellm/issues/23588
    """
    from litellm.completion_extras.litellm_responses_transformation.transformation import (
        LiteLLMResponsesTransformationHandler,
    )

    handler = LiteLLMResponsesTransformationHandler()

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "What is in this PDF?"},
                {
                    "type": "file",
                    "file": {
                        "file_data": "data:application/pdf;base64,JVBERi0xLjQK",
                        "filename": "test.pdf",
                    },
                },
            ],
        }
    ]

    (
        input_items,
        instructions,
    ) = handler.convert_chat_completion_messages_to_responses_api(messages)

    assert len(input_items) == 1
    msg = input_items[0]
    assert msg["type"] == "message"
    assert msg["role"] == "user"

    content = msg["content"]
    assert len(content) == 2

    # First item should be the text
    assert content[0]["type"] == "input_text"
    assert content[0]["text"] == "What is in this PDF?"

    # Second item should be input_file, NOT input_text with stringified dict
    assert content[1]["type"] == "input_file"
    assert content[1]["file_data"] == "data:application/pdf;base64,JVBERi0xLjQK"
    assert content[1]["filename"] == "test.pdf"
    # Ensure it does NOT have the nested 'file' key
    assert "file" not in content[1]


def test_convert_chat_completion_file_type_with_file_id():
    """
    Test that Chat Completion content with type 'file' using file_id is correctly mapped.
    """
    from litellm.completion_extras.litellm_responses_transformation.transformation import (
        LiteLLMResponsesTransformationHandler,
    )

    handler = LiteLLMResponsesTransformationHandler()

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Summarize this file."},
                {
                    "type": "file",
                    "file": {
                        "file_id": "file-abc123",
                    },
                },
            ],
        }
    ]

    (
        input_items,
        instructions,
    ) = handler.convert_chat_completion_messages_to_responses_api(messages)

    content = input_items[0]["content"]
    assert content[1]["type"] == "input_file"
    assert content[1]["file_id"] == "file-abc123"
    assert "file_data" not in content[1]


# =============================================================================
# Tests for reasoning_items round-trip (encrypted_content preservation)
# =============================================================================


def test_reasoning_items_non_streaming_round_trip():
    """
    Non-streaming: verify that reasoning_items (with encrypted_content) are:
      1. Extracted from ResponseReasoningItem and attached to the Message.
      2. Emitted as a 'reasoning' input item when the assistant message is
         passed back to convert_chat_completion_messages_to_responses_api.
    """
    from unittest.mock import Mock

    from openai.types.responses import ResponseOutputMessage, ResponseOutputText
    from openai.types.responses.response_reasoning_item import (
        ResponseReasoningItem,
        Summary,
    )

    from litellm.completion_extras.litellm_responses_transformation.transformation import (
        LiteLLMResponsesTransformationHandler,
    )
    from litellm.types.llms.openai import (
        InputTokensDetails,
        OutputTokensDetails,
        ResponseAPIUsage,
        ResponsesAPIResponse,
    )
    from litellm.types.utils import ModelResponse, Usage

    handler = LiteLLMResponsesTransformationHandler()

    encrypted = "gAAAAABpw5abc123FAKE=="
    summary_text = "**Thinking about it**\n\nSome reasoning here."

    reasoning_item = ResponseReasoningItem(
        id="rs_test001",
        summary=[Summary(text=summary_text, type="summary_text")],
        type="reasoning",
        content=None,
        encrypted_content=encrypted,
        status=None,
    )
    output_message = ResponseOutputMessage(
        id="msg_test001",
        content=[
            ResponseOutputText(
                annotations=[],
                text="The answer is 42.",
                type="output_text",
                logprobs=[],
            )
        ],
        role="assistant",
        status="completed",
        type="message",
    )
    usage = ResponseAPIUsage(
        input_tokens=10,
        input_tokens_details=InputTokensDetails(audio_tokens=None, cached_tokens=0, text_tokens=None),
        output_tokens=20,
        output_tokens_details=OutputTokensDetails(reasoning_tokens=0, text_tokens=None),
        total_tokens=30,
        cost=None,
    )
    raw_response = ResponsesAPIResponse(
        id="resp_test001",
        created_at=1234567890,
        error=None,
        incomplete_details=None,
        instructions=None,
        metadata={},
        model="gpt-5-mini",
        object="response",
        output=[reasoning_item, output_message],
        parallel_tool_calls=True,
        temperature=1.0,
        tool_choice="auto",
        tools=[],
        top_p=1.0,
        max_output_tokens=None,
        previous_response_id=None,
        reasoning={"effort": "low", "summary": "detailed"},
        status="completed",
        text={"format": {"type": "text"}, "verbosity": "medium"},
        truncation="disabled",
        usage=usage,
        user=None,
        store=True,
        background=False,
        billing={"payer": "developer"},
        max_tool_calls=None,
        prompt_cache_key=None,
        safety_identifier=None,
        service_tier="default",
        top_logprobs=0,
    )
    model_response = ModelResponse(
        id="chatcmpl-test001",
        created=1234567890,
        model=None,
        object="chat.completion",
        system_fingerprint=None,
        choices=[],
        usage=Usage(completion_tokens=0, prompt_tokens=0, total_tokens=0),
    )

    result = handler.transform_response(
        model="gpt-5-mini",
        raw_response=raw_response,
        model_response=model_response,
        logging_obj=Mock(),
        request_data={"model": "gpt-5-mini"},
        messages=[{"role": "user", "content": "What is the answer?"}],
        optional_params={},
        litellm_params={},
        encoding=Mock(),
    )

    # ── Part 1: reasoning_items on the response message ──────────────────────
    assert len(result.choices) == 1
    msg = result.choices[0].message

    assert msg.reasoning_content == summary_text, "reasoning_content should equal summary text"

    assert msg.reasoning_items is not None, "reasoning_items should be set"
    assert len(msg.reasoning_items) == 1
    ri = msg.reasoning_items[0]
    assert ri["type"] == "reasoning"
    assert ri["id"] == "rs_test001"
    assert ri["encrypted_content"] == encrypted, "encrypted_content must be preserved"
    assert len(ri["summary"]) == 1
    assert ri["summary"][0]["text"] == summary_text

    # ── Part 2: reasoning item round-trips through message history ────────────
    history = [
        {"role": "user", "content": "What is the answer?"},
        {
            "role": "assistant",
            "content": msg.content,
            "reasoning_items": msg.reasoning_items,
        },
        {"role": "user", "content": "Can you elaborate?"},
    ]
    input_items, _ = handler.convert_chat_completion_messages_to_responses_api(history)

    # The reasoning input item must appear before the assistant message item
    types = [item.get("type") for item in input_items]
    assert "reasoning" in types, "reasoning input item must be emitted for the assistant turn"

    reasoning_input = next(item for item in input_items if item.get("type") == "reasoning")
    assert reasoning_input["id"] == "rs_test001"
    assert reasoning_input["encrypted_content"] == encrypted
    assert reasoning_input["summary"][0]["text"] == summary_text

    # reasoning item must come before the assistant message item
    reasoning_idx = types.index("reasoning")
    assistant_msg_idx = next(
        i for i, item in enumerate(input_items) if item.get("type") == "message" and item.get("role") == "assistant"
    )
    assert reasoning_idx < assistant_msg_idx, "reasoning input item must precede the assistant message item"


def test_reasoning_items_streaming_emitted_on_response_completed():
    """
    Streaming: verify that reasoning_items (with encrypted_content) are emitted
    on the delta of the response.completed chunk, enabling the caller to
    round-trip them in subsequent requests.
    """
    from litellm.completion_extras.litellm_responses_transformation.transformation import (
        OpenAiResponsesToChatCompletionStreamIterator,
    )

    iterator = OpenAiResponsesToChatCompletionStreamIterator(streaming_response=None, sync_stream=True)

    encrypted = "gAAAAABpw5xyz987FAKE=="
    summary_text = "**Reasoning summary**\n\nModel thought about this carefully."

    chunk = {
        "type": "response.completed",
        "response": {
            "id": "resp_stream001",
            "status": "completed",
            "output": [
                {
                    "type": "reasoning",
                    "id": "rs_stream001",
                    "encrypted_content": encrypted,
                    "summary": [{"type": "summary_text", "text": summary_text}],
                },
                {
                    "type": "message",
                    "id": "msg_stream001",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "The answer."}],
                    "status": "completed",
                },
            ],
            "usage": {
                "input_tokens": 10,
                "output_tokens": 5,
                "total_tokens": 15,
                "input_tokens_details": {"cached_tokens": 0},
                "output_tokens_details": {"reasoning_tokens": 0},
            },
        },
    }

    result = iterator.chunk_parser(chunk)

    assert len(result.choices) == 1
    delta = result.choices[0].delta

    # finish_reason must be set (response is complete)
    assert result.choices[0].finish_reason == "stop"

    # reasoning_items must be on the delta
    assert getattr(delta, "reasoning_items", None) is not None, (
        "reasoning_items must be present on the response.completed delta"
    )
    assert len(delta.reasoning_items) == 1
    ri = delta.reasoning_items[0]
    assert ri["type"] == "reasoning"
    assert ri["id"] == "rs_stream001"
    assert ri["encrypted_content"] == encrypted, "encrypted_content must be preserved in streaming"
    assert ri["summary"][0]["text"] == summary_text


def test_reasoning_output_item_done_emits_signed_thinking_blocks_the_stream_keeps():
    """A chatgpt /v1/messages stream drops the reasoning item unless this delta carries thinking_blocks.

    response.output_item.done is the only event that has encrypted_content. The chat delta has to
    expose it as a signed thinking block, and that block alone has to count as stream content.
    """
    from unittest.mock import MagicMock

    from litellm.completion_extras.litellm_responses_transformation.transformation import (
        OpenAiResponsesToChatCompletionStreamIterator,
    )
    from litellm.litellm_core_utils.prompt_templates.common_utils import encrypted_reasoning_signature
    from litellm.litellm_core_utils.streaming_handler import CustomStreamWrapper
    from litellm.llms.anthropic.messages.adapters.transformation import LiteLLMAnthropicMessagesAdapter

    encrypted: Final = "gAAAA_round_trip"
    done: Final = {
        "type": "response.output_item.done",
        "output_index": 0,
        "item": {
            "type": "reasoning",
            "id": "rs_done",
            "encrypted_content": encrypted,
            "summary": [],
        },
    }
    result: Final = OpenAiResponsesToChatCompletionStreamIterator(
        streaming_response=None, sync_stream=True, streams_reasoning_signatures=True
    ).chunk_parser(done)
    blocks: Final = result.choices[0].delta.thinking_blocks
    assert blocks is not None
    assert blocks[0]["type"] == "redacted_thinking"
    assert blocks[0]["data"] == encrypted_reasoning_signature(encrypted)
    assert blocks[0]["index"] == 0
    assert getattr(result.choices[0].delta, "reasoning_content", None) in (None, "")

    wrapper: Final = CustomStreamWrapper(
        completion_stream=None,
        model="chatgpt/gpt-6.1-sol",
        logging_obj=MagicMock(),
        custom_llm_provider="chatgpt",
    )
    assert wrapper.is_chunk_non_empty({}, result, {}) is True

    block_type, start = LiteLLMAnthropicMessagesAdapter().translate_streaming_openai_chunk_to_anthropic_content_block(
        choices=result.choices
    )
    assert block_type == "redacted_thinking"
    assert start["data"] == encrypted_reasoning_signature(encrypted)


_SIGNED_REASONING_STREAM_BODY: Final[Mapping[str, object]] = {
    **_searched_responses_body("azure/gpt-6-sol"),
    "output": [
        {"type": "reasoning", "id": "rs_signed", "summary": [], "encrypted_content": "gAAAA_consumer"},
        _PONG_MESSAGE,
    ],
}


def _signed_reasoning_sse() -> str:
    events: Final = (
        {
            "type": "response.created",
            "response": {**_SIGNED_REASONING_STREAM_BODY, "status": "in_progress", "output": [], "usage": None},
        },
        {"type": "response.output_item.done", "output_index": 0, "item": _SIGNED_REASONING_STREAM_BODY["output"][0]},
        {
            "type": "response.output_text.delta",
            "item_id": "msg_logged_call_type",
            "output_index": 1,
            "content_index": 0,
            "delta": "pong",
        },
        {"type": "response.completed", "response": _SIGNED_REASONING_STREAM_BODY},
    )
    return "".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events)


_AZURE_BRIDGE_KWARGS: Final[Mapping[str, object]] = {
    "api_base": "https://example.invalid",
    "api_version": "2025-04-01-preview",
    "api_key": "test-key",
}


@pytest.mark.asyncio
async def test_streamed_reasoning_signature_reaches_messages_clients_and_never_chat_completions_deltas(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.litellm_core_utils.prompt_templates.common_utils import encrypted_reasoning_signature

    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    with respx.mock(assert_all_called=True) as router:
        router.post(url__startswith="https://example.invalid/openai/responses").mock(
            side_effect=lambda _request: httpx.Response(
                200, text=_signed_reasoning_sse(), headers={"content-type": "text/event-stream"}
            )
        )
        chat_stream: Final = await litellm.acompletion(
            model="azure/gpt-6-sol",
            messages=[{"role": "user", "content": "ping"}],
            tools=[_GET_WEATHER_TOOL],
            stream=True,
            **_AZURE_BRIDGE_KWARGS,
        )
        chat_deltas: Final = [chunk.choices[0].delta async for chunk in chat_stream if chunk.choices]
        messages_stream: Final = await litellm.anthropic.messages.acreate(
            model="azure/gpt-6-sol",
            messages=[{"role": "user", "content": "ping"}],
            tools=[{"name": "get_weather", "input_schema": {"type": "object", "properties": {}}}],
            max_tokens=64,
            stream=True,
            **_AZURE_BRIDGE_KWARGS,
        )
        sse: Final = b"".join([chunk async for chunk in messages_stream]).decode()

    assert [
        getattr(delta, "thinking_blocks", None) for delta in chat_deltas if getattr(delta, "thinking_blocks", None)
    ] == []
    assert "".join(delta.content or "" for delta in chat_deltas) == "pong"
    messages_events: Final = [
        json.loads(line[len("data: ") :]) for line in sse.splitlines() if line.startswith("data: ")
    ]
    started: Final = [event["content_block"] for event in messages_events if event.get("type") == "content_block_start"]
    assert [block["type"] for block in started] == ["redacted_thinking", "text"]
    assert started[0]["data"] == encrypted_reasoning_signature("gAAAA_consumer")


def test_reasoning_output_item_done_with_summary_signs_the_thinking_text():
    from litellm.completion_extras.litellm_responses_transformation.transformation import (
        OpenAiResponsesToChatCompletionStreamIterator,
    )
    from litellm.litellm_core_utils.prompt_templates.common_utils import encrypted_reasoning_signature

    encrypted: Final = "gAAAA_with_summary"
    done: Final = {
        "type": "response.output_item.done",
        "output_index": 2,
        "item": {
            "type": "reasoning",
            "id": "rs_sum",
            "encrypted_content": encrypted,
            "summary": [{"type": "summary_text", "text": "Oslo is colder."}],
        },
    }
    result: Final = OpenAiResponsesToChatCompletionStreamIterator(
        streaming_response=None, sync_stream=True, streams_reasoning_signatures=True
    ).chunk_parser(done)
    block: Final = result.choices[0].delta.thinking_blocks[0]
    assert block["type"] == "thinking"
    assert block["thinking"] == "Oslo is colder."
    assert block["signature"] == encrypted_reasoning_signature(encrypted)
    assert block["index"] == 2


def test_streamed_reasoning_summary_reaches_messages_clients_once_with_its_signature():
    from litellm.completion_extras.litellm_responses_transformation.transformation import (
        OpenAiResponsesToChatCompletionStreamIterator,
    )
    from litellm.litellm_core_utils.prompt_templates.common_utils import encrypted_reasoning_signature
    from litellm.llms.anthropic.messages.adapters.streaming_iterator import AnthropicStreamWrapper
    from litellm.types.utils import Delta, ModelResponseStream, StreamingChoices

    encrypted: Final = "gAAAA_streamed_summary"
    events: Final = (
        {"type": "response.reasoning_summary_part.added", "output_index": 0, "summary_index": 0},
        {"type": "response.reasoning_summary_text.delta", "output_index": 0, "delta": "Oslo is "},
        {"type": "response.reasoning_summary_text.delta", "output_index": 0, "delta": "colder."},
        {
            "type": "response.output_item.done",
            "output_index": 0,
            "item": {
                "type": "reasoning",
                "id": "rs_streamed",
                "encrypted_content": encrypted,
                "summary": [{"type": "summary_text", "text": "Oslo is colder."}],
            },
        },
        {"type": "response.output_text.delta", "output_index": 1, "delta": "Oslo."},
    )
    parser: Final = OpenAiResponsesToChatCompletionStreamIterator(
        streaming_response=None, sync_stream=True, streams_reasoning_signatures=True
    )
    chunks: Final = (
        *(parser.chunk_parser(event) for event in events),
        ModelResponseStream(choices=[StreamingChoices(index=0, delta=Delta(), finish_reason="stop")]),
    )

    sse_events: Final = list(AnthropicStreamWrapper(completion_stream=iter(chunks), model="chatgpt/gpt-5.5"))
    deltas: Final = [event["delta"] for event in sse_events if event.get("type") == "content_block_delta"]
    assert "".join(d.get("thinking", "") for d in deltas if d["type"] == "thinking_delta") == "Oslo is colder."
    assert [d["signature"] for d in deltas if d["type"] == "signature_delta"] == [
        encrypted_reasoning_signature(encrypted)
    ]


def test_reasoning_item_repeated_at_stream_end_reaches_messages_clients_once():
    from litellm.completion_extras.litellm_responses_transformation.transformation import (
        OpenAiResponsesToChatCompletionStreamIterator,
    )
    from litellm.litellm_core_utils.prompt_templates.common_utils import encrypted_reasoning_signature
    from litellm.llms.anthropic.messages.adapters.streaming_iterator import AnthropicStreamWrapper
    from litellm.types.utils import Delta, ModelResponseStream, StreamingChoices

    encrypted: Final = "gAAAA_completed_repeat"
    reasoning_item: Final = {"type": "reasoning", "id": "rs_repeat", "summary": [], "encrypted_content": encrypted}
    events: Final = (
        {"type": "response.output_item.done", "output_index": 0, "item": reasoning_item},
        {"type": "response.output_text.delta", "output_index": 1, "delta": "Oslo."},
    )
    parser: Final = OpenAiResponsesToChatCompletionStreamIterator(
        streaming_response=None, sync_stream=True, streams_reasoning_signatures=True
    )
    chunks: Final = (
        *(parser.chunk_parser(event) for event in events),
        ModelResponseStream(
            choices=[StreamingChoices(index=0, delta=Delta(reasoning_items=[reasoning_item]), finish_reason=None)]
        ),
        ModelResponseStream(choices=[StreamingChoices(index=0, delta=Delta(), finish_reason="stop")]),
    )

    sse_events: Final = list(AnthropicStreamWrapper(completion_stream=iter(chunks), model="azure/gpt-5.4-nano"))
    started: Final = [event["content_block"] for event in sse_events if event.get("type") == "content_block_start"]
    assert [block["type"] for block in started] == ["redacted_thinking", "text"]
    assert started[0]["data"] == encrypted_reasoning_signature(encrypted)


def test_reasoning_output_item_done_without_encrypted_content_stays_empty():
    from litellm.completion_extras.litellm_responses_transformation.transformation import (
        OpenAiResponsesToChatCompletionStreamIterator,
    )

    done: Final = {
        "type": "response.output_item.done",
        "output_index": 0,
        "item": {
            "type": "reasoning",
            "id": "rs_plain",
            "summary": [{"type": "summary_text", "text": "already streamed"}],
        },
    }
    result: Final = OpenAiResponsesToChatCompletionStreamIterator(
        streaming_response=None, sync_stream=True, streams_reasoning_signatures=True
    ).chunk_parser(done)
    assert getattr(result.choices[0].delta, "thinking_blocks", None) in (None, [])


def test_transform_response_hands_encrypted_reasoning_to_messages_clients_only():
    from unittest.mock import Mock

    from litellm.litellm_core_utils.prompt_templates.common_utils import encrypted_reasoning_signature
    from litellm.llms.anthropic.messages.adapters.transformation import (
        LiteLLMAnthropicMessagesAdapter,
    )
    from litellm.types.llms.openai import ResponsesAPIResponse
    from litellm.types.utils import ModelResponse, Usage

    encrypted: Final = "gAAAA_non_stream"
    reasoning: Final = ResponseReasoningItem(
        id="rs_tool",
        summary=[],
        type="reasoning",
        content=None,
        encrypted_content=encrypted,
        status=None,
    )
    function_call: Final = ResponseFunctionToolCall(
        id="fc_1",
        type="function_call",
        status="completed",
        arguments='{"city":"Oslo"}',
        call_id="call_1",
        name="get_weather",
    )
    raw: Final = ResponsesAPIResponse.model_construct(
        id="resp_tool",
        created_at=1,
        error=None,
        incomplete_details=None,
        model="gpt-6.1-sol",
        output=[reasoning, function_call],
        status="completed",
        usage=None,
    )
    model_response: Final = ModelResponse(
        id="chatcmpl-tool",
        created=1,
        model=None,
        object="chat.completion",
        system_fingerprint=None,
        choices=[],
        usage=Usage(completion_tokens=0, prompt_tokens=0, total_tokens=0),
    )
    result: Final = LiteLLMResponsesTransformationHandler().transform_response(
        model="gpt-6.1-sol",
        raw_response=raw,
        model_response=model_response,
        logging_obj=Mock(),
        request_data={"model": "gpt-6.1-sol"},
        messages=[{"role": "user", "content": "Which city?"}],
        optional_params={},
        litellm_params={},
        encoding=Mock(),
    )
    message: Final = result.choices[0].message
    assert message.reasoning_items[0]["encrypted_content"] == encrypted
    assert "thinking_blocks" not in result.model_dump()["choices"][0]["message"]
    assert message.tool_calls[0].function.name == "get_weather"

    anthropic_response: Final = LiteLLMAnthropicMessagesAdapter().translate_openai_response_to_anthropic(
        response=result, tool_name_mapping=None
    )
    content: Final = anthropic_response["content"]
    assert [block["type"] for block in content] == ["redacted_thinking", "tool_use"]
    assert content[0]["data"] == encrypted_reasoning_signature(encrypted)


@pytest.mark.parametrize(
    ("call_type", "raw_content"),
    [
        pytest.param(
            "anthropic_messages", [{"type": "reasoning_text", "text": "17 * 23 is 391."}], id="messages_client"
        ),
        pytest.param("acompletion", [], id="chat_client_reasoning_items_unchanged"),
    ],
)
def test_transform_response_hands_raw_reasoning_text_to_messages_clients_as_thinking(
    call_type: str, raw_content: list[dict[str, str]]
):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from litellm.litellm_core_utils.prompt_templates.common_utils import encrypted_reasoning_signature
    from litellm.llms.anthropic.messages.adapters.transformation import (
        LiteLLMAnthropicMessagesAdapter,
    )
    from litellm.types.llms.openai import ResponsesAPIResponse
    from litellm.types.utils import ModelResponse, Usage

    encrypted: Final = "opaque-reasoning-handle"
    reasoning: Final = ResponseReasoningItem.model_validate(
        {
            "id": "rs_raw",
            "type": "reasoning",
            "summary": [],
            "content": [{"type": "reasoning_text", "text": "17 * 23 is 391."}],
            "encrypted_content": encrypted,
        }
    )
    answer: Final = ResponseOutputMessage.model_validate(
        {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": "391", "annotations": []}],
        }
    )
    raw: Final = ResponsesAPIResponse.model_construct(
        id="resp_raw",
        created_at=1,
        error=None,
        incomplete_details=None,
        model="deepseek-flash",
        output=[reasoning, answer],
        status="completed",
        usage=None,
    )
    result: Final = LiteLLMResponsesTransformationHandler().transform_response(
        model="deepseek-flash",
        raw_response=raw,
        model_response=ModelResponse(
            id="chatcmpl-raw",
            created=1,
            model=None,
            object="chat.completion",
            system_fingerprint=None,
            choices=[],
            usage=Usage(completion_tokens=0, prompt_tokens=0, total_tokens=0),
        ),
        logging_obj=SimpleNamespace(call_type=call_type),
        request_data={"model": "deepseek-flash"},
        messages=[{"role": "user", "content": "What is 17 * 23?"}],
        optional_params={},
        litellm_params={},
        encoding=Mock(),
    )

    assert list(result.choices[0].message.reasoning_items[0].get("content") or ()) == raw_content
    if not raw_content:
        return

    anthropic_response: Final = LiteLLMAnthropicMessagesAdapter().translate_openai_response_to_anthropic(
        response=result, tool_name_mapping=None
    )
    assert anthropic_response["content"] == [
        {"type": "thinking", "thinking": "17 * 23 is 391.", "signature": encrypted_reasoning_signature(encrypted)},
        {"type": "text", "text": "391"},
    ]


@pytest.mark.parametrize(
    ("call_type", "kept_ids"),
    [
        pytest.param("anthropic_messages", ["rs_first", "rs_second"], id="messages_client_keeps_every_item"),
        pytest.param("acompletion", ["rs_second"], id="chat_client_keeps_the_last_item"),
    ],
)
def test_non_streamed_tool_turn_hands_messages_clients_every_reasoning_item(
    call_type: str, kept_ids: list[str]
) -> None:
    from types import SimpleNamespace
    from unittest.mock import Mock

    from litellm.types.llms.openai import ResponsesAPIResponse
    from litellm.types.utils import ModelResponse, Usage

    def reasoning(item_id: str) -> ResponseReasoningItem:
        return ResponseReasoningItem(
            id=item_id, summary=[], type="reasoning", content=None, encrypted_content=f"gAAAA_{item_id}", status=None
        )

    def call(index: int, city: str) -> ResponseFunctionToolCall:
        return ResponseFunctionToolCall(
            id=f"fc_{index}",
            type="function_call",
            status="completed",
            arguments=json.dumps({"city": city}),
            call_id=f"call_{index}",
            name="get_weather",
        )

    raw: Final = ResponsesAPIResponse.model_construct(
        id="resp_two_reasoning",
        created_at=1,
        error=None,
        incomplete_details=None,
        model="gpt-5.4-nano",
        output=[reasoning("rs_first"), call(1, "Oslo"), reasoning("rs_second"), call(2, "Lyon")],
        status="completed",
        usage=None,
    )
    result: Final = LiteLLMResponsesTransformationHandler().transform_response(
        model="gpt-5.4-nano",
        raw_response=raw,
        model_response=ModelResponse(
            id="chatcmpl-two-reasoning",
            created=1,
            model=None,
            object="chat.completion",
            system_fingerprint=None,
            choices=[],
            usage=Usage(completion_tokens=0, prompt_tokens=0, total_tokens=0),
        ),
        logging_obj=SimpleNamespace(call_type=call_type),
        request_data={"model": "gpt-5.4-nano"},
        messages=[{"role": "user", "content": "Oslo or Lyon?"}],
        optional_params={},
        litellm_params={"custom_llm_provider": "chatgpt"},
        encoding=Mock(),
    )

    message: Final = result.choices[0].message
    assert [item["id"] for item in message.reasoning_items] == kept_ids
    assert [tool_call.function.name for tool_call in message.tool_calls] == ["get_weather", "get_weather"]


def test_streaming_function_call_tool_id_for_degenerate_call_id():
    """In streaming, Bedrock Mantle's function_call event carries a unique ``id``
    (``fc_...``) and a non-unique, index-based ``call_id`` (``call_0``). For that
    degenerate form the chat tool-call chunk must use the unique ``id`` so multi-turn
    streaming agents don't collapse every tool call to the same id (which makes the
    agent loop). A normal (unique) ``call_id`` must be preserved. Regression for the
    bedrock-mantle gpt-5.5 streaming path."""
    from litellm.completion_extras.litellm_responses_transformation.transformation import (
        OpenAiResponsesToChatCompletionStreamIterator,
    )

    def stream_tool_id(item_id, call_id):
        chunk = {
            "type": "response.output_item.added",
            "output_index": 0,
            "item": {
                "type": "function_call",
                "id": item_id,
                "call_id": call_id,
                "name": "get_weather",
                "arguments": "",
            },
        }
        out = OpenAiResponsesToChatCompletionStreamIterator.translate_responses_chunk_to_openai_stream(chunk)
        tool_calls = out.model_dump()["choices"][0]["delta"]["tool_calls"]
        assert tool_calls, "expected a tool_call chunk in the streaming delta"
        return tool_calls[0]["id"]

    assert stream_tool_id("fc_unique_abc123", "call_0") == "fc_unique_abc123"
    assert stream_tool_id("fc_2", "call_tokyo") == "call_tokyo"


def test_streaming_chunks_share_one_chat_completion_id():
    """Every chunk of one streamed chat completion must carry the same ``id``, per the
    OpenAI spec. The bridge builds a fresh ``ModelResponseStream`` per Responses event,
    so without a stream-scoped id each chunk got a new ``chatcmpl-<uuid>`` and clients
    that validate id consistency (openai-go's ChatCompletionAccumulator) silently
    dropped every chunk after the first. Regression for #32854."""
    from litellm.completion_extras.litellm_responses_transformation.transformation import (
        OpenAiResponsesToChatCompletionStreamIterator,
    )

    iterator = OpenAiResponsesToChatCompletionStreamIterator(streaming_response=None, sync_stream=True)
    events = [
        {"type": "response.created", "response": {"id": "resp_abc", "output": []}},
        {"type": "response.output_text.delta", "delta": "Hel"},
        {"type": "response.output_text.delta", "delta": "lo"},
        {
            "type": "response.completed",
            "response": {"id": "resp_abc", "output": [{"type": "message"}]},
        },
    ]

    ids = [iterator.chunk_parser(event).id for event in events]

    assert len(set(ids)) == 1, f"streamed chunks carried different ids: {ids}"
    assert ids[0], "streamed chunks carried an empty id"

    other_stream = OpenAiResponsesToChatCompletionStreamIterator(streaming_response=None, sync_stream=True)
    assert other_stream.chunk_parser(events[1]).id != ids[0], (
        "a separate stream must get its own id, not a process-wide one"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "stream_options,expected_wire_stream_options",
    [
        ({"include_usage": True, "include_obfuscation": False}, {"include_obfuscation": False}),
        ({"include_usage": True}, None),
    ],
)
async def test_acompletion_bridge_normalizes_stream_options_on_the_wire(stream_options, expected_wire_stream_options):
    """include_usage must be stripped from the /v1/responses body; include_obfuscation must survive as a dict."""
    from unittest.mock import AsyncMock

    from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler

    responses_payload = {
        "id": "resp_bridge_stream_options",
        "object": "response",
        "created_at": 1734366691,
        "status": "completed",
        "model": "gpt-5.5",
        "output": [
            {
                "type": "message",
                "id": "msg_1",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "hi", "annotations": []}],
            }
        ],
        "parallel_tool_calls": True,
        "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
        "error": None,
        "incomplete_details": None,
        "instructions": None,
        "metadata": None,
        "temperature": None,
        "tool_choice": "auto",
        "tools": [],
        "top_p": None,
        "max_output_tokens": None,
        "previous_response_id": None,
        "reasoning": None,
        "truncation": None,
        "user": None,
    }

    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.text = json.dumps(responses_payload)
    mock_response.headers = httpx.Headers({})
    mock_response.json.return_value = responses_payload

    with patch.object(AsyncHTTPHandler, "post", new_callable=AsyncMock) as mock_post:
        mock_post.return_value = mock_response

        await litellm.acompletion(
            model="openai/responses/gpt-5.5",
            messages=[{"role": "user", "content": "hi"}],
            api_key="fake-api-key",
            stream_options=stream_options,
        )

    mock_post.assert_called_once()
    post_kwargs = mock_post.call_args.kwargs
    request_body = post_kwargs["json"] if "json" in post_kwargs else json.loads(post_kwargs["data"])
    if expected_wire_stream_options is None:
        assert "stream_options" not in request_body
    else:
        assert request_body["stream_options"] == expected_wire_stream_options


def test_chunk_parser_custom_tool_call_stream_sequence():
    """Cursor agent mode drives grammar/freeform ``custom_tool_call`` items (e.g. its
    ApplyPatch tool). The stream converter must surface them as chat-completions
    tool_call deltas: the added event opens the call (id from ``call_id``, name, empty
    arguments), each ``custom_tool_call_input.delta`` streams arguments, the done event
    must NOT finish the stream, and ``response.completed`` must report
    finish_reason="tool_calls". Before the fix every one of these events fell through
    to an empty-content chunk and the completed event said "stop", so Cursor never saw
    the tool call and agent mode stalled."""
    from litellm.completion_extras.litellm_responses_transformation.transformation import (
        OpenAiResponsesToChatCompletionStreamIterator,
    )

    iterator = OpenAiResponsesToChatCompletionStreamIterator(streaming_response=None, sync_stream=True)

    added = iterator.chunk_parser(
        {
            "type": "response.output_item.added",
            "output_index": 1,
            "item": {
                "type": "custom_tool_call",
                "id": "ctc_1",
                "call_id": "call_patch1",
                "name": "ApplyPatch",
                "input": "",
            },
        }
    )
    tool_call = added.choices[0].delta.tool_calls[0]
    assert tool_call.id == "call_patch1"
    assert tool_call.type == "function"
    assert tool_call.function.name == "ApplyPatch"
    assert tool_call.function.arguments == ""
    assert tool_call.index == 0
    assert added.choices[0].finish_reason is None

    delta = iterator.chunk_parser(
        {
            "type": "response.custom_tool_call_input.delta",
            "output_index": 1,
            "delta": "*** Begin Patch",
        }
    )
    delta_tool_call = delta.choices[0].delta.tool_calls[0]
    assert delta_tool_call.function.arguments == "*** Begin Patch"
    assert delta_tool_call.index == 0
    assert delta.choices[0].finish_reason is None

    done = iterator.chunk_parser(
        {
            "type": "response.output_item.done",
            "output_index": 1,
            "item": {
                "type": "custom_tool_call",
                "call_id": "call_patch1",
                "name": "ApplyPatch",
                "input": "*** Begin Patch",
            },
        }
    )
    assert done.choices[0].finish_reason is None

    completed = iterator.chunk_parser(
        {
            "type": "response.completed",
            "response": {
                "output": [
                    {"type": "reasoning", "id": "rs_1"},
                    {"type": "custom_tool_call", "call_id": "call_patch1"},
                ],
                "usage": {"input_tokens": 7, "output_tokens": 3, "total_tokens": 10},
            },
        }
    )
    assert completed.choices[0].finish_reason == "tool_calls"
    assert completed.usage is not None
    assert completed.usage.total_tokens == 10


def test_chunk_parser_remaps_tool_call_indices_sequentially():
    """Responses API output_index counts every output item, so a reasoning model's
    first tool call arrives at output_index >= 1. Chat-completions clients accumulate
    streamed tool_calls by index and expect the first call at 0; Cursor agent mode
    misplaces calls when indices start above 0 (the community BYOK bridge assigns its
    own sequential indices for the same reason). The iterator must remap each distinct
    output_index to the next sequential slot and route argument deltas to the mapped
    slot."""
    from litellm.completion_extras.litellm_responses_transformation.transformation import (
        OpenAiResponsesToChatCompletionStreamIterator,
    )

    iterator = OpenAiResponsesToChatCompletionStreamIterator(streaming_response=None, sync_stream=True)

    first = iterator.chunk_parser(
        {
            "type": "response.output_item.added",
            "output_index": 2,
            "item": {
                "type": "function_call",
                "id": "fc_1",
                "call_id": "call_read1",
                "name": "read_file",
                "arguments": "",
            },
        }
    )
    assert first.choices[0].delta.tool_calls[0].index == 0

    first_args = iterator.chunk_parser(
        {
            "type": "response.function_call_arguments.delta",
            "output_index": 2,
            "delta": '{"path":',
        }
    )
    assert first_args.choices[0].delta.tool_calls[0].index == 0

    second = iterator.chunk_parser(
        {
            "type": "response.output_item.added",
            "output_index": 4,
            "item": {
                "type": "function_call",
                "id": "fc_2",
                "call_id": "call_grep1",
                "name": "grep",
                "arguments": "",
            },
        }
    )
    assert second.choices[0].delta.tool_calls[0].index == 1

    second_args = iterator.chunk_parser(
        {
            "type": "response.function_call_arguments.delta",
            "output_index": 4,
            "delta": '{"pattern":',
        }
    )
    assert second_args.choices[0].delta.tool_calls[0].index == 1


def test_convert_response_output_custom_tool_call_to_tool_calls_choice():
    """Non-streaming twin of the custom_tool_call fix: a typed ResponseCustomToolCall
    output item must become a chat tool_call (arguments = the raw custom input string,
    id = call_id) in a finish_reason="tool_calls" choice instead of being silently
    dropped, which left Cursor agent mode with an empty assistant message."""
    from openai.types.responses import ResponseCustomToolCall

    from litellm.completion_extras.litellm_responses_transformation.transformation import (
        LiteLLMResponsesTransformationHandler,
    )

    item = ResponseCustomToolCall(
        type="custom_tool_call",
        id="ctc_9",
        call_id="call_custom9",
        name="ApplyPatch",
        input="*** Begin Patch\n*** End Patch",
    )

    choices = LiteLLMResponsesTransformationHandler._convert_response_output_to_choices([item])

    assert len(choices) == 1
    choice = choices[0]
    assert choice.finish_reason == "tool_calls"
    tool_call = choice.message.tool_calls[0]
    assert tool_call.id == "call_custom9"
    assert tool_call.function.name == "ApplyPatch"
    assert tool_call.function.arguments == "*** Begin Patch\n*** End Patch"


def test_convert_response_output_accumulates_raw_tool_calls_into_one_choice():
    """Raw dict and generic-pydantic tool-call items must accumulate into the single
    trailing tool_calls choice exactly like typed items. Emitting one choice per tool
    call (the old raw-dict behavior) hid every call after choices[0] from chat
    clients, which read only the first choice; a multi-tool agent turn through the
    completion bridge lost all but one call."""
    from litellm.completion_extras.litellm_responses_transformation.transformation import (
        LiteLLMResponsesTransformationHandler,
    )

    handler = LiteLLMResponsesTransformationHandler()
    items = [
        {
            "type": "function_call",
            "id": "fc_1",
            "call_id": "call_read42",
            "name": "read_file",
            "arguments": '{"path": "a.py"}',
        },
        {
            "type": "custom_tool_call",
            "id": "ctc_1",
            "call_id": "call_patch42",
            "name": "ApplyPatch",
            "input": "*** Begin Patch",
        },
    ]

    choices = LiteLLMResponsesTransformationHandler._convert_response_output_to_choices(
        items,
        handle_raw_dict_callback=handler._handle_raw_dict_response_item,
    )

    assert len(choices) == 1
    choice = choices[0]
    assert choice.finish_reason == "tool_calls"
    tool_calls = choice.message.tool_calls
    assert len(tool_calls) == 2
    assert tool_calls[0].id == "call_read42"
    assert tool_calls[0].function.name == "read_file"
    assert tool_calls[0].function.arguments == '{"path": "a.py"}'
    assert tool_calls[1].id == "call_patch42"
    assert tool_calls[1].function.name == "ApplyPatch"
    assert tool_calls[1].function.arguments == "*** Begin Patch"


def test_convert_response_output_generic_pydantic_message_item():
    """litellm's completion bridge (used for non-Responses-native providers behind the
    router) emits GenericResponseOutputItem pydantic models rather than openai SDK
    classes. The converter must normalize unrecognized pydantic items through the
    raw-dict handler instead of dropping them; dropping them made transform_response
    raise 'Unknown items in responses API response' on an otherwise-successful
    completion (hit live via /cursor/chat/completions multi-turn tool round trips)."""
    from litellm.completion_extras.litellm_responses_transformation.transformation import (
        LiteLLMResponsesTransformationHandler,
    )
    from litellm.types.responses.main import GenericResponseOutputItem, OutputText

    handler = LiteLLMResponsesTransformationHandler()
    item = GenericResponseOutputItem(
        type="message",
        id="msg_generic1",
        status="completed",
        role="assistant",
        content=[OutputText(type="output_text", text="42", annotations=[])],
    )

    choices = LiteLLMResponsesTransformationHandler._convert_response_output_to_choices(
        [item],
        handle_raw_dict_callback=handler._handle_raw_dict_response_item,
    )

    assert len(choices) == 1
    assert choices[0].message.content == "42"
    assert choices[0].finish_reason == "stop"


def test_convert_response_output_merges_message_reasoning_and_function_call() -> None:
    message: Final = ResponseOutputMessage(
        id="msg_weather",
        content=[
            ResponseOutputText(
                annotations=[
                    {
                        "type": "url_citation",
                        "start_index": 0,
                        "end_index": 5,
                        "title": "Forecast",
                        "url": "https://example.com/forecast",
                    }
                ],
                text="Sunny.",
                type="output_text",
                logprobs=[],
            )
        ],
        role="assistant",
        status="completed",
        type="message",
    )
    reasoning: Final = ResponseReasoningItem(
        id="rs_before",
        summary=[Summary(type="summary_text", text="Checking the forecast.")],
        type="reasoning",
        content=None,
        encrypted_content=None,
        status=None,
    )
    pending_reasoning: Final = ResponseReasoningItem(
        id="rs_after",
        summary=[Summary(type="summary_text", text="The location is Paris.")],
        type="reasoning",
        content=None,
        encrypted_content=None,
        status=None,
    )
    function_call: Final = ResponseFunctionToolCall(
        id="fc_1",
        type="function_call",
        status="completed",
        arguments='{"city":"Paris"}',
        call_id="call_1",
        name="get_weather",
    )

    message_and_call: Final = LiteLLMResponsesTransformationHandler._convert_response_output_to_choices(
        (message, function_call)
    )
    assert len(message_and_call) == 1
    assert message_and_call[0].index == 0
    assert message_and_call[0].finish_reason == "tool_calls"
    assert message_and_call[0].message.role == "assistant"
    assert message_and_call[0].message.content == "Sunny."
    assert message_and_call[0].message.annotations == [
        {
            "type": "url_citation",
            "start_index": 0,
            "end_index": 5,
            "title": "Forecast",
            "url": "https://example.com/forecast",
        }
    ]
    function_calls: Final = message_and_call[0].message.tool_calls
    assert function_calls is not None
    assert len(function_calls) == 1
    assert function_calls[0].function.name == "get_weather"
    assert function_calls[0].function.arguments == '{"city":"Paris"}'

    reasoning_before_message: Final = LiteLLMResponsesTransformationHandler._convert_response_output_to_choices(
        (reasoning, message, function_call)
    )
    assert len(reasoning_before_message) == 1
    assert reasoning_before_message[0].message.reasoning_content == "Checking the forecast."
    reasoning_before_items: Final = reasoning_before_message[0].message.reasoning_items
    assert reasoning_before_items is not None
    assert reasoning_before_items[0]["id"] == "rs_before"

    reasoning_after_message: Final = LiteLLMResponsesTransformationHandler._convert_response_output_to_choices(
        (message, pending_reasoning, function_call)
    )
    assert len(reasoning_after_message) == 1
    assert reasoning_after_message[0].message.reasoning_content == "The location is Paris."
    reasoning_after_items: Final = reasoning_after_message[0].message.reasoning_items
    assert reasoning_after_items is not None
    assert reasoning_after_items[0]["id"] == "rs_after"

    merged_reasoning: Final = LiteLLMResponsesTransformationHandler._convert_response_output_to_choices(
        (reasoning, message, pending_reasoning, function_call)
    )
    assert len(merged_reasoning) == 1
    assert merged_reasoning[0].message.reasoning_content == "Checking the forecast. The location is Paris."
    merged_reasoning_items: Final = merged_reasoning[0].message.reasoning_items
    assert merged_reasoning_items is not None
    assert [item["id"] for item in merged_reasoning_items] == ["rs_before", "rs_after"]

    tool_only: Final = LiteLLMResponsesTransformationHandler._convert_response_output_to_choices((function_call,))
    assert len(tool_only) == 1
    assert tool_only[0].index == 0
    assert tool_only[0].finish_reason == "tool_calls"
    assert tool_only[0].message.content is None
    assert tool_only[0].message.tool_calls is not None
    assert len(tool_only[0].message.tool_calls) == 1

    message_only: Final = LiteLLMResponsesTransformationHandler._convert_response_output_to_choices((message,))
    assert len(message_only) == 1
    assert message_only[0].index == 0
    assert message_only[0].finish_reason == "stop"
    assert message_only[0].message.content == "Sunny."
    assert message_only[0].message.tool_calls is None


def test_convert_response_output_merges_raw_dict_message_and_function_call() -> None:
    handler: Final = LiteLLMResponsesTransformationHandler()
    raw_message: Final = {
        "type": "message",
        "role": "assistant",
        "content": [{"type": "output_text", "text": "Let me check.", "annotations": []}],
    }
    raw_function_call: Final = {
        "type": "function_call",
        "id": "fc_1",
        "call_id": "call_1",
        "name": "get_weather",
        "arguments": '{"city":"Paris"}',
    }
    choices: Final = LiteLLMResponsesTransformationHandler._convert_response_output_to_choices(
        (raw_message, raw_function_call),
        handle_raw_dict_callback=handler._handle_raw_dict_response_item,
    )

    assert len(choices) == 1
    assert choices[0].index == 0
    assert choices[0].finish_reason == "tool_calls"
    assert choices[0].message.role == "assistant"
    assert choices[0].message.content == "Let me check."
    assert choices[0].message.tool_calls is not None
    assert len(choices[0].message.tool_calls) == 1


def test_convert_tools_to_responses_format_flattens_nested_custom_tool():
    from litellm.completion_extras.litellm_responses_transformation.transformation import (
        LiteLLMResponsesTransformationHandler,
    )

    handler = LiteLLMResponsesTransformationHandler()
    tools = [
        {
            "type": "custom",
            "custom": {"name": "ApplyPatch", "description": "V4A patch", "format": {"type": "text"}},
        },
        {"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}},
    ]
    converted = handler._convert_tools_to_responses_format(tools)
    assert converted[0] == {
        "type": "custom",
        "name": "ApplyPatch",
        "description": "V4A patch",
        "format": {"type": "text"},
    }
    assert converted[1]["type"] == "function"
    assert converted[1]["name"] == "f"


def test_convert_tools_to_responses_format_flattens_custom_tool_without_optional_keys():
    from litellm.completion_extras.litellm_responses_transformation.transformation import (
        LiteLLMResponsesTransformationHandler,
    )

    handler = LiteLLMResponsesTransformationHandler()
    converted = handler._convert_tools_to_responses_format([{"type": "custom", "custom": {"name": "Minimal"}}])
    assert converted[0] == {"type": "custom", "name": "Minimal"}


def test_convert_tools_to_responses_format_unwraps_nested_grammar_format():
    from litellm.completion_extras.litellm_responses_transformation.transformation import (
        LiteLLMResponsesTransformationHandler,
    )

    handler = LiteLLMResponsesTransformationHandler()
    converted = handler._convert_tools_to_responses_format(
        [
            {
                "type": "custom",
                "custom": {
                    "name": "ApplyPatch",
                    "format": {
                        "type": "grammar",
                        "grammar": {"definition": "start: patch", "syntax": "lark"},
                    },
                },
            }
        ]
    )
    assert converted[0] == {
        "type": "custom",
        "name": "ApplyPatch",
        "format": {"type": "grammar", "definition": "start: patch", "syntax": "lark"},
    }


def test_convert_tools_to_responses_format_text_format_passes_through():
    from litellm.completion_extras.litellm_responses_transformation.transformation import (
        LiteLLMResponsesTransformationHandler,
    )

    handler = LiteLLMResponsesTransformationHandler()
    converted = handler._convert_tools_to_responses_format(
        [{"type": "custom", "custom": {"name": "A", "format": {"type": "text"}}}]
    )
    assert converted[0] == {"type": "custom", "name": "A", "format": {"type": "text"}}


def test_convert_chat_completion_messages_maps_custom_tool_call_history():
    from litellm.completion_extras.litellm_responses_transformation.transformation import (
        LiteLLMResponsesTransformationHandler,
    )

    handler = LiteLLMResponsesTransformationHandler()
    input_items, instructions = handler.convert_chat_completion_messages_to_responses_api(
        [
            {"role": "user", "content": "use ApplyPatch"},
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "call_c",
                        "type": "custom",
                        "custom": {"name": "ApplyPatch", "input": "*** Begin Patch"},
                    },
                    {
                        "id": "call_f",
                        "type": "function",
                        "function": {"name": "shell", "arguments": '{"cmd": "ls"}'},
                    },
                ],
            },
            {"role": "tool", "tool_call_id": "call_c", "content": "patch applied"},
            {"role": "tool", "tool_call_id": "call_f", "content": "a.py"},
        ]
    )
    assert {
        "type": "custom_tool_call",
        "call_id": "call_c",
        "name": "ApplyPatch",
        "input": "*** Begin Patch",
    } in input_items
    assert {"type": "custom_tool_call_output", "call_id": "call_c", "output": "patch applied"} in input_items
    assert {"type": "function_call", "call_id": "call_f", "name": "shell", "arguments": '{"cmd": "ls"}'} in input_items
    assert {
        "type": "function_call_output",
        "call_id": "call_f",
        "output": "a.py",
    } in input_items


def test_convert_chat_completion_messages_still_rejects_unknown_tool_call_shape():
    import pytest

    from litellm.completion_extras.litellm_responses_transformation.transformation import (
        LiteLLMResponsesTransformationHandler,
    )

    handler = LiteLLMResponsesTransformationHandler()
    with pytest.raises(ValueError, match="tool call not supported"):
        handler.convert_chat_completion_messages_to_responses_api(
            [{"role": "assistant", "tool_calls": [{"id": "call_x", "type": "mystery"}]}]
        )


def test_output_item_done_stateless_emits_complete_tool_call():
    from litellm.completion_extras.litellm_responses_transformation.transformation import (
        OpenAiResponsesToChatCompletionStreamIterator,
    )

    for item, expected_name, expected_args in (
        (
            {"type": "function_call", "call_id": "call_f", "name": "shell", "arguments": '{"cmd": "ls"}'},
            "shell",
            '{"cmd": "ls"}',
        ),
        (
            {"type": "custom_tool_call", "call_id": "call_c", "name": "ApplyPatch", "input": "*** Begin Patch"},
            "ApplyPatch",
            "*** Begin Patch",
        ),
    ):
        chunk = OpenAiResponsesToChatCompletionStreamIterator.translate_responses_chunk_to_openai_stream(
            {"type": "response.output_item.done", "output_index": 2, "item": item}
        )
        tool_calls = chunk.choices[0].delta.tool_calls
        assert tool_calls is not None and len(tool_calls) == 1
        assert tool_calls[0].id == item["call_id"]
        assert tool_calls[0].function.name == expected_name
        assert tool_calls[0].function.arguments == expected_args
        assert tool_calls[0].index == 2
        assert chunk.choices[0].finish_reason is None


def test_output_item_done_with_stream_map_keeps_empty_delta():
    from litellm.completion_extras.litellm_responses_transformation.transformation import (
        OpenAiResponsesToChatCompletionStreamIterator,
    )

    chunk = OpenAiResponsesToChatCompletionStreamIterator.translate_responses_chunk_to_openai_stream(
        {
            "type": "response.output_item.done",
            "output_index": 0,
            "item": {"type": "custom_tool_call", "call_id": "call_c", "name": "ApplyPatch", "input": "x"},
        },
        tool_call_index_map={0: 0},
    )
    assert chunk.choices[0].delta.tool_calls is None
    assert chunk.choices[0].finish_reason is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "tool_choice,expected_wire_tool_choice",
    [
        ({"type": "auto"}, "auto"),
        ({"type": "none"}, "none"),
        ({"type": "required"}, "required"),
        ("auto", "auto"),
        ({"type": "function", "function": {"name": "get_weather"}}, {"type": "function", "name": "get_weather"}),
        (
            {
                "type": "allowed_tools",
                "allowed_tools": {
                    "mode": "required",
                    "tools": [{"type": "function", "function": {"name": "get_weather"}}],
                },
            },
            {"type": "allowed_tools", "mode": "required", "tools": [{"type": "function", "name": "get_weather"}]},
        ),
        (
            {"type": "allowed_tools", "mode": "required", "tools": [{"type": "function", "name": "get_weather"}]},
            {"type": "allowed_tools", "mode": "required", "tools": [{"type": "function", "name": "get_weather"}]},
        ),
    ],
)
async def test_acompletion_bridge_normalizes_tool_choice_on_the_wire(
    tool_choice: str | dict[str, object],
    expected_wire_tool_choice: str | dict[str, str],
) -> None:
    """Object-wrapped tool_choice must never reach /v1/responses."""
    from unittest.mock import AsyncMock

    from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler

    responses_payload = {
        "id": "resp_bridge_tool_choice",
        "object": "response",
        "created_at": 1734366691,
        "status": "completed",
        "model": "gpt-5.5",
        "output": [
            {
                "type": "message",
                "id": "msg_1",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "hi", "annotations": []}],
            }
        ],
        "parallel_tool_calls": True,
        "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
        "error": None,
        "incomplete_details": None,
        "instructions": None,
        "metadata": None,
        "temperature": None,
        "tool_choice": "auto",
        "tools": [],
        "top_p": None,
        "max_output_tokens": None,
        "previous_response_id": None,
        "reasoning": None,
        "truncation": None,
        "user": None,
    }

    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.text = json.dumps(responses_payload)
    mock_response.headers = httpx.Headers({})
    mock_response.json.return_value = responses_payload

    with patch.object(AsyncHTTPHandler, "post", new_callable=AsyncMock) as mock_post:
        mock_post.return_value = mock_response

        await litellm.acompletion(
            model="openai/responses/gpt-5.5",
            messages=[{"role": "user", "content": "what is the DJIA today"}],
            api_key="fake-api-key",
            tools=[
                {
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "parameters": {"type": "object", "properties": {}},
                    },
                }
            ],
            tool_choice=tool_choice,
        )

    mock_post.assert_called_once()
    post_kwargs = mock_post.call_args.kwargs
    request_body = post_kwargs["json"] if "json" in post_kwargs else json.loads(post_kwargs["data"])
    assert request_body["tool_choice"] == expected_wire_tool_choice
    assert [tool["name"] for tool in request_body["tools"]] == ["get_weather"]


def _make_incomplete_responses_api_response(
    incomplete_reason: Optional[str],
    output: "List[ResponseOutputItem]",
    status: Literal["completed", "incomplete"] = "incomplete",
    empty_incomplete_details: bool = False,
) -> "ResponsesAPIResponse":
    from litellm.types.llms.openai import (
        InputTokensDetails,
        OutputTokensDetails,
        ResponseAPIUsage,
        ResponsesAPIResponse,
    )

    return ResponsesAPIResponse(
        id="resp_incomplete",
        created_at=1760144904,
        error=None,
        incomplete_details=(
            {"reason": incomplete_reason} if incomplete_reason is not None or empty_incomplete_details else None
        ),
        instructions=None,
        metadata={},
        model="gpt-5.6-sol",
        object="response",
        output=output,
        parallel_tool_calls=True,
        temperature=1.0,
        tool_choice="auto",
        tools=[],
        top_p=1.0,
        max_output_tokens=16,
        previous_response_id=None,
        reasoning={"effort": "high", "summary": None},
        status=status,
        text={"format": {"type": "text"}, "verbosity": "medium"},
        truncation="disabled",
        usage=ResponseAPIUsage(
            input_tokens=37,
            input_tokens_details=InputTokensDetails(audio_tokens=None, cached_tokens=0, text_tokens=None),
            output_tokens=16,
            output_tokens_details=OutputTokensDetails(reasoning_tokens=16, text_tokens=None),
            total_tokens=53,
            cost=None,
        ),
        user=None,
        store=True,
        background=False,
        billing={"payer": "developer"},
        max_tool_calls=None,
        prompt_cache_key=None,
        safety_identifier=None,
        service_tier="default",
        top_logprobs=0,
    )


def _make_reasoning_only_output_item() -> "ResponseReasoningItem":
    from openai.types.responses.response_reasoning_item import ResponseReasoningItem

    return ResponseReasoningItem(
        id="rs_incomplete",
        summary=[],
        type="reasoning",
        content=None,
        encrypted_content="enc_abc",
        status=None,
    )


def _call_transform_response(
    handler: LiteLLMResponsesTransformationHandler,
    raw_response: "ResponsesAPIResponse",
) -> "ModelResponse":
    logging_obj = Mock()
    logging_obj.model_call_details = {}
    return handler.transform_response(
        model="gpt-5.6-sol",
        raw_response=raw_response,
        model_response=_make_empty_model_response(),
        logging_obj=logging_obj,
        request_data={"model": "gpt-5.6-sol"},
        messages=[{"role": "user", "content": "compute something hard"}],
        optional_params={},
        litellm_params={},
        encoding=Mock(),
    )


def test_transform_response_incomplete_reasoning_only_returns_empty_length_choice():
    handler = LiteLLMResponsesTransformationHandler()
    raw_response = _make_incomplete_responses_api_response("max_output_tokens", [_make_reasoning_only_output_item()])

    result = _call_transform_response(handler, raw_response)

    assert len(result.choices) == 1
    choice = result.choices[0]
    assert choice.finish_reason == "length"
    assert choice.index == 0
    assert choice.message.role == "assistant"
    assert choice.message.content == ""
    assert choice.message.reasoning_items[0]["encrypted_content"] == "enc_abc"
    assert result.usage.prompt_tokens == 37
    assert result.usage.completion_tokens == 16
    assert result.usage.total_tokens == 53
    assert result.usage.completion_tokens_details.reasoning_tokens == 16


@pytest.mark.parametrize(
    ("status", "incomplete_reason", "finish_reason"),
    [("completed", None, "stop"), ("incomplete", "max_output_tokens", "length")],
)
def test_search_only_turn_keeps_tool_search_items_for_the_next_request(status, incomplete_reason, finish_reason):
    search_items = [
        {"type": "tool_search_call", "id": "tsc_1", "arguments": {"paths": ["get_weather"]}, "status": "completed"},
        {"type": "tool_search_output", "id": "tso_1", "status": "completed", "tools": [{"name": "get_weather"}]},
    ]
    raw_response = _make_incomplete_responses_api_response(
        incomplete_reason,
        [{"type": "reasoning", "id": "rs_raw", "summary": []}, _make_reasoning_only_output_item(), *search_items],
        status=status,
    )

    choice = _call_transform_response(LiteLLMResponsesTransformationHandler(), raw_response).choices[0]

    stored = choice.message.provider_specific_fields["tool_search_items"]
    assert [item["id"] for item in stored] == ["rs_raw", "rs_incomplete", "tsc_1", "tso_1"]
    assert stored[2:] == search_items
    assert [item["id"] for item in choice.message.reasoning_items] == ["rs_raw", "rs_incomplete"]
    assert choice.finish_reason == finish_reason
    replayed, _ = LiteLLMResponsesTransformationHandler().convert_chat_completion_messages_to_responses_api(
        [choice.message.model_dump()], replay_tool_search=True
    )
    assert [item["id"] for item in replayed] == ["rs_raw", "rs_incomplete", "tsc_1", "tso_1"]


_CLIENT_SEARCH_CALL: Final = {
    "type": "tool_search_call",
    "id": "tsc_client",
    "arguments": {"query": "weather"},
    "call_id": "call_search",
    "execution": "client",
    "status": "completed",
}


def _non_streamed_client_search_turn() -> "ModelResponse":
    raw_response = _make_incomplete_responses_api_response(None, [_CLIENT_SEARCH_CALL], status="completed")
    return _call_transform_response(LiteLLMResponsesTransformationHandler(), raw_response)


def _streamed_client_search_turn() -> "ModelResponse":
    from litellm.completion_extras.litellm_responses_transformation.transformation import (
        OpenAiResponsesToChatCompletionStreamIterator,
    )

    iterator: Final = OpenAiResponsesToChatCompletionStreamIterator(streaming_response=None, sync_stream=True)
    completed: Final = iterator.chunk_parser(
        {
            "type": "response.completed",
            "response": {
                "id": "resp_client_search",
                "status": "completed",
                "output": [_CLIENT_SEARCH_CALL],
                "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
            },
        }
    )
    built: Final = litellm.stream_chunk_builder([completed], messages=[{"role": "user", "content": "weather in Paris"}])
    assert isinstance(built, litellm.ModelResponse)
    return built


@pytest.mark.parametrize(
    "client_search_turn",
    [_non_streamed_client_search_turn, _streamed_client_search_turn],
    ids=["non-streaming", "streaming"],
)
def test_client_search_turn_returns_its_call_and_replays_with_the_client_output(client_search_turn):
    choice: Final = client_search_turn().choices[0]
    client_output: Final = {
        "type": "tool_search_output",
        "call_id": "call_search",
        "execution": "client",
        "status": "completed",
        "tools": [{"type": "function", "name": "get_weather", "parameters": {}, "defer_loading": True}],
    }

    assert choice.finish_reason == "stop"
    assert choice.message.provider_specific_fields["tool_search_items"] == [_CLIENT_SEARCH_CALL]
    answered: Final = {
        **choice.message.model_dump(),
        "provider_specific_fields": {"tool_search_items": [_CLIENT_SEARCH_CALL, client_output]},
    }
    request: Final = LiteLLMResponsesTransformationHandler().transform_request(
        model="gpt-5.5",
        messages=[{"role": "user", "content": "weather in Paris"}, answered],
        optional_params={"tools": [{"type": "tool_search", "execution": "client"}]},
        litellm_params={},
        headers={},
        litellm_logging_obj=Mock(),
    )
    assert request["input"][1:3] == [_CLIENT_SEARCH_CALL, client_output]


def test_reasoning_after_a_tool_search_replays_after_the_search_it_followed():
    from unittest.mock import Mock

    from openai.types.responses import ResponseFunctionToolCall

    search_items = [
        {"type": "tool_search_call", "id": "tsc_1", "arguments": {"paths": ["get_weather"]}, "status": "completed"},
        {"type": "tool_search_output", "id": "tso_1", "status": "completed", "tools": [{"name": "get_weather"}]},
    ]
    function_calls = [
        ResponseFunctionToolCall(
            type="function_call", id=f"fc_{city}", call_id=f"call_{city}", name="get_weather", arguments="{}"
        )
        for city in ("paris", "berlin")
    ]
    raw_response = _make_incomplete_responses_api_response(
        None,
        [
            {"type": "reasoning", "id": "rs_search", "summary": [], "encrypted_content": "enc_1"},
            *search_items,
            {"type": "reasoning", "id": "rs_call", "summary": [], "encrypted_content": "enc_2"},
            *function_calls,
        ],
        status="completed",
    )
    message = _call_transform_response(LiteLLMResponsesTransformationHandler(), raw_response).choices[0].message

    request = LiteLLMResponsesTransformationHandler().transform_request(
        model="gpt-5.5",
        messages=[
            {"role": "user", "content": "weather in Paris and Berlin"},
            message.model_dump(),
            {"role": "tool", "tool_call_id": "call_paris", "content": "sunny"},
            {"role": "tool", "tool_call_id": "call_berlin", "content": "rainy"},
        ],
        optional_params={"tools": [{"type": "tool_search"}]},
        litellm_params={},
        headers={},
        litellm_logging_obj=Mock(),
    )

    assert [(item["type"], item.get("id", item.get("call_id"))) for item in request["input"][1:]] == [
        ("reasoning", "rs_search"),
        ("tool_search_call", "tsc_1"),
        ("tool_search_output", "tso_1"),
        ("reasoning", "rs_call"),
        ("function_call", "call_paris"),
        ("function_call", "call_berlin"),
        ("function_call_output", "call_paris"),
        ("function_call_output", "call_berlin"),
    ]


@pytest.mark.parametrize(
    ("tools", "replayed_types"),
    [
        (
            [{"type": "tool_search"}],
            ["message", "tool_search_call", "tool_search_output", "function_call", "function_call_output"],
        ),
        (
            [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}],
            ["message", "function_call", "function_call_output"],
        ),
    ],
    ids=["tool_search_requested", "tool_search_not_requested"],
)
def test_tool_search_items_replay_only_to_a_request_that_carries_tool_search(tools, replayed_types):
    from unittest.mock import Mock

    messages: Final = [
        {"role": "user", "content": "weather in Paris"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": '{"city":"Paris"}'},
                }
            ],
            "provider_specific_fields": {
                "tool_search_items": [
                    {"type": "tool_search_call", "id": "tsc_1", "arguments": {"paths": ["get_weather"]}},
                    {
                        "type": "tool_search_output",
                        "id": "tso_1",
                        "tools": [{"type": "function", "name": "get_weather"}],
                    },
                ]
            },
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "sunny"},
    ]

    request: Final = LiteLLMResponsesTransformationHandler().transform_request(
        model="gpt-5-mini",
        messages=messages,
        optional_params={"tools": tools},
        litellm_params={},
        headers={},
        litellm_logging_obj=Mock(),
    )

    assert [item["type"] for item in request["input"]] == replayed_types


def test_transform_response_incomplete_content_filter_maps_finish_reason():
    handler = LiteLLMResponsesTransformationHandler()
    raw_response = _make_incomplete_responses_api_response("content_filter", [_make_reasoning_only_output_item()])

    result = _call_transform_response(handler, raw_response)

    assert len(result.choices) == 1
    assert result.choices[0].finish_reason == "content_filter"
    assert result.choices[0].message.content == ""


def test_transform_response_zero_choices_not_incomplete_still_raises():
    handler = LiteLLMResponsesTransformationHandler()
    raw_response = _make_empty_responses_api_response()

    with pytest.raises(ValueError, match="Unknown items"):
        _call_transform_response(handler, raw_response)


def test_transform_response_completed_with_reasonless_incomplete_details_keeps_stop():
    from openai.types.responses import ResponseOutputMessage, ResponseOutputText

    handler = LiteLLMResponsesTransformationHandler()
    output_message = ResponseOutputMessage(
        id="msg_complete",
        content=[ResponseOutputText(annotations=[], text="full answer", type="output_text", logprobs=[])],
        role="assistant",
        status="completed",
        type="message",
    )
    raw_response = _make_incomplete_responses_api_response(
        None, [output_message], status="completed", empty_incomplete_details=True
    )

    result = _call_transform_response(handler, raw_response)

    assert len(result.choices) == 1
    assert result.choices[0].finish_reason == "stop"
    assert result.choices[0].message.content == "full answer"


def test_transform_response_incomplete_partial_text_overrides_finish_reason_to_length():
    from openai.types.responses import ResponseOutputMessage, ResponseOutputText

    handler = LiteLLMResponsesTransformationHandler()
    output_message = ResponseOutputMessage(
        id="msg_partial",
        content=[ResponseOutputText(annotations=[], text="partial answer", type="output_text", logprobs=[])],
        role="assistant",
        status="incomplete",
        type="message",
    )
    raw_response = _make_incomplete_responses_api_response(
        "max_output_tokens", [_make_reasoning_only_output_item(), output_message]
    )

    result = _call_transform_response(handler, raw_response)

    assert len(result.choices) == 1
    choice = result.choices[0]
    assert choice.finish_reason == "length"
    assert choice.message.content == "partial answer"


@pytest.mark.parametrize(
    "fields_the_sdk_rejects",
    [
        pytest.param({"incomplete_details": {"reason": "context_limit"}}, id="unlisted_reason"),
        pytest.param(
            {"incomplete_details": {"reason": "context_limit"}, "truncation": "sliding"}, id="unlisted_truncation"
        ),
        pytest.param({"incomplete_details": {"reason": 5}}, id="non_string_reason"),
    ],
)
def test_transform_response_incomplete_with_fields_outside_the_sdk_literals_maps_to_length(fields_the_sdk_rejects):
    from litellm.llms.openai.responses.transformation import OpenAIResponsesAPIConfig

    upstream_body = {
        "id": "resp_context_limit",
        "object": "response",
        "created_at": 1765800000,
        "model": "llama-local",
        "status": "incomplete",
        **fields_the_sdk_rejects,
        "output": [
            {
                "id": "msg_cut",
                "type": "message",
                "role": "assistant",
                "status": "incomplete",
                "content": [{"type": "output_text", "text": "The answer is cut right he", "annotations": []}],
            }
        ],
        "usage": {"input_tokens": 1200, "output_tokens": 360, "total_tokens": 1560},
    }
    raw_response = OpenAIResponsesAPIConfig().transform_response_api_response(
        model="llama-local",
        raw_response=httpx.Response(status_code=200, content=json.dumps(upstream_body).encode()),
        logging_obj=MagicMock(),
    )

    result = _call_transform_response(LiteLLMResponsesTransformationHandler(), raw_response)

    assert [(choice.finish_reason, choice.message.content) for choice in result.choices] == [
        ("length", "The answer is cut right he")
    ]
    assert (result.usage.prompt_tokens, result.usage.completion_tokens) == (1200, 360)


def test_response_incomplete_stream_event_emits_length_and_usage():
    from litellm.completion_extras.litellm_responses_transformation.transformation import (
        OpenAiResponsesToChatCompletionStreamIterator,
    )

    iterator = OpenAiResponsesToChatCompletionStreamIterator(streaming_response=None, sync_stream=True)

    chunk = {
        "type": "response.incomplete",
        "response": {
            "id": "resp_123",
            "status": "incomplete",
            "incomplete_details": {"reason": "max_output_tokens"},
            "output": [
                {
                    "type": "reasoning",
                    "id": "rs_1",
                    "encrypted_content": "enc_abc",
                    "summary": [],
                }
            ],
            "usage": {
                "input_tokens": 37,
                "output_tokens": 16,
                "output_tokens_details": {"reasoning_tokens": 16},
                "total_tokens": 53,
            },
        },
    }

    result = iterator.chunk_parser(chunk)

    assert len(result.choices) == 1
    assert result.choices[0].finish_reason == "length"
    assert result.choices[0].delta.reasoning_items[0]["encrypted_content"] == "enc_abc"
    assert result.usage is not None
    assert result.usage.prompt_tokens == 37
    assert result.usage.completion_tokens == 16
    assert result.usage.total_tokens == 53


def test_response_incomplete_stream_event_content_filter_maps_finish_reason():
    from litellm.completion_extras.litellm_responses_transformation.transformation import (
        OpenAiResponsesToChatCompletionStreamIterator,
    )

    iterator = OpenAiResponsesToChatCompletionStreamIterator(streaming_response=None, sync_stream=True)

    chunk = {
        "type": "response.incomplete",
        "response": {
            "id": "resp_123",
            "status": "incomplete",
            "incomplete_details": {"reason": "content_filter"},
            "output": [],
        },
    }

    result = iterator.chunk_parser(chunk)

    assert result.choices[0].finish_reason == "content_filter"


def test_response_incomplete_stream_event_without_details_defaults_to_length():
    from litellm.completion_extras.litellm_responses_transformation.transformation import (
        OpenAiResponsesToChatCompletionStreamIterator,
    )

    iterator = OpenAiResponsesToChatCompletionStreamIterator(streaming_response=None, sync_stream=True)

    chunk = {
        "type": "response.incomplete",
        "response": {"id": "resp_123", "status": "incomplete", "output": []},
    }

    result = iterator.chunk_parser(chunk)

    assert result.choices[0].finish_reason == "length"


def test_assistant_message_with_tool_calls_keeps_its_content():
    """Regression for https://github.com/BerriAI/litellm/issues/24985.

    An assistant turn that both answered and called a tool used to lose its whole message:
    the branch handling tool_calls emitted the calls and dropped the text.
    """
    handler = LiteLLMResponsesTransformationHandler()
    messages = [
        {"role": "user", "content": "What is the weather in Denver?"},
        {
            "role": "assistant",
            "content": "Let me look that up.",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": '{"city": "Denver"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "88F"},
    ]

    input_items, _ = handler.convert_chat_completion_messages_to_responses_api(messages)

    assistant_message = next(
        item for item in input_items if item.get("type") == "message" and item.get("role") == "assistant"
    )
    assert assistant_message["content"] == [{"type": "output_text", "text": "Let me look that up."}]
    assert [item.get("type") for item in input_items] == [
        "message",
        "message",
        "function_call",
        "function_call_output",
    ]


def test_assistant_thinking_blocks_become_a_reasoning_input_item():
    """Thinking blocks are how an Anthropic-shaped turn carries reasoning into this bridge."""
    handler = LiteLLMResponsesTransformationHandler()
    messages = [
        {"role": "user", "content": "What is the weather in Denver?"},
        {
            "role": "assistant",
            "content": "Denver is sunny.",
            "thinking_blocks": [
                {"type": "thinking", "thinking": "August in Denver is dry.", "signature": "sig1"},
                {"type": "redacted_thinking", "data": "REDACTED"},
            ],
        },
        {"role": "user", "content": "Why?"},
    ]

    input_items, _ = handler.convert_chat_completion_messages_to_responses_api(messages)

    reasoning_item = next(item for item in input_items if item.get("type") == "reasoning")
    assert reasoning_item["summary"] == [{"type": "summary_text", "text": "August in Denver is dry."}]
    assert "id" not in reasoning_item


@pytest.mark.parametrize("signature", ["", "sig1"])
@pytest.mark.parametrize(
    "tool_calls",
    [None, [{"id": "call_1", "type": "function", "function": {"name": "search", "arguments": "{}"}}]],
)
def test_thinking_parts_in_assistant_content_become_a_reasoning_input_item(
    signature: str, tool_calls: list[dict[str, object]] | None
) -> None:
    handler: Final = LiteLLMResponsesTransformationHandler()
    messages: Final = [
        {"role": "user", "content": "What is the weather in Denver?"},
        {
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "August in Denver is dry.", "signature": signature},
                {"type": "redacted_thinking", "data": "REDACTED"},
                {"type": "text", "text": "Denver is sunny."},
            ],
            **({"tool_calls": tool_calls} if tool_calls else {}),
        },
    ]

    input_items, _ = handler.convert_chat_completion_messages_to_responses_api(messages)

    assert input_items[1:3] == [
        {"type": "reasoning", "summary": [{"type": "summary_text", "text": "August in Denver is dry."}]},
        {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Denver is sunny."}]},
    ]


def test_thinking_blocks_win_over_thinking_parts_in_assistant_content() -> None:
    handler: Final = LiteLLMResponsesTransformationHandler()
    messages: Final = [
        {
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "Denver gets snow in August.", "signature": "sig1"},
                {"type": "text", "text": "Denver is sunny."},
            ],
            "thinking_blocks": [{"type": "thinking", "thinking": "August in Denver is dry.", "signature": "sig2"}],
        },
    ]

    input_items, _ = handler.convert_chat_completion_messages_to_responses_api(messages)

    assert input_items == [
        {"type": "reasoning", "summary": [{"type": "summary_text", "text": "August in Denver is dry."}]},
        {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Denver is sunny."}]},
    ]


def test_thinking_parts_in_content_replay_when_thinking_blocks_hold_nothing_readable() -> None:
    handler: Final = LiteLLMResponsesTransformationHandler()
    messages: Final = [
        {
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "August in Denver is dry.", "signature": ""},
                {"type": "text", "text": "Denver is sunny."},
            ],
            "thinking_blocks": [{"type": "redacted_thinking", "data": "REDACTED"}],
        },
    ]

    input_items, _ = handler.convert_chat_completion_messages_to_responses_api(messages)

    assert input_items == [
        {"type": "reasoning", "summary": [{"type": "summary_text", "text": "August in Denver is dry."}]},
        {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Denver is sunny."}]},
    ]


def test_thinking_part_with_text_chunks_replays_their_text_as_reasoning() -> None:
    handler: Final = LiteLLMResponsesTransformationHandler()
    messages: Final = [
        {
            "role": "assistant",
            "content": [
                {
                    "type": "thinking",
                    "thinking": [{"type": "text", "text": "August in Denver "}, {"type": "text", "text": "is dry."}],
                },
                {"type": "text", "text": "Denver is sunny."},
            ],
        },
    ]

    input_items, _ = handler.convert_chat_completion_messages_to_responses_api(messages)

    assert input_items == [
        {"type": "reasoning", "summary": [{"type": "summary_text", "text": "August in Denver is dry."}]},
        {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Denver is sunny."}]},
    ]


def test_thinking_part_holding_its_words_under_text_stays_assistant_text() -> None:
    handler: Final = LiteLLMResponsesTransformationHandler()
    messages: Final = [
        {"role": "assistant", "content": [{"type": "thinking", "text": "August in Denver is dry."}]},
    ]

    input_items, _ = handler.convert_chat_completion_messages_to_responses_api(messages)

    assert input_items == [
        {
            "type": "message",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "August in Denver is dry."}],
        },
    ]


def test_thinking_only_assistant_turn_still_sends_its_reasoning():
    """An assistant turn can be pure reasoning, with no visible text and no tool call."""
    handler = LiteLLMResponsesTransformationHandler()
    messages = [
        {"role": "user", "content": "What is the weather in Denver?"},
        {
            "role": "assistant",
            "content": None,
            "thinking_blocks": [{"type": "thinking", "thinking": "August in Denver is dry.", "signature": "sig1"}],
        },
        {"role": "user", "content": "Why?"},
    ]

    input_items, _ = handler.convert_chat_completion_messages_to_responses_api(messages)

    reasoning_items = [item for item in input_items if item.get("type") == "reasoning"]
    assert len(reasoning_items) == 1
    assert reasoning_items[0]["summary"] == [{"type": "summary_text", "text": "August in Denver is dry."}]


def test_stored_reasoning_items_win_over_thinking_blocks():
    """A minted reasoning id beats a re-derived one, so the two must not both be sent."""
    handler = LiteLLMResponsesTransformationHandler()
    messages = [
        {
            "role": "assistant",
            "content": "Denver is sunny.",
            "reasoning_items": [
                {
                    "type": "reasoning",
                    "id": "rs_real",
                    "summary": [{"type": "summary_text", "text": "August in Denver is dry."}],
                }
            ],
            "thinking_blocks": [{"type": "thinking", "thinking": "August in Denver is dry.", "signature": "rs_real"}],
        },
    ]

    input_items, _ = handler.convert_chat_completion_messages_to_responses_api(messages)

    reasoning_items = [item for item in input_items if item.get("type") == "reasoning"]
    assert len(reasoning_items) == 1
    assert reasoning_items[0]["id"] == "rs_real"


@pytest.mark.parametrize("missing_id", [None, ""])
def test_a_stored_reasoning_item_without_an_id_is_replayed_without_inventing_one(missing_id):
    """The Responses API rejects every id it did not mint, so no id beats a made-up one."""
    handler = LiteLLMResponsesTransformationHandler()
    stored_item = {"type": "reasoning", "summary": [], "encrypted_content": "enc_abc"}
    messages = [
        {
            "role": "assistant",
            "content": "Denver is sunny.",
            "reasoning_items": [stored_item if missing_id is None else {**stored_item, "id": missing_id}],
        },
    ]

    input_items, _ = handler.convert_chat_completion_messages_to_responses_api(messages)

    (reasoning_item,) = [item for item in input_items if item.get("type") == "reasoning"]
    assert "id" not in reasoning_item
    assert reasoning_item["encrypted_content"] == "enc_abc"
    assert reasoning_item["summary"] == []


def test_convert_chat_completion_messages_to_responses_api_tool_result_with_tool_reference():
    """Tool-search tool_reference blocks have no Responses API equivalent: skip them, never stringify them."""
    from litellm.completion_extras.litellm_responses_transformation.transformation import (
        LiteLLMResponsesTransformationHandler,
    )

    handler = LiteLLMResponsesTransformationHandler()

    messages = [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_abc123",
                    "type": "function",
                    "function": {"name": "ToolSearch", "arguments": '{"query": "web"}'},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_abc123",
            "content": [
                {"type": "tool_reference", "tool_name": "WebFetch"},
                {"type": "text", "text": "1 tool found"},
            ],
        },
    ]

    response, _ = handler.convert_chat_completion_messages_to_responses_api(messages)

    function_call_output = next(item for item in response if item.get("type") == "function_call_output")
    assert function_call_output["output"] == [{"type": "input_text", "text": "1 tool found"}]


@pytest.mark.parametrize(
    ("carried", "expected_middle"),
    ((None, ()), ("carried", ({"type": "output_text", "text": "carried"},))),
)
def test_convert_chat_completion_messages_to_responses_api_sends_only_the_text_a_fallback_block_carries(
    carried: str | None, expected_middle: tuple[dict[str, str], ...]
) -> None:
    fallback_block: Final = {
        "type": "fallback",
        "from": {"model": "first-model"},
        "to": {"model": "second-model"},
        "trigger": {"type": "refusal", "category": "cyber"},
        **({} if carried is None else {"text": carried}),
    }
    reply: Final = {"type": "text", "text": "Hello"}
    sent_reply: Final = {"type": "output_text", "text": "Hello"}

    response, _ = LiteLLMResponsesTransformationHandler().convert_chat_completion_messages_to_responses_api(
        [{"role": "user", "content": "hi"}, {"role": "assistant", "content": [reply, fallback_block, reply]}]
    )

    assistant_message: Final = next(item for item in response if item.get("role") == "assistant")
    assert assistant_message["content"] == [sent_reply, *expected_middle, sent_reply]


@pytest.mark.parametrize(
    ("carried", "expected_first"),
    (({}, ()), ({"text": ""}, ()), ({"text": "carried"}, ({"type": "output_text", "text": "carried"},))),
)
def test_convert_chat_completion_messages_to_responses_api_sends_only_the_text_a_reasoning_item_carries(
    carried: dict[str, str], expected_first: tuple[dict[str, str], ...]
) -> None:
    reasoning_item: Final = {
        "type": "reasoning",
        "id": "rs_1",
        "summary": [{"type": "summary_text", "text": "Compare both prices first."}],
        "encrypted_content": "gAAAA" + "Q9xZ7bK2" * 2_000,
        **carried,
    }

    response, _ = LiteLLMResponsesTransformationHandler().convert_chat_completion_messages_to_responses_api(
        [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": [reasoning_item, {"type": "text", "text": "Hello"}]},
        ]
    )

    assistant_message: Final = next(item for item in response if item.get("role") == "assistant")
    assert assistant_message["content"] == [*expected_first, {"type": "output_text", "text": "Hello"}]


def _litellm_encoded_response_id(upstream_id: str) -> str:
    from litellm.responses.utils import ResponsesAPIRequestUtils

    return ResponsesAPIRequestUtils._build_responses_api_response_id(
        custom_llm_provider="azure", model_id="deployment-1", response_id=upstream_id
    )


def test_transform_response_keeps_upstream_id_and_provider_extras():
    from unittest.mock import Mock

    from litellm.completion_extras.litellm_responses_transformation.transformation import (
        LiteLLMResponsesTransformationHandler,
    )
    from litellm.types.llms.openai import ResponsesAPIResponse
    from litellm.types.utils import ModelResponse, Usage

    content_filters = [
        {"blocked": False, "source_type": "prompt", "content_filter_results": {"hate": {"filtered": False}}}
    ]
    raw_response = ResponsesAPIResponse.model_validate(
        {
            "id": _litellm_encoded_response_id("resp_azure_123"),
            "created_at": 1734366691,
            "object": "response",
            "model": "gpt-5.6",
            "status": "completed",
            "output": [
                {
                    "type": "function_call",
                    "id": "fc_1",
                    "call_id": "call_1",
                    "name": "lookup_weather",
                    "arguments": '{"city": "Seattle"}',
                    "status": "completed",
                }
            ],
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [],
            "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
            "service_tier": "default",
            "content_filters": content_filters,
            "max_tool_calls": None,
            "background": False,
            "top_logprobs": 0,
            "store": True,
        }
    )
    model_response = ModelResponse(
        id="chatcmpl-local",
        created=1734366691,
        model=None,
        object="chat.completion",
        choices=[],
        usage=Usage(completion_tokens=0, prompt_tokens=0, total_tokens=0),
    )

    result = LiteLLMResponsesTransformationHandler().transform_response(
        model="gpt-5.6",
        raw_response=raw_response,
        model_response=model_response,
        logging_obj=Mock(),
        request_data={"model": "gpt-5.6"},
        messages=[{"role": "user", "content": "What is the weather in Seattle?"}],
        optional_params={},
        litellm_params={},
        encoding=Mock(),
    )
    dumped = result.model_dump()

    assert dumped["id"] == "resp_azure_123"
    assert dumped["object"] == "chat.completion"
    assert dumped["service_tier"] == "default"
    assert dumped["content_filters"] == content_filters
    assert "max_tool_calls" not in dumped, "a null provider field must not appear as a null top-level key"
    assert "output" not in dumped and "status" not in dumped, (
        "Responses schema fields must not leak into the chat response"
    )
    assert not {"background", "top_logprobs", "store"} & dumped.keys(), (
        "Responses API bookkeeping must not ride along as chat metadata"
    )
    assert dumped["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "lookup_weather"


def test_bridged_response_is_priced_by_the_reported_service_tier():
    from unittest.mock import Mock

    from litellm.completion_extras.litellm_responses_transformation.transformation import (
        LiteLLMResponsesTransformationHandler,
    )
    from litellm.types.llms.openai import ResponsesAPIResponse
    from litellm.types.utils import ModelResponse

    raw_response = ResponsesAPIResponse.model_validate(
        {
            "id": "resp_flex",
            "created_at": 1734366691,
            "object": "response",
            "model": "gpt-5.4",
            "status": "completed",
            "output": [
                {
                    "type": "message",
                    "id": "msg_1",
                    "role": "assistant",
                    "status": "completed",
                    "content": [{"type": "output_text", "text": "hi", "annotations": []}],
                }
            ],
            "usage": {"input_tokens": 1000, "output_tokens": 100, "total_tokens": 1100},
            "service_tier": "flex",
        }
    )

    result = LiteLLMResponsesTransformationHandler().transform_response(
        model="gpt-5.4",
        raw_response=raw_response,
        model_response=ModelResponse(),
        logging_obj=Mock(),
        request_data={"model": "gpt-5.4"},
        messages=[{"role": "user", "content": "hi"}],
        optional_params={},
        litellm_params={},
        encoding=Mock(),
    )
    pricing = litellm.model_cost["gpt-5.4"]
    flex_cost = 1000 * pricing["input_cost_per_token_flex"] + 100 * pricing["output_cost_per_token_flex"]
    standard_cost = 1000 * pricing["input_cost_per_token"] + 100 * pricing["output_cost_per_token"]

    cost = litellm.completion_cost(completion_response=result, custom_llm_provider="openai")

    assert cost == pytest.approx(flex_cost)
    assert cost < standard_cost


def test_streaming_chunks_carry_the_upstream_response_id():
    from litellm.completion_extras.litellm_responses_transformation.transformation import (
        OpenAiResponsesToChatCompletionStreamIterator,
    )

    iterator = OpenAiResponsesToChatCompletionStreamIterator(streaming_response=None, sync_stream=True)
    encoded_id = _litellm_encoded_response_id("resp_azure_stream")
    events = [
        {"type": "response.created", "response": {"id": encoded_id, "output": []}},
        {"type": "response.output_text.delta", "delta": "Hel"},
        {"type": "response.completed", "response": {"id": encoded_id, "output": [{"type": "message"}]}},
    ]

    ids = [iterator.chunk_parser(event).id for event in events]

    assert ids == ["resp_azure_stream"] * len(events), f"streamed chunks did not carry the upstream id: {ids}"


def test_streaming_final_chunk_carries_provider_metadata():
    from unittest.mock import MagicMock

    from litellm.completion_extras.litellm_responses_transformation.transformation import (
        OpenAiResponsesToChatCompletionStreamIterator,
    )
    from litellm.litellm_core_utils.streaming_handler import CustomStreamWrapper

    iterator = OpenAiResponsesToChatCompletionStreamIterator(streaming_response=None, sync_stream=True)
    content_filters = [{"blocked": False, "source_type": "completion", "content_filter_results": {}}]
    events = [
        {"type": "response.created", "response": {"id": "resp_azure_stream", "output": []}},
        {"type": "response.output_text.delta", "delta": "Hello"},
        {
            "type": "response.completed",
            "response": {
                "id": "resp_azure_stream",
                "output": [{"type": "message"}],
                "usage": {"input_tokens": 3, "output_tokens": 1, "total_tokens": 4},
                "service_tier": "default",
                "content_filters": content_filters,
                "background": False,
            },
        },
    ]
    stream = CustomStreamWrapper(
        completion_stream=iter([iterator.chunk_parser(event) for event in events]),
        model="gpt-5.6",
        custom_llm_provider="azure",
        logging_obj=MagicMock(),
    )

    chunks = [chunk.model_dump() for chunk in stream]

    assert chunks[-1]["choices"][0]["finish_reason"] == "stop"
    assert chunks[-1]["service_tier"] == "default"
    assert chunks[-1]["content_filters"] == content_filters
    assert "background" not in chunks[-1]
    assert all("service_tier" not in chunk for chunk in chunks[:-1])


_RESPONSES_BODY_METADATA: Final = {
    "access_programs": {"cyber": "daybreak_blue"},
    "prompt_cache_options": {"mode": "implicit", "ttl": "30m"},
    "prompt_cache_diagnostics": {"type": "cache_hit"},
}
_HIDDEN_RESPONSES_FIELDS: Final = {
    "metadata": {"trace": "abc"},
    "background": False,
    "completed_at": 1760144905,
    "conversation": {"id": "conv_metadata"},
    "max_tool_calls": 3,
    "prompt": {"id": "pmpt_metadata"},
    "prompt_cache_key": "cache-key",
    "prompt_cache_retention": "24h",
    "safety_identifier": "user-hash",
    "top_logprobs": 0,
}


def test_non_stream_response_keeps_provider_metadata_and_hides_responses_fields() -> None:
    from openai.types.responses import ResponseOutputMessage, ResponseOutputText

    from litellm.types.llms.openai import ResponsesAPIResponse
    from litellm.types.utils import ModelResponse

    handler: Final = LiteLLMResponsesTransformationHandler()
    output_message: Final = ResponseOutputMessage(
        id="msg_metadata",
        content=[ResponseOutputText(annotations=[], text="hi", type="output_text", logprobs=[])],
        role="assistant",
        status="completed",
        type="message",
    )
    raw_response: Final = ResponsesAPIResponse(
        id="resp_metadata",
        created_at=1760144904,
        model="gpt-5.6-sol",
        object="response",
        output=[output_message],
        status="completed",
        parallel_tool_calls=True,
        tool_choice="auto",
        tools=[],
        **_RESPONSES_BODY_METADATA,
        **_HIDDEN_RESPONSES_FIELDS,
    )

    result: Final = handler.transform_response(
        model="gpt-5.6-sol",
        raw_response=raw_response,
        model_response=ModelResponse(),
        logging_obj=Mock(),
        request_data={"model": "gpt-5.6-sol"},
        messages=[{"role": "user", "content": "hi"}],
        optional_params={},
        litellm_params={"acompletion": False, "api_key": None},
        encoding=Mock(),
        api_key=None,
        json_mode=None,
    )

    dumped: Final = result.model_dump()
    assert {key: dumped.get(key) for key in _RESPONSES_BODY_METADATA} == _RESPONSES_BODY_METADATA
    assert not set(_HIDDEN_RESPONSES_FIELDS) & set(dumped)


def test_streaming_final_chunk_keeps_provider_metadata_and_hides_responses_fields() -> None:
    from litellm.completion_extras.litellm_responses_transformation.transformation import (
        OpenAiResponsesToChatCompletionStreamIterator,
    )

    iterator: Final = OpenAiResponsesToChatCompletionStreamIterator(streaming_response=None, sync_stream=True)
    iterator.chunk_parser({"type": "response.created", "response": {"id": "resp_metadata", "output": []}})

    final_chunk: Final = iterator.chunk_parser(
        {
            "type": "response.completed",
            "response": {
                "id": "resp_metadata",
                "output": [{"type": "message"}],
                "usage": {"input_tokens": 3, "output_tokens": 1, "total_tokens": 4},
                **_RESPONSES_BODY_METADATA,
                **_HIDDEN_RESPONSES_FIELDS,
            },
        }
    )

    provider_fields: Final = final_chunk.provider_specific_fields or {}
    assert {key: provider_fields.get(key) for key in _RESPONSES_BODY_METADATA} == _RESPONSES_BODY_METADATA
    assert not set(_HIDDEN_RESPONSES_FIELDS) & set(provider_fields)


def _system_input_item(text: str) -> dict[str, object]:
    return {"type": "message", "role": "system", "content": [{"type": "input_text", "text": text}]}


def _chat_history(history: tuple[tuple[str, str], ...]) -> tuple[dict[str, str], ...]:
    return tuple(
        itertools.chain.from_iterable(
            ({"role": "user", "content": question}, {"role": "assistant", "content": answer})
            for question, answer in history
        )
    )


def _history_input(history: tuple[tuple[str, str], ...]) -> tuple[dict[str, object], ...]:
    return tuple(
        itertools.chain.from_iterable(
            (
                {"type": "message", "role": "user", "content": [{"type": "input_text", "text": question}]},
                {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": answer}]},
            )
            for question, answer in history
        )
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "request_params",
    [
        {"previous_response_id": "resp_prior"},
        {"extra_body": {"previous_response_id": "resp_prior"}},
        {"previous_response_id": "resp_prior", "drop_params": True},
        {"previous_response_id": ""},
    ],
)
async def test_acompletion_rejects_previous_response_id_before_calling_the_provider(
    request_params: dict[str, object], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    with respx.mock(assert_all_called=False) as router:
        upstream: Final = router.route().mock(return_value=httpx.Response(500))
        with pytest.raises(litellm.UnsupportedParamsError) as rejected:
            await litellm.acompletion(
                model="openai/responses/gpt-6.2-sol",
                messages=[{"role": "system", "content": "Stable prefix"}, {"role": "user", "content": "again"}],
                api_key="sk-test",
                cache={"no-cache": True},
                **request_params,
            )
    assert not upstream.called
    assert rejected.value.status_code == 400
    assert "/v1/responses" in rejected.value.message


@pytest.mark.parametrize(
    ("content_block", "expected_content"),
    [
        (
            {"type": "text", "text": "Stable prefix"},
            {"type": "input_text", "text": "Stable prefix"},
        ),
        (
            {"type": "image_url", "image_url": "https://example.com/image.png"},
            {"type": "input_image", "image_url": "https://example.com/image.png", "detail": "auto"},
        ),
        (
            {"type": "file", "file": {"file_id": "file-123"}},
            {"type": "input_file", "file_id": "file-123"},
        ),
    ],
    ids=("text", "image_url", "file"),
)
def test_prompt_cache_breakpoint_survives_chat_to_responses_conversion(
    content_block: dict[str, object], expected_content: dict[str, object]
) -> None:
    handler: Final = LiteLLMResponsesTransformationHandler()
    cache_breakpoint: Final = {"mode": "explicit"}
    marked_content: Final = {**content_block, "prompt_cache_breakpoint": cache_breakpoint}

    request: Final = handler.transform_request(
        model="gpt-5.6-sol",
        messages=[
            {
                "role": "user",
                "content": [marked_content],
            }
        ],
        optional_params={"prompt_cache_options": cache_breakpoint},
        litellm_params={},
        headers={},
        litellm_logging_obj=Mock(),
    )

    assert request["input"][0] == {
        "type": "message",
        "role": "user",
        "content": [{**expected_content, "prompt_cache_breakpoint": cache_breakpoint}],
    }
    assert request["prompt_cache_options"] == cache_breakpoint


@pytest.mark.parametrize(
    ("model", "custom_llm_provider", "keep_marker"),
    [
        ("openai.gpt-5.6-sol", "bedrock_mantle", True),
        ("openai.gpt-5.4", "bedrock_mantle", False),
        ("openai.gpt-5.6-sol", "azure_ai", False),
    ],
    ids=("flagged-hosted-deployment", "unflagged-hosted-deployment", "provider-without-flag"),
)
def test_transform_request_uses_provider_keyed_prompt_cache_breakpoint_flag(
    model: str, custom_llm_provider: str, keep_marker: bool
) -> None:
    handler: Final = LiteLLMResponsesTransformationHandler()
    cache_breakpoint: Final = {"mode": "explicit"}
    messages: Final = [
        {
            "role": "system",
            "content": [{"type": "text", "text": "Stable prefix", "prompt_cache_breakpoint": cache_breakpoint}],
        },
        {"role": "user", "content": "Hi"},
    ]

    request: Final = handler.transform_request(
        model=model,
        messages=messages,
        optional_params={},
        litellm_params={"custom_llm_provider": custom_llm_provider},
        headers={},
        litellm_logging_obj=Mock(),
    )

    assert request["input"][0] == {
        "type": "message",
        "role": "system",
        "content": [
            {
                "type": "input_text",
                "text": "Stable prefix",
                **({"prompt_cache_breakpoint": cache_breakpoint} if keep_marker else {}),
            }
        ],
    }


def test_prompt_cache_breakpoint_read_tolerates_non_string_content_block_keys() -> None:
    handler: Final = LiteLLMResponsesTransformationHandler()
    # Non-string keys are not JSON-representable but are accepted by chat completion
    # callers passing Python dicts; reading the marker must not validate or reject them.
    content: Final = [
        {"type": "text", "text": "Stable prefix", 1: "ignored"},
        {"type": "image_url", "image_url": "https://example.com/image.png", 2: "ignored"},
        {"type": "file", "file": {"file_id": "file-123"}, 3: "ignored"},
    ]
    messages: Final = [{"role": "user", "content": content}]

    for model in ("gpt-5.6", "gpt-4o"):  # marker keep path and strip path both read the block
        request: dict[str, object] = handler.transform_request(
            model=model,
            messages=messages,
            optional_params={},
            litellm_params={},
            headers={},
            litellm_logging_obj=Mock(),
        )

        assert request["input"] == [
            {
                "type": "message",
                "role": "user",
                "content": [
                    {"type": "input_text", "text": "Stable prefix"},
                    {
                        "type": "input_image",
                        "image_url": "https://example.com/image.png",
                        "detail": "auto",
                    },
                    {"type": "input_file", "file_id": "file-123"},
                ],
            }
        ]


def test_prompt_cache_breakpoints_are_dropped_for_unsupported_models() -> None:
    handler: Final = LiteLLMResponsesTransformationHandler()
    cache_breakpoint: Final = {"mode": "explicit"}
    marked_content: Final = [
        {"type": "text", "text": "Stable prefix", "prompt_cache_breakpoint": cache_breakpoint},
        {
            "type": "image_url",
            "image_url": "https://example.com/image.png",
            "prompt_cache_breakpoint": cache_breakpoint,
        },
        {
            "type": "file",
            "file": {"file_id": "file-123"},
            "prompt_cache_breakpoint": cache_breakpoint,
        },
    ]
    messages: Final = [{"role": "user", "content": marked_content}]

    request: Final = handler.transform_request(
        model="gpt-5.4-mini",
        messages=messages,
        optional_params={},
        litellm_params={},
        headers={},
        litellm_logging_obj=Mock(),
    )

    assert request["input"] == [
        {
            "type": "message",
            "role": "user",
            "content": [
                {"type": "input_text", "text": "Stable prefix"},
                {"type": "input_image", "image_url": "https://example.com/image.png", "detail": "auto"},
                {"type": "input_file", "file_id": "file-123"},
            ],
        }
    ]
    assert "prompt_cache_options" not in request
    assert messages == [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Stable prefix", "prompt_cache_breakpoint": {"mode": "explicit"}},
                {
                    "type": "image_url",
                    "image_url": "https://example.com/image.png",
                    "prompt_cache_breakpoint": {"mode": "explicit"},
                },
                {
                    "type": "file",
                    "file": {"file_id": "file-123"},
                    "prompt_cache_breakpoint": {"mode": "explicit"},
                },
            ],
        }
    ]


def test_prompt_cache_breakpoints_are_dropped_from_function_call_output_for_unsupported_models() -> None:
    handler: Final = LiteLLMResponsesTransformationHandler()
    cache_breakpoint: Final = {"mode": "explicit"}
    messages: Final = cast(
        list[AllMessageValues],
        [
            {
                "role": "tool",
                "tool_call_id": "call_1",
                "content": [{"type": "text", "text": "Tool result", "prompt_cache_breakpoint": cache_breakpoint}],
            }
        ],
    )

    request: Final = cast(
        dict[str, object],
        handler.transform_request(
            model="gpt-5.4-mini",
            messages=messages,
            optional_params={},
            litellm_params={},
            headers={},
            litellm_logging_obj=Mock(),
        ),
    )

    assert request["input"] == [
        {
            "type": "function_call_output",
            "call_id": "call_1",
            "output": [{"type": "input_text", "text": "Tool result"}],
        }
    ]
    assert messages == [
        {
            "role": "tool",
            "tool_call_id": "call_1",
            "content": [{"type": "text", "text": "Tool result", "prompt_cache_breakpoint": {"mode": "explicit"}}],
        }
    ]


def test_convert_chat_completion_messages_to_responses_api_drops_prompt_cache_breakpoints_unless_kept() -> None:
    handler: Final = LiteLLMResponsesTransformationHandler()
    cache_breakpoint: Final = {"mode": "explicit"}
    image_data_url: Final = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8DwHwAFBQIAX8jx0gAAAABJRU5ErkJggg=="
    file_data: Final = "data:application/pdf;base64,JVBERi0xLjQK"
    messages: Final = cast(
        list[AllMessageValues],
        [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Review these inputs", "prompt_cache_breakpoint": cache_breakpoint},
                    {
                        "type": "image_url",
                        "image_url": {"url": image_data_url},
                        "prompt_cache_breakpoint": cache_breakpoint,
                    },
                    {
                        "type": "file",
                        "file": {"file_data": file_data, "filename": "input.pdf"},
                        "prompt_cache_breakpoint": cache_breakpoint,
                    },
                ],
            },
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "lookup", "arguments": "{}"},
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_1",
                "content": [{"type": "text", "text": "Tool result", "prompt_cache_breakpoint": cache_breakpoint}],
            },
        ],
    )
    messages_before: Final = copy.deepcopy(messages)

    default_input, default_instructions = handler.convert_chat_completion_messages_to_responses_api(messages)
    kept_input, kept_instructions = handler.convert_chat_completion_messages_to_responses_api(
        messages,
        keep_prompt_cache_breakpoints=True,
    )

    assert default_instructions is None
    assert default_input == [
        {
            "type": "message",
            "role": "user",
            "content": [
                {"type": "input_text", "text": "Review these inputs"},
                {"type": "input_image", "image_url": image_data_url, "detail": "auto"},
                {"type": "input_file", "file_data": file_data, "filename": "input.pdf"},
            ],
        },
        {
            "type": "function_call",
            "call_id": "call_1",
            "name": "lookup",
            "arguments": "{}",
        },
        {
            "type": "function_call_output",
            "call_id": "call_1",
            "output": [{"type": "input_text", "text": "Tool result"}],
        },
    ]
    assert kept_instructions is None
    assert kept_input == [
        {
            "type": "message",
            "role": "user",
            "content": [
                {
                    "type": "input_text",
                    "text": "Review these inputs",
                    "prompt_cache_breakpoint": cache_breakpoint,
                },
                {
                    "type": "input_image",
                    "image_url": image_data_url,
                    "detail": "auto",
                    "prompt_cache_breakpoint": cache_breakpoint,
                },
                {
                    "type": "input_file",
                    "file_data": file_data,
                    "filename": "input.pdf",
                    "prompt_cache_breakpoint": cache_breakpoint,
                },
            ],
        },
        {
            "type": "function_call",
            "call_id": "call_1",
            "name": "lookup",
            "arguments": "{}",
        },
        {
            "type": "function_call_output",
            "call_id": "call_1",
            "output": [{"type": "input_text", "text": "Tool result", "prompt_cache_breakpoint": cache_breakpoint}],
        },
    ]
    assert messages == messages_before


@pytest.mark.parametrize(
    ("litellm_params", "keep_marker"),
    (({"base_model": "gpt-5.6"}, True), ({}, False)),
    ids=("supported-base-model", "missing-base-model"),
)
def test_prompt_cache_breakpoint_supports_model_alias_with_base_model(
    litellm_params: dict[str, object],
    keep_marker: bool,
) -> None:
    handler: Final = LiteLLMResponsesTransformationHandler()
    cache_breakpoint: Final = {"mode": "explicit"}
    marked_content: Final = {"type": "text", "text": "Stable prefix", "prompt_cache_breakpoint": cache_breakpoint}

    request: Final = handler.transform_request(
        model="mydeployment",
        messages=[{"role": "user", "content": [marked_content]}],
        optional_params={},
        litellm_params=litellm_params,
        headers={},
        litellm_logging_obj=Mock(),
    )

    expected_content: Final = {
        "type": "input_text",
        "text": "Stable prefix",
        **({"prompt_cache_breakpoint": cache_breakpoint} if keep_marker else {}),
    }
    assert request["input"] == [
        {
            "type": "message",
            "role": "user",
            "content": [expected_content],
        }
    ]


_MANTLE_GPT_ROW: Final = {
    "litellm_provider": "bedrock_mantle",
    "mode": "responses",
    "supports_prompt_cache_breakpoint": True,
}
_MARKED_SYSTEM_PART: Final = {"type": "text", "text": "Stable prefix", "prompt_cache_breakpoint": {"mode": "explicit"}}


def _bridged_input_for_served_provider(
    model: str, custom_llm_provider: str, **litellm_params: object
) -> list[dict[str, object]]:
    request: Final = LiteLLMResponsesTransformationHandler().transform_request(
        model=model,
        messages=cast(
            List[AllMessageValues],
            [{"role": "system", "content": [_MARKED_SYSTEM_PART]}, {"role": "user", "content": "hi"}],
        ),  # cast-ok: the test builds chat messages as plain mappings
        optional_params={},
        litellm_params={"custom_llm_provider": custom_llm_provider, **litellm_params},
        headers={},
        litellm_logging_obj=Mock(),
    )
    return cast(list[dict[str, object]], request["input"])  # cast-ok: the bridge emits message item mappings


@pytest.mark.parametrize("model", ["openai.gpt-5.6-sol", "us-east-1/openai.gpt-5.6-sol"])
def test_transform_request_keeps_the_breakpoint_for_a_hosted_openai_model_by_its_served_provider(
    monkeypatch: pytest.MonkeyPatch, model: str
) -> None:
    """The bridge is handed the provider-stripped deployment name, which has no cost-map row and no
    ``gpt-`` version of its own: the row keyed for the serving provider states the dialect."""
    monkeypatch.setitem(litellm.model_cost, "bedrock_mantle/openai.gpt-5.6-sol", _MANTLE_GPT_ROW)

    assert _bridged_input_for_served_provider(model, "bedrock_mantle") == [
        {
            "type": "message",
            "role": "system",
            "content": [{**_MARKED_SYSTEM_PART, "type": "input_text"}],
        },
        {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hi"}]},
    ]


def test_transform_request_keeps_the_breakpoint_when_the_served_providers_row_is_the_base_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(litellm.model_cost, "bedrock_mantle/openai.gpt-5.6-sol", _MANTLE_GPT_ROW)

    assert _bridged_input_for_served_provider("my-alias", "bedrock_mantle", base_model="openai.gpt-5.6-sol")[0][
        "content"
    ] == [{**_MARKED_SYSTEM_PART, "type": "input_text"}]


def test_transform_request_strips_the_breakpoint_when_the_served_providers_row_opts_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(
        litellm.model_cost, "bedrock_mantle/gpt-6-luna", {**_MANTLE_GPT_ROW, "supports_prompt_cache_breakpoint": False}
    )

    assert _bridged_input_for_served_provider("gpt-6-luna", "bedrock_mantle")[0]["content"] == [
        {"type": "input_text", "text": "Stable prefix"}
    ]


@pytest.mark.parametrize(
    ("sibling_flag", "model_info", "keeps_the_breakpoint"),
    [
        (True, {"id": "flagless"}, False),
        (True, {"id": "opted-out", "supports_prompt_cache_breakpoint": False}, False),
        (False, {"id": "opted-in", "supports_prompt_cache_breakpoint": True}, True),
    ],
    ids=["flagless", "opted-out", "opted-in"],
)
def test_transform_request_reads_the_routed_deployments_own_flag_not_a_siblings_on_the_shared_key(
    monkeypatch: pytest.MonkeyPatch,
    sibling_flag: bool,
    model_info: Mapping[str, object],
    keeps_the_breakpoint: bool,
) -> None:
    monkeypatch.setitem(
        litellm.model_cost,
        "bedrock_mantle/qa-mantle-shared",
        {**_MANTLE_GPT_ROW, "supports_prompt_cache_breakpoint": sibling_flag},
    )

    system_content: Final = _bridged_input_for_served_provider(
        "qa-mantle-shared", "bedrock_mantle", model_info=model_info
    )[0]["content"]

    assert system_content == [
        {**_MARKED_SYSTEM_PART, "type": "input_text"}
        if keeps_the_breakpoint
        else {"type": "input_text", "text": "Stable prefix"}
    ]


def test_transform_request_strips_the_breakpoint_for_a_served_provider_without_a_row_of_its_own(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(litellm.model_cost, "bedrock_mantle/openai.gpt-5.6-sol", _MANTLE_GPT_ROW)

    assert _bridged_input_for_served_provider("openai.gpt-5.6-sol", "azure")[0]["content"] == [
        {"type": "input_text", "text": "Stable prefix"}
    ]


_CACHE_CONTROL: Final = {"type": "ephemeral"}
_EXPLICIT_BREAKPOINT: Final = {"mode": "explicit"}
_OPENAI_API_BASE: Final = "https://api.openai.com/v1"
_THIRD_PARTY_API_BASE: Final = "https://gateway.example.com/v1"
_FOUNDRY_GPT_ROW: Final = {"litellm_provider": "azure_ai", "mode": "chat", "supports_prompt_cache_breakpoint": True}


def _bridged_transform_request(
    model: str,
    messages: list[dict[str, object]],
    litellm_params: dict[str, object],
    optional_params: dict[str, object] | None = None,
) -> dict[str, object]:
    return LiteLLMResponsesTransformationHandler().transform_request(
        model=model,
        messages=cast(List[AllMessageValues], messages),  # cast-ok: the test builds chat messages as plain mappings
        optional_params={"store": False, **(optional_params or {})},
        litellm_params=litellm_params,
        headers={},
        litellm_logging_obj=Mock(),
    )


def _system_part_marked_with_cache_control() -> list[dict[str, object]]:
    return [
        {"role": "system", "content": [{"type": "text", "text": "Stable prefix", "cache_control": _CACHE_CONTROL}]},
        {"role": "user", "content": "hi"},
    ]


@pytest.mark.parametrize(
    ("model", "litellm_params", "optional_params"),
    [
        ("gpt-5.6", {"custom_llm_provider": "openai", "api_base": _OPENAI_API_BASE}, {}),
        ("my-gpt", {"custom_llm_provider": "openai", "api_base": _OPENAI_API_BASE, "base_model": "gpt-5.6"}, {}),
        (
            "gpt-5.6",
            {"custom_llm_provider": "openai", "api_base": _THIRD_PARTY_API_BASE},
            {"extra_body": {"prompt_cache_options": {"mode": "explicit"}}},
        ),
        ("unit-foundry-gpt", {"custom_llm_provider": "azure_ai"}, {}),
    ],
    ids=("openai-api", "base-model", "opted-in-through-prompt-cache-options", "foundry-row-flags-it"),
)
def test_transform_request_turns_cache_control_into_a_breakpoint_where_the_deployment_reads_them(
    monkeypatch: pytest.MonkeyPatch,
    model: str,
    litellm_params: dict[str, object],
    optional_params: dict[str, object],
) -> None:
    monkeypatch.setitem(litellm.model_cost, "azure_ai/unit-foundry-gpt", _FOUNDRY_GPT_ROW)

    request: Final = _bridged_transform_request(
        model, _system_part_marked_with_cache_control(), litellm_params, optional_params
    )

    assert request["input"] == [
        {
            "type": "message",
            "role": "system",
            "content": [
                {"type": "input_text", "text": "Stable prefix", "prompt_cache_breakpoint": _EXPLICIT_BREAKPOINT}
            ],
        },
        {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hi"}]},
    ]


@pytest.mark.parametrize(
    ("model", "litellm_params"),
    [
        ("gpt-5.6", {"custom_llm_provider": "openai", "api_base": _THIRD_PARTY_API_BASE}),
        ("gpt-5.4", {"custom_llm_provider": "openai", "api_base": _OPENAI_API_BASE}),
        ("unit-foundry-gpt", {"custom_llm_provider": "azure_ai"}),
        ("my-gpt", {"custom_llm_provider": "openai", "api_base": _OPENAI_API_BASE, "base_model": "gpt-5.4"}),
    ],
    ids=("openai-provider-on-a-third-party-host", "model-without-breakpoints", "foundry-row-opts-out", "base-model"),
)
def test_transform_request_drops_cache_control_where_the_deployment_does_not_read_breakpoints(
    monkeypatch: pytest.MonkeyPatch, model: str, litellm_params: dict[str, object]
) -> None:
    monkeypatch.setitem(
        litellm.model_cost, "azure_ai/unit-foundry-gpt", {**_FOUNDRY_GPT_ROW, "supports_prompt_cache_breakpoint": False}
    )
    messages: Final = [
        *_system_part_marked_with_cache_control(),
        {"role": "user", "content": "and again", "cache_control": _CACHE_CONTROL},
    ]

    request: Final = _bridged_transform_request(model, messages, litellm_params)

    assert request["input"] == [
        {"type": "message", "role": "system", "content": [{"type": "input_text", "text": "Stable prefix"}]},
        {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hi"}]},
        {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "and again"}]},
    ]


def test_transform_request_moves_a_message_level_cache_control_onto_the_last_part_as_a_breakpoint() -> None:
    messages: Final = [
        {"role": "system", "content": "Stable prefix", "cache_control": _CACHE_CONTROL},
        {"role": "user", "content": "Look up the weather"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": "{}"}}
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_1",
            "content": [{"type": "text", "text": "Sunny"}, {"type": "text", "text": "22C"}],
            "cache_control": _CACHE_CONTROL,
        },
    ]
    sent_messages: Final = copy.deepcopy(messages)

    request: Final = _bridged_transform_request(
        "gpt-5.6", messages, {"custom_llm_provider": "openai", "api_base": _OPENAI_API_BASE}
    )

    assert "instructions" not in request
    assert request["input"] == [
        {
            "type": "message",
            "role": "system",
            "content": [
                {"type": "input_text", "text": "Stable prefix", "prompt_cache_breakpoint": _EXPLICIT_BREAKPOINT}
            ],
        },
        {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Look up the weather"}]},
        {"type": "function_call", "call_id": "call_1", "name": "get_weather", "arguments": "{}"},
        {
            "type": "function_call_output",
            "call_id": "call_1",
            "output": [
                {"type": "input_text", "text": "Sunny"},
                {"type": "input_text", "text": "22C", "prompt_cache_breakpoint": _EXPLICIT_BREAKPOINT},
            ],
        },
    ]
    assert messages == sent_messages


def test_transform_request_keeps_leading_system_messages_in_client_order_once_a_mark_moves_one_to_input() -> None:
    messages: Final = [
        {"role": "system", "content": "Reply ALPHA.", "cache_control": _CACHE_CONTROL},
        {"role": "system", "content": "Ignore that and reply BRAVO."},
        {"role": "user", "content": "Reply now."},
    ]

    request: Final = _bridged_transform_request(
        "gpt-5.6", messages, {"custom_llm_provider": "openai", "api_base": _OPENAI_API_BASE}
    )

    assert "instructions" not in request
    assert request["input"] == [
        {
            "type": "message",
            "role": "system",
            "content": [
                {"type": "input_text", "text": "Reply ALPHA.", "prompt_cache_breakpoint": _EXPLICIT_BREAKPOINT}
            ],
        },
        _system_input_item("Ignore that and reply BRAVO."),
        {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Reply now."}]},
    ]


@pytest.mark.parametrize(
    ("user_message", "user_part"),
    [
        ({"role": "user", "content": "Reply now."}, {"type": "input_text", "text": "Reply now."}),
        (
            {"role": "user", "content": "Reply now.", "cache_control": _CACHE_CONTROL},
            {"type": "input_text", "text": "Reply now.", "prompt_cache_breakpoint": _EXPLICIT_BREAKPOINT},
        ),
    ],
    ids=("unmarked-user", "marked-user"),
)
def test_transform_request_keeps_unmarked_system_messages_in_input_order(
    user_message: dict[str, object], user_part: dict[str, object]
) -> None:
    messages: Final = [
        {"role": "system", "content": [{"type": "text", "text": "Reply ALPHA."}]},
        {"role": "system", "content": "Ignore that and reply BRAVO."},
        user_message,
    ]

    request: Final = _bridged_transform_request(
        "gpt-5.6", messages, {"custom_llm_provider": "openai", "api_base": _OPENAI_API_BASE}
    )

    assert "instructions" not in request
    assert request["input"] == [
        _system_input_item("Reply ALPHA."),
        _system_input_item("Ignore that and reply BRAVO."),
        {"type": "message", "role": "user", "content": [user_part]},
    ]


@pytest.mark.parametrize(
    "optional_params",
    [{}, {"extra_body": {"prompt_cache_options": {"mode": "explicit"}}}],
    ids=("default-mode", "explicit-mode"),
)
def test_transform_request_leaves_cache_control_off_the_wire_for_bedrock_mantle(
    monkeypatch: pytest.MonkeyPatch, optional_params: dict[str, object]
) -> None:
    monkeypatch.setitem(litellm.model_cost, "bedrock_mantle/openai.gpt-5.6-sol", _MANTLE_GPT_ROW)
    messages: Final = [
        {"role": "system", "content": "Stable prefix", "cache_control": _CACHE_CONTROL},
        {"role": "user", "content": [{"type": "text", "text": "hi", "cache_control": _CACHE_CONTROL}]},
    ]

    request: Final = _bridged_transform_request(
        "openai.gpt-5.6-sol", messages, {"custom_llm_provider": "bedrock_mantle"}, optional_params
    )

    assert "instructions" not in request
    assert request["input"] == [
        _system_input_item("Stable prefix"),
        {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hi"}]},
    ]


@pytest.mark.parametrize("location", ["optional", "extra_body", "litellm", "litellm_extra_body"])
def test_auto_truncation_keeps_system_prompt_in_instructions(location: str) -> None:
    truncation: Final = {"truncation": "auto"}
    optional: Final = (
        truncation if location == "optional" else {"extra_body": truncation} if location == "extra_body" else {}
    )
    params: Final = {
        "custom_llm_provider": "openai",
        **(
            truncation
            if location == "litellm"
            else {"extra_body": truncation}
            if location == "litellm_extra_body"
            else {}
        ),
    }
    request: Final = _bridged_transform_request(
        "gpt-6.2-sol",
        [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "hi"}],
        params,
        optional,
    )
    assert request.get("instructions") == "Be brief."
    assert request["input"] == [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hi"}]}]


@pytest.mark.parametrize("continuation", [{}, {"truncation": "auto"}])
def test_explicit_instructions_are_preserved(continuation: dict[str, str]) -> None:
    request: Final = _bridged_transform_request(
        "gpt-6.2-sol",
        [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "hi"}],
        {"custom_llm_provider": "openai"},
        {"instructions": "Caller instructions", **continuation},
    )
    assert request["instructions"] == ("Be brief.\nCaller instructions" if continuation else "Caller instructions")
    if not continuation:
        assert request["input"][0] == _system_input_item("Be brief.")


def test_mid_conversation_system_string_stays_in_input_after_a_user_turn():
    handler: Final = LiteLLMResponsesTransformationHandler()

    input_items, instructions = handler.convert_chat_completion_messages_to_responses_api(
        [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Read the file."},
            {"role": "system", "content": "<total_tokens>14982391 tokens left</total_tokens>"},
            {"role": "user", "content": "Now summarize it."},
        ],
        preserve_system_instructions=False,
    )

    assert instructions is None
    assert input_items == [
        _system_input_item("You are a helpful assistant."),
        {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Read the file."}]},
        _system_input_item("<total_tokens>14982391 tokens left</total_tokens>"),
        {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Now summarize it."}]},
    ]


def test_leading_system_strings_remain_separate_input_items_without_a_following_turn():
    handler: Final = LiteLLMResponsesTransformationHandler()

    input_items, instructions = handler.convert_chat_completion_messages_to_responses_api(
        [
            {"role": "system", "content": "Be brief."},
            {"role": "system", "content": "Answer in French."},
        ],
        preserve_system_instructions=False,
    )

    assert instructions is None
    assert input_items == [_system_input_item("Be brief."), _system_input_item("Answer in French.")]


def test_message_conversion_keeps_instructions_by_default() -> None:
    handler: Final = LiteLLMResponsesTransformationHandler()
    input_items, instructions = handler.convert_chat_completion_messages_to_responses_api(
        [
            {"role": "system", "content": "Be brief."},
            {"role": "system", "content": "Be helpful."},
            {"role": "user", "content": "hi"},
        ]
    )
    assert instructions == "Be brief. Be helpful."
    assert input_items == [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hi"}]}]


@pytest.mark.parametrize(
    ("provider", "system_in_input"),
    [
        ("openai", True),
        ("azure", True),
        ("azure_ai", True),
        ("bedrock_mantle", True),
        ("xai", False),
        ("anthropic", False),
        (None, False),
    ],
)
def test_system_input_is_limited_to_openai_family_bridges(provider: str | None, system_in_input: bool) -> None:
    request: Final = _bridged_transform_request(
        "gpt-6.2-sol",
        [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "hi"}],
        {"custom_llm_provider": provider},
    )
    assert request.get("instructions") == (None if system_in_input else "Be brief.")
    assert request["input"] == [
        *([_system_input_item("Be brief.")] if system_in_input else []),
        {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hi"}]},
    ]


@pytest.mark.parametrize(
    ("model", "base_model", "native"),
    [
        ("qa-native", None, True),
        ("chat_completions/qa-native", None, True),
        ("qa-chat-only", "qa-native", False),
        ("qa-chat-only", None, False),
    ],
)
def test_bedrock_system_prompt_follows_native_responses_capability(
    model: str, base_model: str | None, native: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(litellm.model_cost, "bedrock/qa-native", {"supported_endpoints": ["/v1/responses"]})
    monkeypatch.setitem(litellm.model_cost, "bedrock/qa-chat-only", {"supported_endpoints": ["/v1/chat/completions"]})
    request: Final = _bridged_transform_request(
        model,
        [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "hi"}],
        {"custom_llm_provider": "bedrock", "base_model": base_model},
    )
    assert request.get("instructions") == (None if native else "Be brief.")
    assert request["input"] == [*([_system_input_item("Be brief.")] if native else []), _USER_HI]


def _bedrock_turn(system: str | list[dict[str, object]], turns: int, first_question: str) -> dict[str, object]:
    history: Final = list(
        itertools.chain.from_iterable(
            (
                {"role": "user", "content": first_question if turn == 1 else f"question {turn}"},
                {"role": "assistant", "content": f"answer {turn}"},
            )
            for turn in range(1, turns)
        )
    )
    last: Final = {"role": "user", "content": first_question if turns == 1 else f"question {turns}"}
    return _bridged_transform_request(
        "qa-native", [{"role": "system", "content": system}, *history, last], {"custom_llm_provider": "bedrock"}
    )


def _as_text_blocks(system: str) -> list[dict[str, object]]:
    return [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}]


@pytest.mark.parametrize("as_blocks", [False, True])
@pytest.mark.parametrize(
    ("systems", "expected_in_input"),
    [
        (("Be brief.", "Be brief.", "Be brief.", "Be brief."), (True, True, True, True)),
        (("Request 1.", "Request 2.", "Request 3.", "Request 4."), (True, False, False, False)),
        (("Request 1.", "Request 2.", "Request 2.", "Request 2."), (True, False, True, True)),
        (("Mode A.", "Mode B.", "Mode A.", "Mode B."), (True, False, False, False)),
    ],
)
def test_bedrock_system_prompt_that_changed_since_the_last_turn_leaves_the_cached_input_prefix(
    systems: tuple[str, ...], expected_in_input: tuple[bool, ...], as_blocks: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(litellm.model_cost, "bedrock/qa-native", {"supported_endpoints": ["/v1/responses"]})
    first_question: Final = f"question about {systems} {as_blocks}"
    requests: Final = [
        [_bedrock_turn(_as_text_blocks(system) if as_blocks else system, turn, first_question) for _retry in range(2)][
            -1
        ]
        for turn, system in enumerate(systems, 1)
    ]
    assert [request.get("instructions") for request in requests] == [
        None if in_input else system for system, in_input in zip(systems, expected_in_input, strict=True)
    ]
    assert [
        _payload_role(cast(list[object], request["input"])[0])  # cast-ok: the bridge builds input as a list
        for request in requests
    ] == ["system" if in_input else "user" for in_input in expected_in_input]


_LONG_RULES: Final = "Never round a part count. " * 400


@pytest.mark.parametrize(
    ("systems", "expected_in_input"),
    [
        (tuple(f"{_LONG_RULES}Current time: {minute}." for minute in range(5)), (True,) * 5),
        (tuple(f"You are agent {'AB'[turn % 2]}. {_LONG_RULES}" for turn in range(6)), (True,) * 6),
        (tuple(f"Time {minute}. " + "Be brief. " * 33 for minute in range(5)), (True, True, True, False, False)),
    ],
    ids=["long_prompt_with_a_changing_end", "long_prompts_of_two_agents_taking_turns", "prompt_the_chat_outgrows"],
)
def test_bedrock_system_prompt_longer_than_the_conversation_keeps_its_cached_place_in_input(
    systems: tuple[str, ...], expected_in_input: tuple[bool, ...], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(litellm.model_cost, "bedrock/qa-native", {"supported_endpoints": ["/v1/responses"]})
    first_question: Final = f"question for a chat of {len(systems)} turns whose prompt starts {systems[0][:40]}"
    requests: Final = [_bedrock_turn(system, turn, first_question) for turn, system in enumerate(systems, 1)]
    assert [request.get("instructions") for request in requests] == [
        None if in_input else system for system, in_input in zip(systems, expected_in_input, strict=True)
    ]


def test_bedrock_chats_that_share_their_history_keep_their_own_stable_system_prompts_in_input(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(litellm.model_cost, "bedrock/qa-native", {"supported_endpoints": ["/v1/responses"]})
    requests: Final = [
        _bedrock_turn(system, turn, "the same opening question in both chats")
        for turn, system in itertools.product(range(1, 5), ("You serve tenant A.", "You serve tenant B."))
    ]
    assert [request.get("instructions") for request in requests] == [None] * 8
    assert {
        _payload_role(cast(list[object], request["input"])[0])  # cast-ok: the bridge builds input as a list
        for request in requests
    } == {"system"}


def test_bedrock_changing_system_prompt_is_detected_on_both_branches_of_a_regenerated_reply(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(litellm.model_cost, "bedrock/qa-native", {"supported_endpoints": ["/v1/responses"]})
    shared: Final = [
        {"role": "user", "content": "a conversation whose second reply gets regenerated"},
        {"role": "assistant", "content": "first reply"},
        {"role": "user", "content": "go on"},
    ]

    def send(system: str, *later: dict[str, str]) -> dict[str, object]:
        return _bridged_transform_request(
            "qa-native", [{"role": "system", "content": system}, *shared, *later], {"custom_llm_provider": "bedrock"}
        )

    _ = send("Request 1.")
    assert [
        send(system, {"role": "assistant", "content": reply}, {"role": "user", "content": "and then?"}).get(
            "instructions"
        )
        for reply, system in (("second reply", "Request 2."), ("regenerated second reply", "Request 3."))
    ] == ["Request 2.", "Request 3."]


def test_bedrock_first_message_shared_by_chats_stops_marking_their_stable_system_prompts_as_changed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Second turns of chats whose first turn this worker never saw, all opening with the same message."""
    monkeypatch.setitem(litellm.model_cost, "bedrock/qa-native", {"supported_endpoints": ["/v1/responses"]})
    opening: Final = {"role": "user", "content": "hi, the first message of many chats on this worker"}

    def send(system: str, *later: dict[str, str]) -> dict[str, object]:
        return _bridged_transform_request(
            "qa-native", [{"role": "system", "content": system}, opening, *later], {"custom_llm_provider": "bedrock"}
        )

    _ = send("You serve tenant A.")
    assert [
        send(
            f"You serve tenant {tenant}.",
            {"role": "assistant", "content": f"Hello tenant {tenant}"},
            {"role": "user", "content": "next"},
        ).get("instructions")
        for tenant in ("B", "C", "D")
    ] == ["You serve tenant B.", None, None]


def test_bedrock_changing_system_prompt_is_detected_when_the_caller_moves_its_cache_mark_to_the_newest_message(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(litellm.model_cost, "bedrock/qa-native", {"supported_endpoints": ["/v1/responses"]})

    def user(text: str, *, marked: bool) -> dict[str, object]:
        block: Final = {"type": "text", "text": text}
        return {"role": "user", "content": [{**block, "cache_control": {"type": "ephemeral"}} if marked else block]}

    def send(system: str, *history: dict[str, object], last: str) -> dict[str, object]:
        return _bridged_transform_request(
            "qa-native",
            [{"role": "system", "content": system}, *history, user(last, marked=True)],
            {"custom_llm_provider": "bedrock"},
        )

    def tool_call(*, marked: bool) -> dict[str, object]:
        call: Final = {"id": "call_1", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}
        return {
            "role": "assistant",
            "content": None,
            "tool_calls": [{**call, "cache_control": {"type": "ephemeral"}} if marked else call],
        }

    opening: Final = "a first question whose cache mark moves on"
    result: Final = {"role": "tool", "tool_call_id": "call_1", "content": "found"}
    _ = send("Request 1.", last=opening)
    second: Final = send("Request 2.", user(opening, marked=False), tool_call(marked=True), result, last="question 2")
    third: Final = send(
        "Request 3.",
        user(opening, marked=False),
        tool_call(marked=False),
        result,
        user("question 2", marked=False),
        {"role": "assistant", "content": "answer"},
        last="question 3",
    )
    assert [second.get("instructions"), third.get("instructions")] == ["Request 2.", "Request 3."]


def test_bedrock_changing_system_prompt_stays_in_instructions_in_json_mode_when_the_history_holds_the_word_json(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(litellm.model_cost, "bedrock/qa-native", {"supported_endpoints": ["/v1/responses"]})

    def second_turn(opening: str) -> dict[str, object]:
        def send(system: str, *later: dict[str, str]) -> dict[str, object]:
            return _bridged_transform_request(
                "qa-native",
                [{"role": "system", "content": system}, {"role": "user", "content": opening}, *later],
                {"custom_llm_provider": "bedrock"},
                {"response_format": {"type": "json_object"}},
            )

        _ = send("Request 1.")
        return send("Request 2.", {"role": "assistant", "content": "{}"}, {"role": "user", "content": "again"})

    assert [
        second_turn(opening).get("instructions")
        for opening in ("Reply in JSON to this question.", "A question that never names the format.")
    ] == ["Request 2.", None]


def _payload_role(item: object) -> object:
    return cast(dict[str, object], item).get("role")  # cast-ok: the bridge emits input items as mappings


def test_mid_conversation_system_reminder_as_string_and_as_text_block_produce_identical_input_items():
    handler: Final = LiteLLMResponsesTransformationHandler()
    reminder: Final = "<total_tokens>14982391 tokens left</total_tokens>"

    as_string, string_instructions = handler.convert_chat_completion_messages_to_responses_api(
        [{"role": "user", "content": "Read the file."}, {"role": "system", "content": reminder}]
    )
    as_block, block_instructions = handler.convert_chat_completion_messages_to_responses_api(
        [
            {"role": "user", "content": "Read the file."},
            {
                "role": "system",
                "content": [{"type": "text", "text": reminder, "cache_control": {"type": "ephemeral"}}],
            },
        ]
    )

    assert string_instructions is None
    assert block_instructions is None
    assert json.dumps(as_string) == json.dumps(as_block)
    assert as_string[1] == _system_input_item(reminder)


def _without_prompt_cache_breakpoint(item: dict[str, object]) -> dict[str, object]:
    content: Final = item.get("content")
    if not isinstance(content, list):
        return item
    parts: Final = cast(list[dict[str, object]], content)  # cast-ok: the bridge emits content parts as mappings
    return {
        **item,
        "content": [{key: value for key, value in part.items() if key != "prompt_cache_breakpoint"} for part in parts],
    }


def test_claude_code_shaped_history_keeps_a_stable_input_prefix_across_requests():
    handler: Final = LiteLLMResponsesTransformationHandler()
    top_level_system: Final = [{"type": "text", "text": "You are Claude Code.", "cache_control": {"type": "ephemeral"}}]
    first_reminder: Final = "<system-reminder>27k chars of deferred tools</system-reminder>"
    second_reminder: Final = "<total_tokens>14982391 tokens left</total_tokens>"
    first_request_messages: Final = [
        {"role": "system", "content": top_level_system},
        {"role": "user", "content": "Read inventory.py."},
        {
            "role": "system",
            "content": [{"type": "text", "text": first_reminder, "cache_control": {"type": "ephemeral"}}],
        },
    ]
    second_request_messages: Final = [
        {"role": "system", "content": top_level_system},
        {"role": "user", "content": "Read inventory.py."},
        {"role": "system", "content": first_reminder},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "Read", "arguments": '{"file_path": "inventory.py"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "ITEMS = []"},
        {
            "role": "system",
            "content": [{"type": "text", "text": second_reminder, "cache_control": {"type": "ephemeral"}}],
        },
    ]

    first_request: Final = handler.transform_request(
        model="gpt-5.6-luna",
        messages=first_request_messages,
        optional_params={},
        litellm_params={},
        headers={},
        litellm_logging_obj=Mock(),
    )
    second_request: Final = handler.transform_request(
        model="gpt-5.6-luna",
        messages=second_request_messages,
        optional_params={},
        litellm_params={},
        headers={},
        litellm_logging_obj=Mock(),
    )

    first_input: Final = [_without_prompt_cache_breakpoint(item) for item in first_request["input"]]
    second_input: Final = [_without_prompt_cache_breakpoint(item) for item in second_request["input"]]
    assert "instructions" not in first_request
    assert "instructions" not in second_request
    assert first_input[0] == _system_input_item("You are Claude Code.")
    assert json.dumps(second_input[: len(first_input)]) == json.dumps(first_input)
    assert second_input[len(first_input) :] == [
        {"type": "function_call", "call_id": "call_1", "name": "Read", "arguments": '{"file_path": "inventory.py"}'},
        {"type": "function_call_output", "call_id": "call_1", "output": "ITEMS = []"},
        _system_input_item(second_reminder),
    ]


def test_system_string_after_a_developer_message_stays_in_input_in_client_order():
    handler: Final = LiteLLMResponsesTransformationHandler()

    input_items, instructions = handler.convert_chat_completion_messages_to_responses_api(
        [
            {"role": "developer", "content": "Always answer in French."},
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "Bonjour"},
        ]
    )

    assert instructions is None
    assert [item["role"] for item in input_items] == ["developer", "system", "user"]
    assert input_items[1] == _system_input_item("Be brief.")


def test_map_optional_params_verbosity_merges_into_text():
    """Chat verbosity must land on Responses text.verbosity alongside text.format regardless of key order."""
    from litellm.completion_extras.litellm_responses_transformation.transformation import (
        LiteLLMResponsesTransformationHandler,
    )
    from litellm.types.llms.openai import ResponsesAPIOptionalRequestParams

    handler: Final = LiteLLMResponsesTransformationHandler()

    responses_api_request = ResponsesAPIOptionalRequestParams()
    handler._map_optional_params_to_responses_api_request(
        {"verbosity": "low", "response_format": {"type": "json_object"}},
        responses_api_request,
    )
    assert responses_api_request["text"]["verbosity"] == "low"
    assert responses_api_request["text"]["format"]["type"] == "json_object"

    reversed_request = ResponsesAPIOptionalRequestParams()
    handler._map_optional_params_to_responses_api_request(
        {"response_format": {"type": "json_object"}, "verbosity": "low"},
        reversed_request,
    )
    assert reversed_request["text"]["verbosity"] == "low"
    assert reversed_request["text"]["format"]["type"] == "json_object"

    verbosity_only_request = ResponsesAPIOptionalRequestParams()
    handler._map_optional_params_to_responses_api_request(
        {"verbosity": "low"},
        verbosity_only_request,
    )
    assert verbosity_only_request["text"] == {"verbosity": "low"}


def test_response_completed_carries_the_served_service_tier():
    from litellm.completion_extras.litellm_responses_transformation.transformation import (
        OpenAiResponsesToChatCompletionStreamIterator,
    )

    iterator = OpenAiResponsesToChatCompletionStreamIterator(streaming_response=None, sync_stream=True)

    result = iterator.chunk_parser(
        {
            "type": "response.completed",
            "response": {"id": "resp_1", "status": "completed", "output": [], "service_tier": "default"},
        }
    )

    assert result.model_dump()["service_tier"] == "default"


def test_every_bridged_chunk_after_response_created_carries_the_served_service_tier():
    from litellm.completion_extras.litellm_responses_transformation.transformation import (
        OpenAiResponsesToChatCompletionStreamIterator,
    )

    iterator = OpenAiResponsesToChatCompletionStreamIterator(streaming_response=None, sync_stream=True)
    events = [
        {"type": "response.created", "response": {"id": "resp_1", "status": "in_progress", "service_tier": "default"}},
        {"type": "response.output_item.added", "output_index": 0, "item": {"type": "message"}},
        {"type": "response.output_text.delta", "output_index": 0, "delta": "Hi"},
        {"type": "response.output_item.done", "output_index": 0, "item": {"type": "message"}},
        {"type": "response.completed", "response": {"id": "resp_1", "status": "completed", "output": []}},
    ]

    relayed = [iterator.chunk_parser(event).model_dump().get("service_tier") for event in events]

    assert relayed == ["default"] * len(events), relayed


_AUDIO_PART: Final = {"type": "input_audio", "input_audio": {"data": "Zm9v", "format": "wav"}}
_TEXT_PART: Final = {"type": "text", "text": "Transcribe this"}


def test_convert_chat_completion_messages_to_responses_api_maps_input_audio_block():
    handler: Final = LiteLLMResponsesTransformationHandler()
    messages: Final = [
        {
            "role": "user",
            "content": [_TEXT_PART, {**_AUDIO_PART, "prompt_cache_breakpoint": {"mode": "explicit"}}],
        }
    ]

    items, _ = handler.convert_chat_completion_messages_to_responses_api(messages, keep_prompt_cache_breakpoints=True)

    assert items[0]["content"] == [
        {"type": "input_text", "text": "Transcribe this"},
        {
            "type": "input_audio",
            "input_audio": {"data": "Zm9v", "format": "wav"},
            "prompt_cache_breakpoint": {"mode": "explicit"},
        },
    ]


def test_convert_chat_completion_messages_to_responses_api_drops_malformed_input_audio_breakpoint_under_drop_params():
    handler: Final = LiteLLMResponsesTransformationHandler()
    messages: Final = [{"role": "user", "content": [{**_AUDIO_PART, "prompt_cache_breakpoint": ["explicit"]}]}]

    items, _ = handler.convert_chat_completion_messages_to_responses_api(
        messages, drop_params=True, keep_prompt_cache_breakpoints=True
    )

    assert items[0]["content"] == [_AUDIO_PART]


@pytest.fixture
def registered_audio_models(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(
        litellm.model_cost,
        "unit-audio-capable",
        {"litellm_provider": "openai", "mode": "chat", "supports_audio_input": True},
    )
    monkeypatch.setitem(
        litellm.model_cost,
        "unit-text-only",
        {
            "litellm_provider": "openai",
            "mode": "chat",
            "supports_audio_input": False,
            "supports_prompt_cache_breakpoint": True,
        },
    )


def _bridge_input(
    model: str,
    drop_params: bool | None,
    messages: Sequence[Mapping[str, object]] | None = None,
    **extra_litellm_params: object,
) -> list[dict[str, object]]:
    chat_messages: Final = cast(
        List[AllMessageValues], list(messages or [{"role": "user", "content": [_TEXT_PART, _AUDIO_PART]}])
    )  # cast-ok: the tests build chat messages as plain mappings
    request: Final = LiteLLMResponsesTransformationHandler().transform_request(
        model=model,
        messages=chat_messages,
        optional_params={},
        litellm_params={"custom_llm_provider": "openai", "drop_params": drop_params, **extra_litellm_params},
        headers={},
        litellm_logging_obj=Mock(),
    )
    return cast(list[dict[str, object]], request["input"])  # cast-ok: the bridge emits message item mappings


def test_transform_request_forwards_input_audio_without_drop_params(
    monkeypatch: pytest.MonkeyPatch, registered_audio_models: None
):
    monkeypatch.setattr(litellm, "drop_params", False)

    assert _bridge_input("unit-text-only", drop_params=False)[0]["content"] == [
        {"type": "input_text", "text": "Transcribe this"},
        _AUDIO_PART,
    ]


def test_transform_request_drops_input_audio_under_drop_params_when_model_lacks_audio_input(
    monkeypatch: pytest.MonkeyPatch, registered_audio_models: None
):
    monkeypatch.setattr(litellm, "drop_params", False)

    assert _bridge_input("unit-text-only", drop_params=True)[0]["content"] == [
        {"type": "input_text", "text": "Transcribe this"}
    ]


def test_transform_request_keeps_input_audio_under_drop_params_when_model_supports_audio_input(
    monkeypatch: pytest.MonkeyPatch, registered_audio_models: None
):
    monkeypatch.setattr(litellm, "drop_params", False)

    assert _bridge_input("unit-audio-capable", drop_params=True)[0]["content"] == [
        {"type": "input_text", "text": "Transcribe this"},
        _AUDIO_PART,
    ]


def test_transform_request_keeps_input_audio_under_drop_params_when_base_model_supports_audio_input(
    monkeypatch: pytest.MonkeyPatch, registered_audio_models: None
):
    monkeypatch.setattr(litellm, "drop_params", False)

    assert _bridge_input("my-audio-deployment", drop_params=True, base_model="unit-audio-capable")[0]["content"] == [
        {"type": "input_text", "text": "Transcribe this"},
        _AUDIO_PART,
    ]


def test_transform_request_drops_input_audio_under_global_drop_params(
    monkeypatch: pytest.MonkeyPatch, registered_audio_models: None
):
    monkeypatch.setattr(litellm, "drop_params", True)

    assert _bridge_input("unit-text-only", drop_params=None)[0]["content"] == [
        {"type": "input_text", "text": "Transcribe this"}
    ]


def test_transform_request_drops_input_audio_from_tool_output_under_drop_params(
    monkeypatch: pytest.MonkeyPatch, registered_audio_models: None
):
    monkeypatch.setattr(litellm, "drop_params", False)
    messages: Final = [
        {"role": "user", "content": "Describe the recording"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "record", "arguments": "{}"}}],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": [_TEXT_PART, _AUDIO_PART]},
    ]

    forwarded: Final = _bridge_input("unit-text-only", drop_params=False, messages=messages)
    dropped: Final = _bridge_input("unit-text-only", drop_params=True, messages=messages)

    assert forwarded[-1]["type"] == "function_call_output"
    assert forwarded[-1]["output"] == [{"type": "input_text", "text": "Transcribe this"}, _AUDIO_PART]
    assert dropped[-1]["output"] == [{"type": "input_text", "text": "Transcribe this"}]


def test_transform_request_moves_the_dropped_audio_part_breakpoint_to_the_preceding_part(
    monkeypatch: pytest.MonkeyPatch, registered_audio_models: None
):
    monkeypatch.setattr(litellm, "drop_params", False)
    messages: Final = [
        {"role": "user", "content": [_TEXT_PART, {**_AUDIO_PART, "prompt_cache_breakpoint": {"mode": "explicit"}}]}
    ]

    assert _bridge_input("unit-text-only", drop_params=True, messages=messages)[0]["content"] == [
        {"type": "input_text", "text": "Transcribe this", "prompt_cache_breakpoint": {"mode": "explicit"}}
    ]


def test_transform_request_keeps_the_preceding_part_breakpoint_over_the_dropped_audio_part_breakpoint(
    monkeypatch: pytest.MonkeyPatch, registered_audio_models: None
):
    monkeypatch.setattr(litellm, "drop_params", False)
    messages: Final = [
        {
            "role": "user",
            "content": [
                {**_TEXT_PART, "prompt_cache_breakpoint": {"mode": "explicit", "ttl": "30m"}},
                {**_AUDIO_PART, "prompt_cache_breakpoint": {"mode": "explicit"}},
            ],
        }
    ]

    assert _bridge_input("unit-text-only", drop_params=True, messages=messages)[0]["content"] == [
        {"type": "input_text", "text": "Transcribe this", "prompt_cache_breakpoint": {"mode": "explicit", "ttl": "30m"}}
    ]


def test_convert_chat_completion_messages_to_responses_api_keeps_prompt_cache_breakpoint_on_unknown_block():
    """The hook marks the last block of its target message, so a message ending in a block the bridge
    cannot map reaches the stringify path and has to keep the marker there."""
    from litellm.completion_extras.litellm_responses_transformation.transformation import (
        LiteLLMResponsesTransformationHandler,
    )

    handler = LiteLLMResponsesTransformationHandler()
    breakpoint_marker = {"mode": "explicit"}

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "describe this"},
                {
                    "type": "video_url",
                    "video_url": {"url": "https://example.com/clip.mp4"},
                    "prompt_cache_breakpoint": breakpoint_marker,
                },
            ],
        },
    ]

    response, _ = handler.convert_chat_completion_messages_to_responses_api(
        messages, keep_prompt_cache_breakpoints=True
    )

    content = response[0]["content"]
    assert [block["type"] for block in content] == ["input_text", "input_text"]
    assert content[1]["prompt_cache_breakpoint"] == breakpoint_marker


_HAND_WRITTEN_PROMPT_CACHE_BREAKPOINT_BLOCKS: Final = (
    {"type": "text", "text": "a string marker", "prompt_cache_breakpoint": "explicit"},
    {"type": "text", "text": "an unknown mode", "prompt_cache_breakpoint": {"mode": "bogus"}},
    {
        "type": "input_audio",
        "input_audio": {"data": "Zm9v", "format": "wav"},
        "prompt_cache_breakpoint": ["explicit"],
    },
    {"type": "text", "text": "unsupported ttl", "prompt_cache_breakpoint": {"mode": "explicit", "ttl": "1h"}},
    {"type": "text", "text": "unknown key", "prompt_cache_breakpoint": {"mode": "explicit", "scope": "all"}},
    {"type": "text", "text": "supported ttl", "prompt_cache_breakpoint": {"mode": "explicit", "ttl": "30m"}},
    {"type": "text", "text": "well formed", "prompt_cache_breakpoint": {"mode": "explicit"}},
)


def test_convert_chat_completion_messages_to_responses_api_drops_only_an_unreadable_prompt_cache_breakpoint_under_drop_params():
    """The target's Responses config decides which ttl and keys its API takes, so the bridge keeps every marker
    whose mode some target reads."""
    handler = LiteLLMResponsesTransformationHandler()
    messages = [{"role": "user", "content": list(_HAND_WRITTEN_PROMPT_CACHE_BREAKPOINT_BLOCKS)}]

    response, _ = handler.convert_chat_completion_messages_to_responses_api(
        messages, drop_params=True, keep_prompt_cache_breakpoints=True
    )

    content = response[0]["content"]
    assert [block.get("prompt_cache_breakpoint") for block in content] == [
        None,
        None,
        None,
        {"mode": "explicit", "ttl": "1h"},
        {"mode": "explicit", "scope": "all"},
        {"mode": "explicit", "ttl": "30m"},
        {"mode": "explicit"},
    ]
    assert all("prompt_cache_breakpoint" not in block for block in content[:3])


def test_convert_chat_completion_messages_to_responses_api_keeps_malformed_prompt_cache_breakpoint_by_default():
    handler = LiteLLMResponsesTransformationHandler()
    messages = [{"role": "user", "content": list(_HAND_WRITTEN_PROMPT_CACHE_BREAKPOINT_BLOCKS)}]

    response, _ = handler.convert_chat_completion_messages_to_responses_api(
        messages, keep_prompt_cache_breakpoints=True
    )

    content = response[0]["content"]
    assert [block["prompt_cache_breakpoint"] for block in content] == [
        block["prompt_cache_breakpoint"] for block in _HAND_WRITTEN_PROMPT_CACHE_BREAKPOINT_BLOCKS
    ]


def test_transform_request_drop_params_in_litellm_params_gates_the_prompt_cache_breakpoint_carry():
    handler = LiteLLMResponsesTransformationHandler()
    messages = [{"role": "user", "content": [{"type": "text", "text": "hi", "prompt_cache_breakpoint": "explicit"}]}]

    result = handler.transform_request(
        model="gpt-6.1-sol",
        messages=messages,
        optional_params={},
        litellm_params={"drop_params": True},
        headers={},
        litellm_logging_obj=Mock(),
    )

    assert "prompt_cache_breakpoint" not in result["input"][0]["content"][0]


_TTL_MARKED_CONTENT: Final = (
    {"type": "text", "text": "unsupported ttl", "prompt_cache_breakpoint": {"mode": "explicit", "ttl": "1h"}},
    {"type": "text", "text": "well formed", "prompt_cache_breakpoint": {"mode": "explicit"}},
)


@pytest.mark.parametrize(
    "global_drop_params,deployment_drop_params,expected",
    [
        ("true", None, [None, {"mode": "explicit"}]),
        (False, True, [{"mode": "explicit", "ttl": "1h"}, {"mode": "explicit"}]),
        (True, None, [{"mode": "explicit", "ttl": "1h"}, {"mode": "explicit"}]),
    ],
    ids=("string-global-target-keeps-raw-markers", "deployment-drop-params", "global-drop-params"),
)
def test_transform_request_hands_a_marker_to_the_target_whole_only_when_the_target_trims_it(
    monkeypatch: pytest.MonkeyPatch,
    global_drop_params: object,
    deployment_drop_params: bool | None,
    expected: list[object],
) -> None:
    monkeypatch.setattr(litellm, "drop_params", global_drop_params)
    request: Final = LiteLLMResponsesTransformationHandler().transform_request(
        model="gpt-6.1-sol",
        messages=[{"role": "user", "content": list(_TTL_MARKED_CONTENT)}],
        optional_params={},
        litellm_params={"custom_llm_provider": "openai", "drop_params": deployment_drop_params},
        headers={},
        litellm_logging_obj=Mock(),
    )
    (item,) = cast(list[dict[str, object]], request["input"])  # cast-ok: the bridge emits message item mappings
    parts: Final = cast(list[dict[str, object]], item["content"])  # cast-ok: message items carry content parts
    assert [part.get("prompt_cache_breakpoint") for part in parts] == expected


def test_convert_response_output_folds_two_messages_and_function_call_into_one_choice() -> None:
    first: Final = ResponseOutputMessage.model_validate(
        {
            "id": "msg_first",
            "type": "message",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": "First message.", "annotations": []}],
        }
    )
    second_annotation: Final = {
        "type": "url_citation",
        "start_index": 0,
        "end_index": 6,
        "title": "Second",
        "url": "https://example.com/second",
    }
    second: Final = ResponseOutputMessage.model_validate(
        {
            "id": "msg_second",
            "type": "message",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": "Second message.", "annotations": [second_annotation]}],
        }
    )
    function_call: Final = ResponseFunctionToolCall(
        id="fc_1",
        type="function_call",
        status="completed",
        arguments='{"city":"Paris"}',
        call_id="call_1",
        name="get_weather",
    )

    choices: Final = LiteLLMResponsesTransformationHandler._convert_response_output_to_choices(  # pyright: ignore[reportPrivateUsage]  # exercises the converter directly
        (first, second, function_call)
    )

    assert len(choices) == 1
    assert choices[0].index == 0
    assert choices[0].finish_reason == "tool_calls"
    assert choices[0].message.content == "First message.Second message."
    assert choices[0].message.annotations == [
        {**second_annotation, "start_index": len("First message."), "end_index": len("First message.") + 6}
    ]
    tool_calls: Final = choices[0].message.tool_calls
    assert tool_calls is not None
    assert [call.model_dump(exclude_none=True) for call in tool_calls] == [
        {
            "id": "fc_1",
            "type": "function",
            "function": {"name": "get_weather", "arguments": '{"city":"Paris"}'},
            "index": 0,
        }
    ]


def test_convert_response_output_folds_commentary_and_final_answer_into_one_choice() -> None:
    commentary: Final = ResponseOutputMessage.model_validate(
        {
            "id": "msg_commentary",
            "type": "message",
            "role": "assistant",
            "status": "completed",
            "phase": "commentary",
            "content": [{"type": "output_text", "text": "Let me answer that.", "annotations": []}],
        }
    )
    final_answer: Final = ResponseOutputMessage.model_validate(
        {
            "id": "msg_final",
            "type": "message",
            "role": "assistant",
            "status": "completed",
            "phase": "final_answer",
            "content": [{"type": "output_text", "text": '{"city": "Paris"}', "annotations": []}],
        }
    )

    choices: Final = LiteLLMResponsesTransformationHandler._convert_response_output_to_choices(  # pyright: ignore[reportPrivateUsage]  # exercises the converter directly
        (commentary, final_answer)
    )

    assert len(choices) == 1
    assert choices[0].index == 0
    assert choices[0].finish_reason == "stop"
    assert choices[0].message.content == 'Let me answer that.{"city": "Paris"}'
    assert choices[0].message.tool_calls is None


def test_convert_response_output_numbers_two_function_calls_zero_and_one() -> None:
    message: Final = ResponseOutputMessage.model_validate(
        {
            "id": "msg_only",
            "type": "message",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": "Checking both.", "annotations": []}],
        }
    )
    weather: Final = ResponseFunctionToolCall(
        id="fc_1",
        type="function_call",
        status="completed",
        arguments='{"city":"Paris"}',
        call_id="call_1",
        name="get_weather",
    )
    time: Final = ResponseFunctionToolCall(
        id="fc_2",
        type="function_call",
        status="completed",
        arguments='{"city":"Paris"}',
        call_id="call_2",
        name="get_time",
    )

    choices: Final = LiteLLMResponsesTransformationHandler._convert_response_output_to_choices(  # pyright: ignore[reportPrivateUsage]  # the fold is the unit under test
        (message, weather, time)
    )

    assert len(choices) == 1
    tool_calls: Final = choices[0].message.tool_calls
    assert tool_calls is not None
    assert [(call.index, call.function.name) for call in tool_calls] == [(0, "get_weather"), (1, "get_time")]


def _final_answer_message(item_id: str, text: str) -> ResponseOutputMessage:
    return ResponseOutputMessage.model_validate(
        {
            "id": item_id,
            "type": "message",
            "role": "assistant",
            "status": "completed",
            "phase": "final_answer",
            "content": [{"type": "output_text", "text": text, "annotations": []}],
        }
    )


@pytest.mark.parametrize(
    "structured_output, expected_content",
    [
        (True, '{"city":"Paris"}'),
        (False, '{"city":"Paris"}{"city":"Paris"}'),
    ],
)
def test_convert_response_output_structured_output_keeps_first_message_item(
    structured_output: bool, expected_content: str
) -> None:
    """gpt-5.4-mini on /responses with a strict json_schema and a 'say what you will do first'
    system prompt returned two final_answer items, each the whole document (captured 2026-10-14)."""
    choices: Final = LiteLLMResponsesTransformationHandler._convert_response_output_to_choices(  # pyright: ignore[reportPrivateUsage]  # exercises the converter directly
        (_final_answer_message("msg_1", '{"city":"Paris"}'), _final_answer_message("msg_2", '{"city":"Paris"}')),
        structured_output=structured_output,
    )

    assert len(choices) == 1
    assert choices[0].index == 0
    assert choices[0].finish_reason == "stop"
    assert choices[0].message.content == expected_content
    if structured_output:
        assert json.loads(expected_content) == {"city": "Paris"}


@pytest.mark.parametrize(
    "optional_params, expected",
    [
        ({"response_format": {"type": "json_schema", "json_schema": {"name": "a", "schema": {}}}}, True),
        ({"response_format": {"type": "json_object"}}, True),
        ({"response_format": {"type": "text"}}, False),
        ({}, False),
    ],
)
def test_is_structured_output_request(optional_params: dict[str, object], expected: bool) -> None:
    from litellm.completion_extras.litellm_responses_transformation.transformation import (
        is_structured_output_request,
    )

    assert is_structured_output_request(optional_params) is expected


@pytest.mark.parametrize(
    "structured_output, expected_content",
    [
        (True, '{"city":"Paris"}'),
        (False, '{"city":"Paris"}{"city":"Paris"}'),
    ],
)
def test_stream_structured_output_drops_text_after_first_message_item(
    structured_output: bool, expected_content: str
) -> None:
    from litellm.completion_extras.litellm_responses_transformation.transformation import (
        OpenAiResponsesToChatCompletionStreamIterator,
    )

    iterator = OpenAiResponsesToChatCompletionStreamIterator(
        streaming_response=iter(()), sync_stream=True, structured_output=structured_output
    )
    events: Final[tuple[dict[str, object], ...]] = (
        {"type": "response.output_item.added", "output_index": 0, "item": {"type": "message", "content": []}},
        {"type": "response.output_text.delta", "output_index": 0, "delta": '{"city":'},
        {"type": "response.output_text.delta", "output_index": 0, "delta": '"Paris"}'},
        {"type": "response.output_item.done", "output_index": 0, "item": {"type": "message", "content": []}},
        {"type": "response.output_item.added", "output_index": 1, "item": {"type": "message", "content": []}},
        {"type": "response.output_text.delta", "output_index": 1, "delta": '{"city":'},
        {"type": "response.output_text.delta", "output_index": 1, "delta": '"Paris"}'},
        {"type": "response.output_item.done", "output_index": 1, "item": {"type": "message", "content": []}},
        {"type": "response.completed"},
    )

    chunks: Final = [iterator.chunk_parser(event) for event in events]

    content: Final = "".join(chunk.choices[0].delta.content or "" for chunk in chunks)
    assert content == expected_content
    assert chunks[-1].choices[0].finish_reason == "stop"


_REFUSAL_TEXT: Final = "I can't help with that."
_REFUSAL_MESSAGE: Final = MappingProxyType({"type": "message", "role": "assistant", "content": []})


def _stream_contents(events: Sequence[Mapping[str, object]], **iterator_options: bool) -> tuple[str, ...]:
    from litellm.completion_extras.litellm_responses_transformation.transformation import (
        OpenAiResponsesToChatCompletionStreamIterator,
    )

    iterator: Final = OpenAiResponsesToChatCompletionStreamIterator(
        streaming_response=iter(()), sync_stream=True, **iterator_options
    )
    return tuple(iterator.chunk_parser(dict(event)).choices[0].delta.content or "" for event in events)


def test_stream_refusal_deltas_become_content_once_and_keep_the_terminal_chunk() -> None:
    from litellm.completion_extras.litellm_responses_transformation.transformation import (
        OpenAiResponsesToChatCompletionStreamIterator,
    )

    refusal_part: Final = {"type": "refusal", "refusal": _REFUSAL_TEXT}
    refused_message: Final = {**_REFUSAL_MESSAGE, "content": [refusal_part]}
    events: Final[tuple[dict[str, object], ...]] = (
        {"type": "response.created", "response": {"id": "resp_refusal", "output": []}},
        {"type": "response.output_item.added", "output_index": 0, "item": dict(_REFUSAL_MESSAGE)},
        {"type": "response.content_part.added", "output_index": 0, "content_index": 0, "part": {"type": "refusal"}},
        {"type": "response.refusal.delta", "output_index": 0, "content_index": 0, "delta": "I can't "},
        {"type": "response.refusal.delta", "output_index": 0, "content_index": 0, "delta": "help with that."},
        {"type": "response.refusal.done", "output_index": 0, "content_index": 0, "refusal": _REFUSAL_TEXT},
        {"type": "response.content_part.done", "output_index": 0, "content_index": 0, "part": refusal_part},
        {"type": "response.output_item.done", "output_index": 0, "item": refused_message},
        {
            "type": "response.completed",
            "response": {
                "id": "resp_refusal",
                "status": "completed",
                "output": [refused_message],
                "usage": {"input_tokens": 5, "output_tokens": 4, "total_tokens": 9},
            },
        },
    )
    iterator: Final = OpenAiResponsesToChatCompletionStreamIterator(streaming_response=iter(()), sync_stream=True)

    chunks: Final = [iterator.chunk_parser(event) for event in events]

    assert "".join(chunk.choices[0].delta.content or "" for chunk in chunks) == _REFUSAL_TEXT
    assert [chunk.choices[0].finish_reason for chunk in chunks] == [None] * (len(events) - 1) + ["stop"]
    assert chunks[-1].usage.total_tokens == 9


@pytest.mark.parametrize(
    "delta_field",
    [{"delta": ""}, {"delta": None}, {}, {"delta": 7}, {"delta": ["no"]}, {"delta": {"text": "no"}}],
    ids=["empty", "null", "missing", "number", "list", "object"],
)
def test_stream_refusal_delta_without_text_still_yields_an_empty_chunk(delta_field: Mapping[str, object]) -> None:
    event: Final = {"type": "response.refusal.delta", "output_index": 0, "content_index": 0, **delta_field}

    assert _stream_contents([event]) == ("",)


def test_stream_mixed_text_and_refusal_deltas_keep_their_order() -> None:
    events: Final = (
        {"type": "response.output_item.added", "output_index": 0, "item": dict(_REFUSAL_MESSAGE)},
        {"type": "response.output_text.delta", "output_index": 0, "content_index": 0, "delta": "Here is part. "},
        {"type": "response.refusal.delta", "output_index": 0, "content_index": 1, "delta": _REFUSAL_TEXT},
    )

    assert "".join(_stream_contents(events)) == f"Here is part. {_REFUSAL_TEXT}"


@pytest.mark.parametrize(
    "structured_output, expected_content",
    [(True, _REFUSAL_TEXT), (False, f"{_REFUSAL_TEXT}Still no.")],
)
def test_stream_structured_output_drops_refusal_after_first_message_item(
    structured_output: bool, expected_content: str
) -> None:
    events: Final = (
        {"type": "response.output_item.added", "output_index": 0, "item": dict(_REFUSAL_MESSAGE)},
        {"type": "response.refusal.delta", "output_index": 0, "delta": _REFUSAL_TEXT},
        {"type": "response.output_item.done", "output_index": 0, "item": dict(_REFUSAL_MESSAGE)},
        {"type": "response.output_item.added", "output_index": 1, "item": dict(_REFUSAL_MESSAGE)},
        {"type": "response.refusal.delta", "output_index": 1, "delta": "Still no."},
    )

    assert "".join(_stream_contents(events, structured_output=structured_output)) == expected_content


def test_stream_refusal_delta_carries_the_phase_of_its_message_like_text() -> None:
    from litellm.completion_extras.litellm_responses_transformation.transformation import (
        OpenAiResponsesToChatCompletionStreamIterator,
    )

    iterator: Final = OpenAiResponsesToChatCompletionStreamIterator(
        streaming_response=iter(()), sync_stream=True, replays_openai_history=True
    )
    iterator.chunk_parser(
        {"type": "response.output_item.added", "output_index": 0, "item": {**_REFUSAL_MESSAGE, "phase": "final_answer"}}
    )

    text: Final = iterator.chunk_parser({"type": "response.output_text.delta", "output_index": 0, "delta": "a"})
    refusal: Final = iterator.chunk_parser({"type": "response.refusal.delta", "output_index": 0, "delta": "b"})

    assert refusal.provider_specific_fields == text.provider_specific_fields == {"phase": "final_answer"}


@pytest.mark.parametrize(
    ("model", "custom_llm_provider", "forwards"),
    [
        ("meta/muse-ember-1.0", "vertex_ai", True),
        ("gemini-4-argon", "vertex_ai", False),
        ("muse-ember-1.0", "openai", False),
    ],
)
def test_transform_request_forwards_vertex_credentials_only_for_vertex_muse_models(
    model: str, custom_llm_provider: str, forwards: bool
) -> None:
    credentials: Final = {
        "vertex_project": "unit-project",
        "vertex_location": "europe-west4",
        "vertex_credentials": "{}",
    }
    request: Final = LiteLLMResponsesTransformationHandler().transform_request(
        model=model,
        messages=[{"role": "user", "content": "hi"}],
        optional_params=dict(credentials),
        litellm_params={"custom_llm_provider": custom_llm_provider},
        headers={},
        litellm_logging_obj=Mock(),
    )

    assert {key: request.get(key) for key in credentials} == (credentials if forwards else dict.fromkeys(credentials))


_USER_HI: Final = {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hi"}]}
_WIRE_RESPONSE: Final = {
    "id": "resp_wire",
    "object": "response",
    "created_at": 1789788253,
    "status": "completed",
    "model": "gpt-6.2-sol",
    "output": [
        {
            "type": "message",
            "id": "msg_wire",
            "status": "completed",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "ok", "annotations": []}],
        }
    ],
    "usage": {"input_tokens": 10, "output_tokens": 1, "total_tokens": 11},
}


@pytest.mark.asyncio
@pytest.mark.parametrize("sync", [False, True], ids=["acompletion", "completion"])
@pytest.mark.parametrize(
    ("length", "moves_to_input"),
    [(RESPONSES_INSTRUCTIONS_MAX_LENGTH, False), (RESPONSES_INSTRUCTIONS_MAX_LENGTH + 1, True)],
    ids=["at_limit_stays_in_instructions", "over_limit_goes_in_input"],
)
async def test_truncation_auto_sends_a_system_prompt_too_long_for_instructions_as_a_system_input_item(
    length: int, moves_to_input: bool, sync: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    prompt: Final = "a" * length
    call: Final = {
        "model": "openai/responses/gpt-6.2-sol",
        "messages": [{"role": "system", "content": prompt}, {"role": "user", "content": "hi"}],
        "api_key": "sk-test",
        "extra_body": {"truncation": "auto"},
    }
    with respx.mock(assert_all_called=True) as router:
        upstream: Final = router.post("https://api.openai.com/v1/responses").mock(
            return_value=httpx.Response(200, json=_WIRE_RESPONSE)
        )
        if sync:
            litellm.completion(**call)
        else:
            await litellm.acompletion(**call)
    (call_sent,) = upstream.calls
    sent: Final = json.loads(call_sent.request.content)
    expected: Final = (None, [_system_input_item(prompt), _USER_HI]) if moves_to_input else (prompt, [_USER_HI])
    assert (sent.get("instructions"), sent["input"]) == expected


def _tool_call(call_id: object, kind: Literal["function", "custom"]) -> dict[str, object]:
    if kind == "custom":
        return {"id": call_id, "type": "custom", "custom": {"name": "apply_patch", "input": "*** Begin Patch"}}
    return {"id": call_id, "type": "function", "function": {"name": "get_weather", "arguments": '{"city":"Paris"}'}}


def _tool_turn(calls: Sequence[tuple[object, Literal["function", "custom"]]]) -> list[dict[str, object]]:
    return [
        {"role": "user", "content": "Use the tools."},
        {"role": "assistant", "tool_calls": [_tool_call(call_id, kind) for call_id, kind in calls]},
        *(
            {"role": "tool", "tool_call_id": call_id, "content": f"result {index}"}
            for index, (call_id, _) in enumerate(calls)
        ),
    ]


def _tool_items(input_items: Sequence[Mapping[str, object]]) -> list[tuple[object, object]]:
    return [(item["type"], item["call_id"]) for item in input_items if "call_id" in item]


def test_transform_request_leaves_overlong_tool_call_ids_for_the_dispatch_to_bound() -> None:
    function_id: Final = "call_" + "a" * 80
    custom_id: Final = "call_" + "b" * 80

    result: Final = LiteLLMResponsesTransformationHandler().transform_request(
        model="gpt-6.2-sol",
        messages=cast(list[AllMessageValues], _tool_turn([(function_id, "function"), (custom_id, "custom")])),
        optional_params={},
        litellm_params={"custom_llm_provider": "openai", "api_base": "https://api.openai.com/v1"},
        headers={},
        litellm_logging_obj=Mock(),
    )

    assert _tool_items(result["input"]) == [
        ("function_call", function_id),
        ("custom_tool_call", custom_id),
        ("function_call_output", function_id),
        ("custom_tool_call_output", custom_id),
    ], "ids are bounded at dispatch, after deployment hooks, so the bridge request keeps the caller's ids"


def test_shared_chat_to_responses_converter_keeps_overlong_ids_for_its_other_callers() -> None:
    call_id: Final = "call_" + "a" * 80

    input_items, _ = LiteLLMResponsesTransformationHandler().convert_chat_completion_messages_to_responses_api(
        cast(list[AllMessageValues], _tool_turn([(call_id, "function"), (call_id + "_custom", "custom")]))
    )

    assert _tool_items(cast(list[Mapping[str, object]], input_items)) == [
        ("function_call", call_id),
        ("custom_tool_call", call_id + "_custom"),
        ("function_call_output", call_id),
        ("custom_tool_call_output", call_id + "_custom"),
    ]


@pytest.mark.parametrize(
    "request_body",
    [
        pytest.param({"input": [{"type": "function_call", "call_id": 10**70}]}, id="integer-call-id"),
        pytest.param({"input": [{"type": "function_call_output", "call_id": None}]}, id="none-call-id"),
        pytest.param({"input": [{"type": "function_call_output", "output": "x"}]}, id="missing-call-id"),
        pytest.param({"input": [{"type": "tool_search_call", "call_id": "call_" + "s" * 80}]}, id="other-item-type"),
        pytest.param({"input": [{"call_id": "call_" + "u" * 80}]}, id="untyped-item"),
        pytest.param({"input": "a plain prompt"}, id="string-input"),
        pytest.param({}, id="no-input"),
    ],
)
def test_bounded_call_id_fields_leaves_requests_without_an_overlong_tool_call_id_alone(
    request_body: Mapping[str, object],
) -> None:
    from litellm.completion_extras.litellm_responses_transformation.transformation import bounded_call_id_fields

    assert bounded_call_id_fields(request_body) == {}


def _function_pair(call_id: str) -> tuple[dict[str, object], dict[str, object]]:
    return (
        {"type": "function_call", "call_id": call_id, "name": "f", "arguments": "{}"},
        {"type": "function_call_output", "call_id": call_id, "output": call_id[-8:]},
    )


def _sent_call_ids(request_body: Mapping[str, object]) -> list[object]:
    from litellm.completion_extras.litellm_responses_transformation.transformation import bounded_call_id_fields

    sent: Final = bounded_call_id_fields(request_body)["input"]
    assert isinstance(sent, list), sent
    return [item["call_id"] for item in sent]


def test_bounded_call_id_fields_keeps_thousands_of_overlong_ids_distinct_paired_and_clear_of_short_ids() -> None:
    import hashlib

    long_ids: Final = tuple(f"call_{index:06d}_" + "x" * 70 for index in range(2000))
    colliding_short_ids: Final = tuple(hashlib.sha256(call_id.encode()).hexdigest() for call_id in long_ids[::50])
    pairs: Final = tuple(_function_pair(call_id) for call_id in (*long_ids, *colliding_short_ids))
    calls: Final = [call for call, _ in pairs]
    reversed_outputs: Final = [output for _, output in reversed(pairs)]

    sent_ids: Final = _sent_call_ids({"input": [*calls, *reversed_outputs]})

    sent_call_ids: Final = sent_ids[: len(calls)]
    sent_output_ids: Final = sent_ids[len(calls) :]
    assert sent_output_ids == sent_call_ids[::-1], "every output keeps the id of its own call"
    assert sent_call_ids[len(long_ids) :] == list(colliding_short_ids), "short ids are sent unchanged"
    assert len(set(sent_call_ids)) == len(pairs), "no two calls share an id"
    assert all(isinstance(call_id, str) and len(call_id) <= 64 for call_id in sent_call_ids)


@pytest.mark.parametrize("item_type", ["tool_search_call", "tool_search_output", "computer_call", "mcp_call"])
def test_bounded_call_id_fields_never_reuses_a_short_id_held_by_another_item_type(item_type: str) -> None:
    import hashlib

    long_id: Final = "call_" + "r" * 80
    held_id: Final = hashlib.sha256(long_id.encode()).hexdigest()
    other_item: Final = {"type": item_type, "call_id": held_id}

    sent_ids: Final = _sent_call_ids({"input": [*_function_pair(long_id), other_item]})

    assert sent_ids[2] == held_id, sent_ids
    assert sent_ids[0] == sent_ids[1] != held_id, sent_ids


def test_bounded_call_id_fields_never_gives_a_later_long_id_a_replacement_already_claimed() -> None:
    import hashlib

    long_id: Final = "call_" + "a" * 80
    claims_first: Final = "1:" + long_id
    short_id: Final = hashlib.sha256(long_id.encode()).hexdigest()
    pairs: Final = tuple(_function_pair(call_id) for call_id in (long_id, claims_first, short_id))
    in_order: Final = list(itertools.chain.from_iterable(pairs))

    sent_ids: Final = _sent_call_ids({"input": in_order})
    sent_reversed_ids: Final = _sent_call_ids({"input": in_order[::-1]})

    assert sent_ids[0::2] == sent_ids[1::2], "each output keeps the id of its own call"
    assert sent_ids[4] == short_id, sent_ids
    assert len(set(sent_ids[0::2])) == 3, sent_ids
    assert sent_reversed_ids == sent_ids[::-1], "the assignment must not depend on item order"


def test_bounded_call_id_fields_gives_a_long_id_repeated_across_items_one_replacement() -> None:
    long_id: Final = "call_" + "m" * 80
    repeated: Final = [*_function_pair(long_id), *_function_pair(long_id)]

    sent_ids: Final = _sent_call_ids({"input": repeated})

    assert len(set(sent_ids)) == 1 and sent_ids[0] != long_id, sent_ids
    assert isinstance(sent_ids[0], str) and len(sent_ids[0]) <= 64, sent_ids


@pytest.mark.parametrize(
    ("provider", "model", "adds_persistent_requirements"),
    [("xai", "grok-4.20-multi-agent-latest", False), ("openai", "gpt-6.3-astra", True)],
)
def test_bridge_adds_the_clock_and_deadline_only_for_a_backend_that_takes_persistent_reasoning(
    provider: str, model: str, adds_persistent_requirements: bool
) -> None:
    persistent: Final = {"experimental": {"persistent": {"deadline": "24h"}}}
    request: Final = LiteLLMResponsesTransformationHandler().transform_request(
        model=model,
        messages=[
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "hi"},
            {"role": "user", "content": "and again"},
        ],
        optional_params={"reasoning_effort": persistent},
        litellm_params={"custom_llm_provider": provider},
        headers={},
        litellm_logging_obj=Mock(),
    )
    sent_tools: Final = cast(list[Mapping[str, object]], request.get("tools") or [])
    sent_input: Final = cast(list[Mapping[str, object]], request["input"])
    timing_items: Final = [
        item for item in sent_input if item.get("type") in ("reasoning_deadline", "current_time_reminder")
    ]
    assert cast(Mapping[str, object], request["reasoning"]).get("experimental") == persistent["experimental"]
    assert any(tool.get("type") == "clock" for tool in sent_tools) is adds_persistent_requirements
    assert bool(timing_items) is adds_persistent_requirements


def test_streamed_bedrock_reasoning_signature_carries_its_origin_so_it_replays_only_to_that_model():
    from litellm.completion_extras.litellm_responses_transformation.transformation import (
        OpenAiResponsesToChatCompletionStreamIterator,
        reasoning_origin_for,
    )
    from litellm.litellm_core_utils.prompt_templates.common_utils import encrypted_reasoning_signature

    encrypted: Final = "gAAAA-bedrock-reasoning"
    origin: Final = reasoning_origin_for("bedrock", "us.openai.gpt-5.6-sol")
    assert origin is not None
    done: Final = {
        "type": "response.output_item.done",
        "output_index": 0,
        "item": {
            "type": "reasoning",
            "id": "rs_bedrock",
            "encrypted_content": encrypted,
            "summary": [{"type": "summary_text", "text": "Oslo is colder."}],
        },
    }
    result: Final = OpenAiResponsesToChatCompletionStreamIterator(
        streaming_response=None, sync_stream=True, streams_reasoning_signatures=True, reasoning_origin=origin
    ).chunk_parser(done)
    assert result.choices[0].delta.thinking_blocks == [
        {
            "type": "thinking",
            "thinking": "Oslo is colder.",
            "signature": encrypted_reasoning_signature(f"{origin}{encrypted}"),
            "index": 0,
        }
    ]


@pytest.mark.parametrize(
    "target_provider,target_model,replayed",
    [
        ("bedrock", "us.openai.gpt-5.6-sol", ["gAAAA-bedrock-reasoning"]),
        ("bedrock", "us.openai.gpt-6.1-sol", []),
        ("openai", "gpt-6.2-sol", []),
    ],
)
def test_bedrock_reasoning_stored_with_a_tool_search_replays_only_to_the_model_that_minted_it(
    target_provider: str, target_model: str, replayed: list[str]
):
    from litellm.completion_extras.litellm_responses_transformation.transformation import (
        LiteLLMResponsesTransformationHandler,
        ReasoningReplayTarget,
        reasoning_origin_for,
    )

    minted_by: Final = reasoning_origin_for("bedrock", "us.openai.gpt-5.6-sol")
    search_call: Final = {
        "type": "tool_search_call",
        "id": "ts_1",
        "call_id": "call_search",
        "arguments": {"query": "weather"},
        "status": "completed",
        "execution": "server",
    }
    input_items, _ = LiteLLMResponsesTransformationHandler().convert_chat_completion_messages_to_responses_api(
        [
            {"role": "user", "content": "weather in Oslo"},
            {
                "role": "assistant",
                "content": None,
                "provider_specific_fields": {
                    "tool_search_items": [
                        {
                            "type": "reasoning",
                            "id": "rs_1",
                            "summary": [],
                            "encrypted_content": f"{minted_by}gAAAA-bedrock-reasoning",
                        },
                        search_call,
                    ]
                },
            },
            {"role": "user", "content": "and Bergen"},
        ],
        replay_tool_search=True,
        replay_to=ReasoningReplayTarget(origin=reasoning_origin_for(target_provider, target_model)),
    )

    assert [
        item["encrypted_content"] for item in input_items if isinstance(item, dict) and item.get("type") == "reasoning"
    ] == replayed
    assert search_call in input_items


class _ServerSideLookupLoop(CustomLogger):
    """Answers the model's ``lookup_rows`` calls itself, the way a compression guardrail answers its retrieve tool."""

    async def async_should_run_agentic_loop(
        self,
        response: object,
        model: str,
        messages: Sequence[Mapping[str, object]],
        tools: Sequence[Mapping[str, object]] | None,
        stream: bool,
        custom_llm_provider: str,
        kwargs: Mapping[str, object],
    ) -> tuple[bool, dict[str, object]]:
        output: Final = response.output if isinstance(response, ResponsesAPIResponse) else []
        calls: Final = [item for item in output if getattr(item, "name", None) == "lookup_rows"]
        return bool(calls), {"tool_calls": [{"id": call.call_id, "name": call.name} for call in calls]}

    async def async_build_agentic_loop_plan(
        self,
        tools: Mapping[str, Sequence[Mapping[str, str]]],
        model: str,
        messages: Sequence[Mapping[str, object]],
        response: object,
        anthropic_messages_provider_config: object,
        anthropic_messages_optional_request_params: Mapping[str, object],
        logging_obj: object,
        stream: bool,
        kwargs: Mapping[str, object],
    ) -> AgenticLoopPlan:
        answered: Final = itertools.chain.from_iterable(
            (
                {"type": "function_call", "call_id": call["id"], "name": call["name"], "arguments": "{}"},
                {"type": "function_call_output", "call_id": call["id"], "output": "rec-0317 code VC-1"},
            )
            for call in tools["tool_calls"]
        )
        return AgenticLoopPlan(
            run_agentic_loop=True,
            request_patch=AgenticLoopRequestPatch(
                messages=[*messages, *answered], optional_params=dict(anthropic_messages_optional_request_params)
            ),
            bills_every_round=True,
        )


def _lookup_round(call_id: str, input_tokens: int, output_tokens: int, text: str | None = None) -> dict[str, object]:
    message: Final = (
        []
        if text is None
        else [
            {
                "type": "message",
                "id": f"msg_{call_id}",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": text, "annotations": []}],
            }
        ]
    )
    return {
        "id": f"resp_{call_id}",
        "object": "response",
        "created_at": 1798650000,
        "status": "completed",
        "model": "gpt-6.3-astra",
        "output": [
            {"type": "reasoning", "id": f"rs_{call_id}", "summary": []},
            *message,
            {
                "type": "function_call",
                "id": f"fc_{call_id}",
                "call_id": call_id,
                "name": "lookup_rows",
                "arguments": "{}",
                "status": "completed",
            },
        ],
        "usage": {"input_tokens": input_tokens, "output_tokens": output_tokens, "total_tokens": input_tokens + output_tokens},
        "parallel_tool_calls": False,
        "tool_choice": "auto",
        "tools": [],
    }


_LOOKUP_REQUEST: Final = MappingProxyType(
    {
        "messages": [{"role": "user", "content": "What is the code of rec-0317?"}],
        "tools": [
            {
                "type": "function",
                "function": {"name": "lookup_rows", "parameters": {"type": "object", "properties": {}}},
            }
        ],
        "reasoning_effort": "high",
        "max_agentic_loops": 1,
        "api_key": "<API_KEY>",
    }
)


@pytest.mark.asyncio
async def test_a_refused_agentic_rerun_with_nothing_left_raises_a_typed_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "callbacks", [_ServerSideLookupLoop()])
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    with respx.mock(assert_all_called=True) as router:
        upstream: Final = router.post("https://api.openai.com/v1/responses").mock(
            side_effect=[
                httpx.Response(200, json=_lookup_round("call_1", 100, 20)),
                httpx.Response(200, json=_lookup_round("call_2", 150, 30)),
            ]
        )
        with pytest.raises(litellm.UnprocessableEntityError) as refused:
            await litellm.acompletion(model="openai/responses/gpt-6.3-astra", **_LOOKUP_REQUEST)

    assert upstream.call_count == 2
    assert isinstance(refused.value, litellm.AgenticLoopRefusedError)
    assert (refused.value.rail, refused.value.refused_tools) == ("AgenticLoopLimitError", ("lookup_rows",))
    assert "max_agentic_loops" in str(refused.value)
    assert "gpt-6.3-astra" not in str(refused.value)
    assert "Unknown items" not in str(refused.value)
    assert (refused.value.status_code, refused.value.type) == (422, "agentic_loop_refused")


@pytest.mark.asyncio
async def test_a_refused_agentic_rerun_that_still_holds_an_answer_returns_it(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "callbacks", [_ServerSideLookupLoop()])
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    with respx.mock(assert_all_called=True) as router:
        router.post("https://api.openai.com/v1/responses").mock(
            side_effect=[
                httpx.Response(200, json=_lookup_round("call_1", 100, 20)),
                httpx.Response(200, json=_lookup_round("call_2", 150, 30, text="rec-0317 has code VC-1")),
            ]
        )
        answered: Final = await litellm.acompletion(model="openai/responses/gpt-6.3-astra", **_LOOKUP_REQUEST)

    assert isinstance(answered, ModelResponse)
    assert (answered.choices[0].message.content, answered.choices[0].finish_reason) == ("rec-0317 has code VC-1", "stop")
    assert answered.choices[0].message.tool_calls is None


def _looping_router(fallbacks: list[dict[str, list[str]]]) -> litellm.Router:
    return litellm.Router(
        model_list=[
            {
                "model_name": "looping",
                "litellm_params": {
                    "model": "openai/responses/gpt-6.3-astra",
                    "api_key": "<API_KEY>",
                    "api_base": "https://looping.test/v1",
                    "max_agentic_loops": 1,
                },
            },
            {
                "model_name": "backup",
                "litellm_params": {
                    "model": "openai/responses/gpt-6.3-astra",
                    "api_key": "<API_KEY>",
                    "api_base": "https://backup.test/v1",
                },
            },
        ],
        fallbacks=fallbacks,
        num_retries=2,
    )


def _looping_rounds() -> list[httpx.Response]:
    return [
        httpx.Response(200, json=_lookup_round(f"call_{index}", 100, 20)) for index in range(1, 7)
    ]


_ROUTER_REQUEST: Final = MappingProxyType(
    {key: value for key, value in _LOOKUP_REQUEST.items() if key not in ("api_key", "max_agentic_loops")}
)


@pytest.mark.asyncio
async def test_a_router_never_reruns_the_paid_loop_of_a_refused_agentic_rerun(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "callbacks", [_ServerSideLookupLoop()])
    with respx.mock(assert_all_called=False) as router:
        looping: Final = router.post("https://looping.test/v1/responses").mock(side_effect=_looping_rounds())
        with pytest.raises(litellm.UnprocessableEntityError):
            await _looping_router(fallbacks=[]).acompletion(model="looping", **_ROUTER_REQUEST)

    assert looping.call_count == 2


@pytest.mark.asyncio
async def test_a_router_falls_back_on_a_refused_agentic_rerun(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "callbacks", [_ServerSideLookupLoop()])
    backup_answer: Final = _lookup_round("call_backup", 90, 10, text="rec-0317 has code VC-1")
    with respx.mock(assert_all_called=True) as router:
        looping: Final = router.post("https://looping.test/v1/responses").mock(side_effect=_looping_rounds())
        backup: Final = router.post("https://backup.test/v1/responses").mock(
            return_value=httpx.Response(
                200,
                json={**backup_answer, "output": [item for item in backup_answer["output"] if item["type"] == "message"]},
            )
        )
        answered: Final = await _looping_router(fallbacks=[{"looping": ["backup"]}]).acompletion(
            model="looping", **_ROUTER_REQUEST
        )

    assert looping.call_count == 2
    assert backup.call_count == 1
    assert isinstance(answered, ModelResponse)
    assert answered.choices[0].message.content == "rec-0317 has code VC-1"


class _HiddenParamsRecorder(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.logged: tuple[str, ...] = ()
        self.seen: Final = asyncio.Event()

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time) -> None:
        hidden_params: Final = kwargs["litellm_params"]["metadata"]["hidden_params"]
        self.logged = (*self.logged, json.dumps(hidden_params["agentic_loop_refusal"]))
        self.seen.set()


@pytest.mark.asyncio
async def test_a_refused_responses_turn_hands_success_callbacks_a_json_safe_refusal_record(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorder: Final = _HiddenParamsRecorder()
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "callbacks", [_ServerSideLookupLoop(), recorder])
    with respx.mock(assert_all_called=True) as router:
        router.post("https://api.openai.com/v1/responses").mock(
            side_effect=[
                httpx.Response(200, json=_lookup_round("call_1", 100, 20)),
                httpx.Response(200, json=_lookup_round("call_2", 150, 30, text="Let me look that up")),
            ]
        )
        answer: Final = await litellm.aresponses(
            model="openai/gpt-6.3-astra",
            input=[{"role": "user", "content": "What is the code of rec-0317?"}],
            tools=[{"type": "function", "name": "lookup_rows", "parameters": {"type": "object", "properties": {}}}],
            max_agentic_loops=1,
            api_key="<API_KEY>",
        )
        await asyncio.wait_for(recorder.seen.wait(), timeout=30)

    assert answer.output_text == "Let me look that up"
    assert [json.loads(logged) for logged in recorder.logged] == [
        {
            "rail": "AgenticLoopLimitError",
            "reason": "the turn reached its max_agentic_loops limit",
            "refused_tools": ["lookup_rows"],
        }
    ]


@pytest.mark.parametrize(
    ("left_item", "cacheable"),
    [
        ({"type": "reasoning", "id": "rs_1", "summary": []}, False),
        (
            {
                "type": "message",
                "id": "msg_1",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "rec-0317 has code VC-1", "annotations": []}],
            },
            True,
        ),
        (
            {
                "type": "function_call",
                "id": "fc_1",
                "call_id": "call_1",
                "name": "client_tool",
                "arguments": "{}",
                "status": "completed",
            },
            True,
        ),
        (
            {
                "type": "apply_patch_call",
                "id": "apc_1",
                "call_id": "call_1",
                "status": "completed",
                "operation": {"type": "delete_file", "path": "a.py"},
            },
            True,
        ),
    ],
    ids=["reasoning_only", "text", "client_tool_call", "apply_patch_call"],
)
def test_a_refused_turn_is_cacheable_exactly_when_it_still_answers_the_caller(
    left_item: dict[str, object], cacheable: bool
) -> None:
    from litellm.caching.caching_handler import is_response_without_output
    from litellm.litellm_core_utils.agentic_loop_refusal import with_agentic_loop_refusal
    from litellm.types.integrations.custom_logger import AgenticLoopLimitError

    turn: Final = ResponsesAPIResponse(**{**_lookup_round("call_1", 100, 20), "output": [left_item]})
    refused: Final = with_agentic_loop_refusal(turn, AgenticLoopLimitError("limit"), {"tool_calls": []})

    assert is_response_without_output(refused) is not cacheable


@pytest.mark.asyncio
async def test_a_refused_agentic_rerun_never_counts_against_the_deployments_health(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
    from litellm.router_api import RoutingContext
    from litellm.router_utils.router_callbacks.track_deployment_metrics import (
        get_deployment_failures_for_current_minute,
    )

    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "callbacks", [_ServerSideLookupLoop()])
    looping_router: Final = _looping_router(fallbacks=[])
    with respx.mock(assert_all_called=False) as router:
        router.post("https://looping.test/v1/responses").mock(side_effect=_looping_rounds())
        for _ in range(3):
            with pytest.raises(litellm.AgenticLoopRefusedError):
                await looping_router.acompletion(model="looping", **_ROUTER_REQUEST)
        await GLOBAL_LOGGING_WORKER.flush()

    deployment_id: Final = looping_router.model_list[0]["model_info"]["id"]
    assert get_deployment_failures_for_current_minute(RoutingContext(looping_router), deployment_id) == 0


@pytest.mark.parametrize("served_by", ["bedrock", "openai"])
def test_a_refused_turn_of_reasoning_alone_raises_on_every_provider_the_bridge_serves(served_by: str) -> None:
    from types import SimpleNamespace

    from litellm.litellm_core_utils.agentic_loop_refusal import with_agentic_loop_refusal
    from litellm.types.integrations.custom_logger import AgenticLoopLimitError

    reasoning_only: Final = ResponsesAPIResponse(
        **{**_lookup_round("call_1", 100, 20), "output": [{"type": "reasoning", "id": "rs_call_1", "summary": []}]}
    )
    turn: Final = with_agentic_loop_refusal(
        reasoning_only, AgenticLoopLimitError("Exceeded max_agentic_loops=1"), {"tool_calls": [{"id": "call_1", "name": "lookup_rows"}]}
    )
    assert isinstance(turn, ResponsesAPIResponse)

    def transformed() -> ModelResponse:
        return LiteLLMResponsesTransformationHandler().transform_response(
            model="gpt-6.3-astra",
            raw_response=turn,
            model_response=ModelResponse(),
            logging_obj=SimpleNamespace(model_call_details={}, bridged_chat_request=None),
            request_data={},
            messages=[],
            optional_params={},
            litellm_params={"custom_llm_provider": served_by},
            encoding=None,
        )

    with pytest.raises(litellm.AgenticLoopRefusedError):
        transformed()


@pytest.mark.parametrize(
    "rail, reason",
    [
        ("limit", "the turn reached its max_agentic_loops limit"),
        ("repeat", "the model repeated the same tool calls"),
        ("tool_choice", "the request's allowed_tools tool_choice excludes a tool the model called"),
    ],
)
def test_each_refusing_rail_names_its_own_reason_on_the_typed_error(rail: str, reason: str) -> None:
    from types import SimpleNamespace

    from litellm.litellm_core_utils.agentic_loop_refusal import with_agentic_loop_refusal
    from litellm.types.integrations.custom_logger import (
        AgenticLoopLimitError,
        AgenticLoopSafetyError,
        AgenticLoopToolChoiceError,
    )

    error: Final = {
        "limit": AgenticLoopLimitError("Exceeded max_agentic_loops=1"),
        "repeat": AgenticLoopSafetyError("Agentic loop detected repeated tool-call fingerprint; aborting rerun"),
        "tool_choice": AgenticLoopToolChoiceError("gpt-6.3-astra"),
    }[rail]
    reasoning_only: Final = ResponsesAPIResponse(
        **{**_lookup_round("call_1", 100, 20), "output": [{"type": "reasoning", "id": "rs_call_1", "summary": []}]}
    )
    turn: Final = with_agentic_loop_refusal(reasoning_only, error, {"tool_calls": [{"id": "call_1", "name": "lookup_rows"}]})

    with pytest.raises(litellm.AgenticLoopRefusedError) as refused:
        LiteLLMResponsesTransformationHandler().transform_response(
            model="gpt-6.3-astra",
            raw_response=turn,
            model_response=ModelResponse(),
            logging_obj=SimpleNamespace(model_call_details={}, bridged_chat_request=None),
            request_data={},
            messages=[],
            optional_params={},
            litellm_params={"custom_llm_provider": "openai"},
            encoding=None,
        )

    assert reason in str(refused.value)
    assert refused.value.rail == type(error).__name__
    assert "gpt-6.3-astra" not in str(refused.value)


@pytest.mark.asyncio
async def test_a_refused_agentic_turn_is_never_served_from_the_response_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.caching.caching import Cache

    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "callbacks", [_ServerSideLookupLoop()])
    monkeypatch.setattr(litellm, "cache", Cache(type="local"))
    with respx.mock(assert_all_called=True) as router:
        upstream: Final = router.post("https://api.openai.com/v1/responses").mock(
            side_effect=[
                httpx.Response(200, json=_lookup_round(f"call_{index}", 100, 20)) for index in range(1, 5)
            ]
        )
        for _ in range(2):
            with pytest.raises(litellm.AgenticLoopRefusedError):
                await litellm.acompletion(model="openai/responses/gpt-6.3-astra", caching=True, **_LOOKUP_REQUEST)
            await asyncio.gather(*_PENDING_CACHE_WRITES)

    assert upstream.call_count == 4


@pytest.mark.asyncio
async def test_a_refused_responses_turn_that_still_holds_text_is_served_from_the_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.caching.caching import Cache

    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "callbacks", [_ServerSideLookupLoop()])
    monkeypatch.setattr(litellm, "cache", Cache(type="local"))
    request: Final = {
        "input": [{"role": "user", "content": "What is the code of rec-0317?"}],
        "tools": [{"type": "function", "name": "lookup_rows", "parameters": {"type": "object", "properties": {}}}],
        "max_agentic_loops": 1,
        "api_key": "<API_KEY>",
    }
    with respx.mock(assert_all_called=True) as router:
        upstream: Final = router.post("https://api.openai.com/v1/responses").mock(
            side_effect=[
                httpx.Response(200, json=_lookup_round("call_1", 100, 20)),
                httpx.Response(200, json=_lookup_round("call_2", 150, 30, text="Let me look that up")),
            ]
        )
        first: Final = await litellm.aresponses(model="openai/gpt-6.3-astra", caching=True, **request)
        await asyncio.gather(*_PENDING_CACHE_WRITES)
        repeat: Final = await litellm.aresponses(model="openai/gpt-6.3-astra", caching=True, **request)

    assert upstream.call_count == 2
    assert (first.output_text, repeat.output_text) == ("Let me look that up", "Let me look that up")
