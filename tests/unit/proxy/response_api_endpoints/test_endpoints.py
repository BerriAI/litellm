"""
Test for response_api_endpoints/endpoints.py
"""

import asyncio
import contextlib
import contextvars
import dataclasses
import datetime
import functools
import json
import re
import unittest
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from types import MappingProxyType
from typing import Any, Final, Literal, cast
from unittest.mock import AsyncMock, MagicMock, patch

from tests._support.rust_parallel_request_limiter import RustParallelRequestLimiter
from tests.unit.proxy.router_entry_point_stubs import route_entry_points_to_stubs

import httpx
import pytest
import respx
from fastapi import HTTPException
from fastapi.testclient import TestClient
from httpx import Response
from starlette.datastructures import URL
from starlette.testclient import WebSocketTestSession

import litellm
from litellm.caching.base_cache import BaseCache
from litellm.caching.caching import DualCache
from litellm.constants import EMPTY_MAPPING
from litellm.cost.shared.guardrail_cost import proxy_recorded
from litellm.integrations.custom_guardrail import CustomGuardrail
from litellm.integrations.custom_logger import CustomLogger
from litellm.llms.vertex_ai.gemini.web_search_calls import gemini_web_search_calls
from litellm.proxy._types import (
    LiteLLM_TeamMembership,
    LiteLLM_TeamTableCachedObj,
    ProxyException,
    UserAPIKeyAuth,
)
from litellm.proxy.common_utils.proxy_rate_limit_error import ProxyRateLimitError
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from litellm.proxy.hooks import PROXY_HOOKS
from litellm.proxy.hooks.parallel_request_limiter import PROXY_MaxParallelRequestsHandler
from litellm.proxy.hooks.parallel_request_limiter_v3 import ParallelRequestLimiterHook
from litellm.proxy.proxy_server import app
from litellm.proxy.utils import InternalUsageCache, ProxyLogging
from litellm.redis.stores.auth_cache import AuthObject
from litellm.responses.streaming_iterator import ResponsesAPIStreamingIterator
from litellm.types.guardrails import GuardrailEventHooks
from litellm.types.llms.openai import ResponseAPIUsage, ResponsesAPIResponse
from litellm.types.router import RouterErrors
from litellm.types.utils import CallTypesLiteral, StandardLoggingGuardrailInformation
from tests._master_key import MASTER_KEY
from tests._support.clock_loops import AutojumpClockLoop


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True], ids=["json", "sse"])
@pytest.mark.parametrize(
    ("request_input", "param"),
    [
        pytest.param([{"content": "hello"}], "input[0].role", id="implicit_message"),
        pytest.param(
            [{"role": "user", "content": "hello"}, {"type": "message", "content": "again"}],
            "input[1].role",
            id="explicit_message_after_valid_turn",
        ),
        pytest.param({"content": "hello"}, "input.role", id="single_message"),
    ],
)
async def test_chat_bridged_responses_rejects_missing_message_role_before_any_provider_call_or_fallback(
    monkeypatch: pytest.MonkeyPatch, stream: bool, request_input: list[dict[str, str]] | dict[str, str], param: str
) -> None:
    import litellm.proxy.proxy_server as ps
    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth

    upstream_base: Final = "http://provider.example/v1"
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "chat-backed-model",
                "litellm_params": {
                    "model": "openai/chat_completions/chat-model",
                    "api_base": upstream_base,
                    "api_key": "test-key",
                },
            },
            {
                "model_name": "native-fallback-model",
                "litellm_params": {"model": "openai/native-model", "api_base": upstream_base, "api_key": "test-key"},
            },
        ],
        fallbacks=[{"chat-backed-model": ["native-fallback-model"]}],
        num_retries=0,
    )
    monkeypatch.setattr(ps, "llm_router", router)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setitem(app.dependency_overrides, user_api_key_auth, _auth_override)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://testserver") as client:
        with respx.mock(assert_all_called=False) as transport:
            chat: Final = transport.post(upstream_base + "/chat/completions").respond(500)
            transport.post(upstream_base + "/responses").respond(500)
            result: Final = await client.post(
                "/v1/responses", json={"model": "chat-backed-model", "input": request_input, "stream": stream}
            )

            assert result.status_code == 400, result.text
            assert result.headers["content-type"] == "application/json"
            error: Final = result.json()["error"]
            assert (error["type"], error["param"]) == ("invalid_request_error", param)
            assert transport.calls.call_count == 0

            await client.post("/v1/responses", json={"model": "chat-backed-model", "input": "hello"})
            assert chat.call_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "path,error_kind",
    [
        ("/v1/responses", "rate_limit"),
        ("/v1/responses", "numeric_rate_limit"),
        ("/v1/responses", "server_error"),
        ("/v1/responses", "response_failed"),
        ("/v1/responses", "cyber_policy"),
        ("/cursor/chat/completions", "server_error"),
        ("/v1/chat/completions", "server_error"),
    ],
)
async def test_streaming_upstream_errors_keep_the_client_protocol(
    monkeypatch: pytest.MonkeyPatch,
    path: str,
    error_kind: Literal["rate_limit", "numeric_rate_limit", "server_error", "response_failed", "cyber_policy"],
) -> None:
    import litellm.proxy.proxy_server as ps
    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth

    model: Final = "gpt-6-astra"
    message: Final = "Upstream cannot complete this response"
    code: Final = {
        "rate_limit": "rate_limit_exceeded",
        "numeric_rate_limit": "429",
        "server_error": "server_error",
        "response_failed": "server_error",
        "cyber_policy": "cyber_policy",
    }[error_kind]
    error: Final = {"message": message, "code": code, "type": None, "param": "input"}
    response: Final = {
        "id": "resp_upstream",
        "object": "response",
        "created_at": 1,
        "status": "in_progress",
        "model": model,
        "output": [],
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
    }
    created: Final = {"type": "response.created", "sequence_number": 0, "response": response}
    tool_added: Final = {
        "type": "response.output_item.added",
        "sequence_number": 1,
        "output_index": 0,
        "item": {
            "type": "function_call",
            "id": "fc_partial",
            "call_id": "call_partial",
            "name": "read_file",
            "arguments": "",
            "status": "in_progress",
        },
    }
    tool_delta: Final = {
        "type": "response.function_call_arguments.delta",
        "sequence_number": 2,
        "item_id": "fc_partial",
        "output_index": 0,
        "delta": '{"path":"partial',
    }
    failed: Final = (
        {"type": "response.failed", "sequence_number": 9, "response": {**response, "status": "failed", "error": error}}
        if error_kind in ("response_failed", "cyber_policy")
        else {"type": "error", "error": error}
    )
    chat: Final = {
        "id": "chatcmpl_partial",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": model,
        "choices": [{"index": 0, "delta": {"content": "partial"}, "finish_reason": None}],
    }
    is_chat: Final = path == "/v1/chat/completions"
    partial: Final = path != "/v1/responses" or error_kind in ("numeric_rate_limit", "response_failed", "cyber_policy")
    response_events: Final = (created, tool_added, tool_delta, failed) if partial else (failed,)
    upstream_events: Final = (chat, {"error": error}) if is_chat else response_events
    wire: Final = "".join("data: " + json.dumps(event) + "\n\n" for event in upstream_events)
    upstream_url: Final = "https://streaming.example/v1"
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": model,
                "litellm_params": {"model": "openai/" + model, "api_base": upstream_url, "api_key": "fixture-key"},
            }
        ],
        num_retries=0,
    )
    monkeypatch.setattr(ps, "llm_router", router)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setitem(app.dependency_overrides, user_api_key_auth, _auth_override)
    with respx.mock as transport:
        transport.post(upstream_url + ("/chat/completions" if is_chat else "/responses")).respond(
            200, content=wire, headers={"Content-Type": "text/event-stream"}
        )
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://testserver") as client:
            result: Final = await client.post(
                path,
                json={
                    "model": model,
                    "stream": True,
                    **({"messages": [{"role": "user", "content": "hello"}]} if is_chat else {"input": "hello"}),
                },
            )
    frames: Final = tuple(frame for frame in result.text.split("\n\n") if "data: " in frame)
    events: Final = tuple(
        json.loads(next(line[6:] for line in frame.splitlines() if line.startswith("data: ")))
        for frame in frames
        if "data: [DONE]" not in frame
    )

    assert result.status_code == 200, result.text
    assert message in result.text
    if path == "/v1/responses":
        assert all("data: [DONE]" not in frame for frame in frames), result.text
        assert frames[-1].startswith("event: response.failed\n"), result.text
        assert [frame.splitlines()[0] for frame in frames] == [f"event: {event['type']}" for event in events]
        if partial:
            assert [event["type"] for event in events] == [
                "response.created",
                "response.output_item.added",
                "response.function_call_arguments.delta",
                "response.failed",
            ]
            assert events[2]["delta"] == tool_delta["delta"]
            assert events[-1]["sequence_number"] == events[-2]["sequence_number"] + 1
            assert events[-1]["response"]["id"] == events[0]["response"]["id"]
        else:
            assert [event["type"] for event in events] == ["response.failed"]
            assert events[0]["sequence_number"] == 0
            assert events[0]["response"]["id"].startswith("resp_")
        assert events[-1]["response"]["status"] == "failed"
        assert (
            events[-1]["response"]["error"]["code"]
            == {
                "rate_limit": "rate_limit_exceeded",
                "numeric_rate_limit": "rate_limit_exceeded",
                "server_error": "server_error",
                "response_failed": "server_error",
                "cyber_policy": "cyber_policy",
            }[error_kind]
        )
        assert events[-1]["response"]["error"]["message"] == message
    else:
        assert events[0]["object"] == "chat.completion.chunk", result.text
        assert "response.failed" not in result.text
        assert "error" in events[-1]


class _FirstFrameHook(CustomLogger):
    def __init__(self, first: str | bytes | Exception) -> None:
        super().__init__()
        self.first: Final = first

    async def async_post_call_streaming_iterator_hook(
        self, user_api_key_dict: object, response: object, request_data: object
    ) -> AsyncIterator[str | bytes]:
        if isinstance(self.first, Exception):
            raise self.first
        yield self.first


_DATA_ERROR_FRAME: Final = 'data: {"error": {"message": "denied", "type": "guardrail_scan_error", "code": 403}}\n\n'
_NAMED_ERROR_FRAME: Final = b'event: error\ndata: {"type": "error", "error": {"type": "overloaded_error", "message": "denied", "code": "529"}}\n\n'


async def _post_through_first_frame_hook(
    monkeypatch: pytest.MonkeyPatch, path: str, first: str | bytes | Exception
) -> httpx.Response:
    import litellm.proxy.proxy_server as ps
    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth

    model: Final = "gpt-6-astra"
    upstream_url: Final = "https://streaming.example/v1"
    is_chat: Final = path == "/v1/chat/completions"
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": model,
                "litellm_params": {"model": "openai/" + model, "api_base": upstream_url, "api_key": "fixture-key"},
            }
        ],
        num_retries=0,
    )
    monkeypatch.setattr(ps, "llm_router", router)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "callbacks", [_FirstFrameHook(first)])
    monkeypatch.setitem(app.dependency_overrides, user_api_key_auth, _auth_override)
    with respx.mock as transport:
        transport.post(upstream_url + ("/chat/completions" if is_chat else "/responses")).respond(
            200, content="data: [DONE]\n\n", headers={"Content-Type": "text/event-stream"}
        )
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://testserver") as client:
            return await client.post(
                path,
                json={
                    "model": model,
                    "stream": True,
                    **({"messages": [{"role": "user", "content": "hello"}]} if is_chat else {"input": "hello"}),
                },
            )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "path,first_frame,expected_status",
    [
        ("/v1/responses", _DATA_ERROR_FRAME, 403),
        ("/v1/chat/completions", _DATA_ERROR_FRAME, 403),
        ("/v1/chat/completions", _NAMED_ERROR_FRAME, 200),
        ("/cursor/chat/completions", _NAMED_ERROR_FRAME, 200),
        ("/v1/responses", _NAMED_ERROR_FRAME, 529),
        ("/v1/responses", _NAMED_ERROR_FRAME.replace(b"event: error", b"event: response.created"), 200),
        ("/v1/chat/completions", _DATA_ERROR_FRAME + "data: [DONE]\n\n", 200),
        ("/v1/responses", _DATA_ERROR_FRAME + "data: [DONE]\n\n", 200),
    ],
)
async def test_only_a_lone_first_error_frame_answers_with_its_status(
    monkeypatch: pytest.MonkeyPatch, path: str, first_frame: str | bytes, expected_status: int
) -> None:
    result: Final = await _post_through_first_frame_hook(monkeypatch, path, first_frame)

    assert result.status_code == expected_status, result.text
    if expected_status == 200:
        assert result.headers["content-type"].startswith("text/event-stream"), result.text
    else:
        assert result.json()["error"]["message"] == "denied"


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["/cursor/chat/completions", "/v1/chat/completions"])
async def test_a_hook_failure_before_the_first_chunk_answers_in_chat_completions_shape(
    monkeypatch: pytest.MonkeyPatch, path: str
) -> None:
    message: Final = "rate limited before the first chunk"
    result: Final = await _post_through_first_frame_hook(
        monkeypatch, path, HTTPException(status_code=429, detail=message)
    )
    frames: Final = tuple(frame for frame in result.text.split("\n\n") if frame)

    assert result.status_code == 429, result.text
    assert frames[-1] == "data: [DONE]", result.text
    assert message in json.loads(frames[0].removeprefix("data: "))["error"]["message"]
    assert len(frames) == 2, result.text


@pytest.mark.parametrize("path", ["/v1/responses", "/v1/chat/completions"])
def test_a_failure_after_keepalive_pings_keeps_the_client_protocol(monkeypatch: pytest.MonkeyPatch, path: str) -> None:
    async def request_and_check() -> None:
        import litellm.proxy.proxy_server as ps
        from litellm.proxy.auth.user_api_key_auth import user_api_key_auth

        model: Final = "gpt-6-astra"
        message: Final = "Upstream is rate limiting this key"
        upstream_url: Final = "https://streaming.example/v1"
        is_chat: Final = path == "/v1/chat/completions"

        async def slow_rate_limit(_: httpx.Request) -> httpx.Response:
            await asyncio.sleep(0.3)
            return httpx.Response(429, json={"error": {"message": message, "type": "rate_limit_error", "code": None}})

        router: Final = litellm.Router(
            model_list=[
                {
                    "model_name": model,
                    "litellm_params": {
                        "model": "openai/" + model,
                        "api_base": upstream_url,
                        "api_key": "fixture-key",
                        "max_retries": 0,
                    },
                }
            ],
            num_retries=0,
        )
        monkeypatch.setattr(ps, "llm_router", router)
        monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
        monkeypatch.setattr(litellm, "sse_keepalive_ping_interval_seconds", 0.05)
        monkeypatch.setitem(app.dependency_overrides, user_api_key_auth, _auth_override)
        with respx.mock as transport:
            transport.post(upstream_url + ("/chat/completions" if is_chat else "/responses")).mock(
                side_effect=slow_rate_limit
            )
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://testserver") as client:
                result: Final = await client.post(
                    path,
                    json={
                        "model": model,
                        "stream": True,
                        **({"messages": [{"role": "user", "content": "hello"}]} if is_chat else {"input": "hello"}),
                    },
                )
        frames: Final = tuple(frame for frame in result.text.split("\n\n") if frame)

        assert result.status_code == 200, result.text
        assert frames[0] == ": ping", result.text
        if is_chat:
            assert frames[-1] == "data: [DONE]", result.text
            assert message in json.loads(frames[-2].removeprefix("data: "))["error"]["message"]
        else:
            assert "data: [DONE]" not in result.text
            assert frames[-1].startswith("event: error\ndata: "), result.text
            error: Final = json.loads(frames[-1].split("data: ", 1)[1])["error"]
            assert error["code"] == "429"
            assert message in error["message"]

    loop: Final = AutojumpClockLoop()
    try:
        loop.run_until_complete(request_and_check())
    finally:
        loop.run_until_complete(loop.shutdown_asyncgens())
        loop.close()


_COMPACTION_ITEM: Final = {
    "type": "compaction",
    "encrypted_content": json.dumps({"type": "compaction", "content": "the cat is named Biscuit"}),
}
_HISTORY_BEFORE_COMPACTION: Final = (
    {"role": "user", "content": "a long turn " * 200},
    {"role": "assistant", "content": "a long reply " * 200},
)
_TURN_AFTER_COMPACTION: Final = {"role": "user", "content": "what is the cat's name?"}


async def _cursor_stream_failure_prompt_tokens(
    monkeypatch: pytest.MonkeyPatch,
    request_input: list[Mapping[str, str]],
    fails_after_output: bool,
    model: str = "gpt-6-astra",
    model_info: Mapping[str, str] | None = None,
) -> int:
    import litellm.proxy.proxy_server as ps
    from litellm.integrations.custom_logger import CustomLogger
    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth

    class _FailureRowRecorder(CustomLogger):
        prompt_tokens: int | None = None

        async def async_post_call_failure_hook(
            self,
            request_data: dict,
            original_exception: Exception,
            user_api_key_dict: object,
            traceback_str: str | None = None,
        ) -> None:
            usage: Final = request_data.get("combined_usage_object")
            self.prompt_tokens = usage.prompt_tokens if isinstance(usage, litellm.Usage) else None

    upstream_url: Final = "https://streaming.example/v1"
    created: Final = {
        "type": "response.created",
        "sequence_number": 0,
        "response": {
            "id": "resp_upstream",
            "object": "response",
            "created_at": 1,
            "status": "in_progress",
            "model": model,
            "output": [],
        },
    }
    output_delta: Final = {
        "type": "response.output_text.delta",
        "sequence_number": 1,
        "item_id": "msg_partial",
        "output_index": 0,
        "content_index": 0,
        "delta": "Biscuit",
    }
    failed: Final = {"type": "error", "error": {"message": "upstream broke", "code": "server_error", "type": None}}
    events: Final = (created, output_delta, failed) if fails_after_output else (created, failed)
    wire: Final = "".join("data: " + json.dumps(event) + "\n\n" for event in events)
    recorder: Final = _FailureRowRecorder()
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": model,
                "litellm_params": {"model": "openai/" + model, "api_base": upstream_url, "api_key": "fixture-key"},
                "model_info": dict(model_info or {}),
            }
        ],
        num_retries=0,
    )
    monkeypatch.setattr(ps, "llm_router", router)
    monkeypatch.setattr(litellm, "callbacks", [recorder])
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setitem(app.dependency_overrides, user_api_key_auth, _auth_override)
    with respx.mock as transport:
        transport.post(upstream_url + "/responses").respond(
            200, content=wire, headers={"Content-Type": "text/event-stream"}
        )
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://testserver") as client:
            result: Final = await client.post(
                "/cursor/chat/completions", json={"model": model, "stream": True, "input": request_input}
            )
    assert recorder.prompt_tokens is not None, result.text
    return recorder.prompt_tokens


@pytest.mark.asyncio
@pytest.mark.parametrize("fails_after_output", [False, True])
async def test_a_failed_cursor_stream_counts_its_input_from_the_newest_compaction_item(
    monkeypatch: pytest.MonkeyPatch, fails_after_output: bool
) -> None:
    """Cursor's route maps to no call type, yet it dispatches a Responses call, which sends
    the provider only the newest compaction item onward, so the failure row counts that much."""
    resent: Final = await _cursor_stream_failure_prompt_tokens(
        monkeypatch, [*_HISTORY_BEFORE_COMPACTION, _COMPACTION_ITEM, _TURN_AFTER_COMPACTION], fails_after_output
    )
    dispatched_after_trim: Final = await _cursor_stream_failure_prompt_tokens(
        monkeypatch, [_COMPACTION_ITEM, _TURN_AFTER_COMPACTION], fails_after_output
    )

    assert resent == dispatched_after_trim


@pytest.mark.asyncio
@pytest.mark.parametrize("fails_after_output", [False, True])
@pytest.mark.parametrize(
    ("base_model", "counted_as"), [("azure/gpt-6.1-sol", "azure/gpt-6.1-sol"), ("claude-sonnet-4-5", "my-gpt-6")]
)
async def test_a_failed_cursor_stream_counts_a_custom_named_deployment_with_its_base_model_only_when_it_is_openai(
    monkeypatch: pytest.MonkeyPatch, base_model: str, counted_as: str, fails_after_output: bool
) -> None:
    from litellm.proxy.utils import count_request_input_tokens

    turn: Final = {"role": "user", "content": "日本語のテキストとहिन्दी पाठ और русский текст. " * 20}

    counted: Final = await _cursor_stream_failure_prompt_tokens(
        monkeypatch, [turn], fails_after_output, model="my-gpt-6", model_info={"base_model": base_model}
    )

    assert count_request_input_tokens(base_model, [turn], None) != count_request_input_tokens("my-gpt-6", [turn], None)
    assert counted == count_request_input_tokens(counted_as, [turn], None)


@pytest.mark.asyncio
async def test_responses_api_background_polling_rejects_missing_input():
    from fastapi import Response as FastAPIResponse
    from starlette.requests import Request

    from litellm.proxy._types import ProxyException, UserAPIKeyAuth
    from litellm.proxy.response_api_endpoints.endpoints import responses_api

    processor = MagicMock()

    async def return_exception(*, e: Exception, **kwargs: object) -> Exception:
        return e

    processor.handle_llm_api_exception = AsyncMock(side_effect=return_exception)
    processor.common_processing_pre_call_logic = AsyncMock(return_value=({"model": "gpt-4o"}, MagicMock()))

    async def receive():
        return {
            "type": "http.request",
            "body": b'{"model":"gpt-4o","background":true}',
            "more_body": False,
        }

    request = Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/v1/responses",
            "headers": [(b"content-type", b"application/json")],
        },
        receive,
    )

    with (
        patch(  # test-quality-ok: endpoint constructs the processor directly
            "litellm.proxy.response_api_endpoints.endpoints.ProxyBaseLLMRequestProcessing",
            return_value=processor,
        ),
        patch(  # test-quality-ok: polling decision is imported inside the endpoint
            "litellm.proxy.response_polling.polling_handler.should_use_polling_for_request",
            return_value=True,
        ),
        patch(  # test-quality-ok: background task is imported inside the endpoint
            "litellm.proxy.response_polling.background_streaming.background_streaming_task",
            new_callable=AsyncMock,
        ) as mock_background_streaming_task,
        patch(  # test-quality-ok: polling handler is imported inside the endpoint
            "litellm.proxy.response_polling.polling_handler.ResponsePollingHandler.create_initial_state",
            new_callable=AsyncMock,
        ) as mock_create_initial_state,
    ):
        with pytest.raises(ProxyException) as exc_info:
            await responses_api(
                request=request,
                fastapi_response=FastAPIResponse(),
                user_api_key_dict=UserAPIKeyAuth(api_key="sk-test"),
            )

    assert exc_info.value.code == "400"
    assert exc_info.value.param == "input"
    processor.common_processing_pre_call_logic.assert_awaited_once()
    mock_background_streaming_task.assert_not_called()
    mock_create_initial_state.assert_not_awaited()


_WITHOUT_ROLE: Final = {"input": [{"content": "What is the weather in SF?"}]}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("requested_model", "group_models", "refused_param", "request_fields"),
    [
        pytest.param(
            "bridged-group",
            ("anthropic/claude-haiku-5-5",),
            "input[0].role",
            _WITHOUT_ROLE,
            id="every-deployment-bridges",
        ),
        pytest.param(
            "bridged-group",
            ("anthropic/claude-haiku-5-5",),
            None,
            {"input": [{"role": "user", "content": "What is the weather in SF?"}], "max_fallbacks": -1},
            id="a-request-with-roles-is-queued-whatever-its-router-fields",
        ),
        pytest.param(
            "bridged-group",
            ("anthropic/claude-haiku-5-5",),
            None,
            {**_WITHOUT_ROLE, "max_fallbacks": -1},
            id="a-request-the-router-cannot-resolve-is-queued-without-a-role",
        ),
        pytest.param(
            "bridged-group",
            ("anthropic/claude-haiku-5-5", "fireworks_ai/accounts/fireworks/models/kimi-k3"),
            None,
            _WITHOUT_ROLE,
            id="a-native-deployment-may-serve-it",
        ),
        pytest.param(
            "bridged-alias", ("anthropic/claude-haiku-5-5",), "input[0].role", _WITHOUT_ROLE, id="model-group-alias"
        ),
        pytest.param(
            "bridged-routing", ("anthropic/claude-haiku-5-5",), "input[0].role", _WITHOUT_ROLE, id="routing-group"
        ),
        pytest.param(
            "bridged-routing",
            ("anthropic/claude-haiku-5-5", "fireworks_ai/accounts/fireworks/models/kimi-k3"),
            None,
            _WITHOUT_ROLE,
            id="routing-group-with-a-native-deployment",
        ),
        pytest.param("claude-haiku-5-5", (), None, _WITHOUT_ROLE, id="catch-all-wildcard-to-a-native-provider"),
    ],
)
async def test_background_polling_refuses_a_message_without_a_role_before_handing_out_a_polling_id(
    monkeypatch: pytest.MonkeyPatch,
    requested_model: str,
    group_models: tuple[str, ...],
    refused_param: str | None,
    request_fields: Mapping[str, object],
):
    from fastapi import Response as FastAPIResponse
    from starlette.requests import Request

    from litellm.exceptions import MissingResponsesMessageRoleError
    from litellm.proxy.response_api_endpoints.endpoints import responses_api

    body: Final = {"model": requested_model, "background": True, **request_fields}
    monkeypatch.setattr(
        litellm.proxy.proxy_server,
        "llm_router",
        litellm.Router(
            model_list=[
                *(
                    {"model_name": "bridged-group", "litellm_params": {"model": model, "api_key": "<API_KEY>"}}
                    for model in group_models
                ),
                {"model_name": "*", "litellm_params": {"model": "openai/*", "api_key": "<API_KEY>"}},
            ],
            model_group_alias={"bridged-alias": "bridged-group"},
            routing_groups=[
                {"group_name": "bridged-routing", "models": ["bridged-group"], "routing_strategy": "simple-shuffle"}
            ],
        ),
    )
    processor: Final = MagicMock()

    async def return_exception(*, e: Exception, **kwargs: object) -> Exception:
        return e

    processor.handle_llm_api_exception = AsyncMock(side_effect=return_exception)
    processor.common_processing_pre_call_logic = AsyncMock(return_value=(dict(body), MagicMock()))

    async def receive():
        return {"type": "http.request", "body": json.dumps(body).encode(), "more_body": False}

    request: Final = Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/v1/responses",
            "headers": [(b"content-type", b"application/json")],
        },
        receive,
    )

    async def answer() -> object:
        try:
            return await responses_api(
                request=request, fastapi_response=FastAPIResponse(), user_api_key_dict=UserAPIKeyAuth()
            )
        except MissingResponsesMessageRoleError as error:
            return error.param

    with (
        patch(  # test-quality-ok: endpoint constructs the processor directly
            "litellm.proxy.response_api_endpoints.endpoints.ProxyBaseLLMRequestProcessing",
            return_value=processor,
        ),
        patch(  # test-quality-ok: polling decision is imported inside the endpoint
            "litellm.proxy.response_polling.polling_handler.should_use_polling_for_request",
            return_value=True,
        ),
        patch(  # test-quality-ok: background task is imported inside the endpoint
            "litellm.proxy.response_polling.background_streaming.background_streaming_task",
            new_callable=AsyncMock,
        ),
        patch(  # test-quality-ok: polling handler is imported inside the endpoint
            "litellm.proxy.response_polling.polling_handler.ResponsePollingHandler.create_initial_state",
            new_callable=AsyncMock,
            return_value="queued",
        ),
    ):
        answered: Final = await answer()

    assert answered == (refused_param or "queued")


@pytest.mark.asyncio
async def test_responses_api_background_polling_accepts_input_from_prompt_template():
    from fastapi import Response as FastAPIResponse
    from starlette.requests import Request

    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.response_api_endpoints.endpoints import responses_api

    processor = MagicMock()
    processor.common_processing_pre_call_logic = AsyncMock(
        return_value=({"model": "gpt-4o", "input": "hello from prompt"}, MagicMock())
    )
    initial_state = MagicMock()

    async def receive():
        return {
            "type": "http.request",
            "body": b'{"model":"gpt-4o","prompt_id":"greeting","background":true}',
            "more_body": False,
        }

    request = Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/v1/responses",
            "headers": [(b"content-type", b"application/json")],
        },
        receive,
    )

    with (
        patch(  # test-quality-ok: endpoint constructs the processor directly
            "litellm.proxy.response_api_endpoints.endpoints.ProxyBaseLLMRequestProcessing",
            return_value=processor,
        ),
        patch(  # test-quality-ok: polling decision is imported inside the endpoint
            "litellm.proxy.response_polling.polling_handler.should_use_polling_for_request",
            return_value=True,
        ),
        patch(  # test-quality-ok: background task is imported inside the endpoint
            "litellm.proxy.response_polling.background_streaming.background_streaming_task",
            new_callable=AsyncMock,
        ),
        patch(  # test-quality-ok: avoid scheduling a background task in this unit test
            "litellm.proxy.response_api_endpoints.endpoints.asyncio.create_task",
        ),
        patch(  # test-quality-ok: polling handler is imported inside the endpoint
            "litellm.proxy.response_polling.polling_handler.ResponsePollingHandler.create_initial_state",
            new_callable=AsyncMock,
        ) as mock_create_initial_state,
    ):
        mock_create_initial_state.return_value = initial_state
        result = await responses_api(
            request=request,
            fastapi_response=FastAPIResponse(),
            user_api_key_dict=UserAPIKeyAuth(api_key="sk-test"),
        )

    assert result is initial_state
    processor.common_processing_pre_call_logic.assert_awaited_once()
    mock_create_initial_state.assert_awaited_once()
    request_data = mock_create_initial_state.await_args.kwargs["request_data"]
    assert request_data["input"] == "hello from prompt"


@pytest.mark.asyncio
async def test_a_cache_polled_background_stream_is_priced_by_its_own_stream():
    """Cache polling runs the stream without the settlement wrapper, so a stream the managed files hook
    marked as billed later must still be priced when it finishes, or the generation is never billed."""
    from fastapi import Response as FastAPIResponse

    from litellm.constants import MANAGED_BACKGROUND_RESPONSE_METADATA_KEY
    from litellm.litellm_core_utils.internal_call_metadata import is_unbilled_non_inference_call
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.response_api_endpoints.endpoints import responses_api

    marked_by_the_hook: Final = {
        "model": "gpt-5.6",
        "input": "hello",
        "stream": True,
        "background": True,
        "extra_body": {"background": True},
        "litellm_metadata": {MANAGED_BACKGROUND_RESPONSE_METADATA_KEY: True, "user_api_key_alias": "creator"},
    }
    processor: Final = MagicMock()
    processor.common_processing_pre_call_logic = AsyncMock(return_value=(marked_by_the_hook, MagicMock()))
    body: Final = json.dumps(
        {"model": "gpt-5.6", "input": "hello", "stream": True, "background": True, "extra_body": {"background": True}}
    ).encode()

    with (
        patch(  # test-quality-ok: endpoint constructs the processor directly
            "litellm.proxy.response_api_endpoints.endpoints.ProxyBaseLLMRequestProcessing",
            return_value=processor,
        ),
        patch(  # test-quality-ok: polling decision is imported inside the endpoint
            "litellm.proxy.response_polling.polling_handler.should_use_polling_for_request",
            return_value=True,
        ),
        patch(  # test-quality-ok: background task is imported inside the endpoint
            "litellm.proxy.response_polling.background_streaming.background_streaming_task",
            new_callable=AsyncMock,
        ) as polled_stream,
        patch(  # test-quality-ok: polling handler is imported inside the endpoint
            "litellm.proxy.response_polling.polling_handler.ResponsePollingHandler.create_initial_state",
            new_callable=AsyncMock,
        ),
    ):
        await responses_api(
            request=_request_for("POST", "/v1/responses", body),
            fastapi_response=FastAPIResponse(),
            user_api_key_dict=UserAPIKeyAuth(api_key="sk-creator"),
        )
        await asyncio.sleep(0)

    polled_metadata: Final = polled_stream.call_args.kwargs["data"]["litellm_metadata"]
    finished: Final = _background_response("resp_cache_polled", "completed", 100)
    assert is_unbilled_non_inference_call("aresponses", marked_by_the_hook["litellm_metadata"], finished)
    assert not is_unbilled_non_inference_call("aresponses", polled_metadata, finished)
    assert polled_metadata["user_api_key_alias"] == "creator"


def _nested(depth: int) -> object:
    """A value nested deeper than the stored row's JSON column accepts."""
    return functools.reduce(lambda inner, _: {"k": inner}, range(depth), "leaf")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("requested", "echoed", "stored"),
    [
        pytest.param({"background_options": {"completion_window": "8h"}}, None, {"completion_window": "8h"}, id="8h"),
        pytest.param(
            {"extra_body": {"background_options": {"completion_window": "2h"}}},
            None,
            {"completion_window": "2h"},
            id="extra_body",
        ),
        pytest.param(
            {
                "background_options": {"completion_window": "8h"},
                "extra_body": {"background_options": {"completion_window": "2h"}},
            },
            None,
            {"completion_window": "2h"},
            id="extra_body_wins_over_top_level",
        ),
        pytest.param({}, None, None, id="no_options"),
        pytest.param(
            {"background_options": {"completion_window": "2h", "extra": _nested(300)}},
            None,
            {"completion_window": "2h"},
            id="nested_value_is_dropped",
        ),
        pytest.param({"background_options": {"completion_window": _nested(300)}}, None, {}, id="nested_window"),
        pytest.param(
            {"background_options": {"continuation_id": "cont_1"}},
            None,
            {"continuation_id": "cont_1"},
            id="continuation_id_without_a_window",
        ),
        pytest.param(
            {"background_options": {"completion_window": None}}, None, {"completion_window": None}, id="null_window"
        ),
        pytest.param(
            {"background_options": {"completion_window": 8}}, None, {"completion_window": 8}, id="numeric_window"
        ),
        pytest.param(
            {"background_options": {"continuation_id": "cont_1"}},
            {"completion_window": "2h"},
            {"continuation_id": "cont_1"},
            id="request_without_a_window_replaces_an_echoed_window",
        ),
        pytest.param(
            {"background_options": {"completion_window": "8h"}},
            {"completion_window": "2h"},
            {"completion_window": "8h"},
            id="requested_window_replaces_an_echoed_window",
        ),
        pytest.param({}, {"completion_window": "2h"}, {"completion_window": "2h"}, id="echoed_window_without_request"),
        pytest.param(
            {"background_options": {"completion_window": "soonest", "completion_window\x00": "8h", "other": "x"}},
            None,
            {"completion_window": "soonest"},
            id="only_the_defined_options_are_kept",
        ),
    ],
)
async def test_responses_api_background_create_stores_the_completion_window_the_provider_does_not_echo(
    requested: Mapping[str, object], echoed: Mapping[str, object] | None, stored: Mapping[str, object] | None
):
    """OpenAI bills a background response by the `completion_window` of its create request and reports
    `background_options: null` on the response, so the stored row the charge is priced from must keep the request's
    options while the client still gets the provider's response untouched. A request that sent options replaces
    whatever the provider echoed, so an echoed window never discounts a request that asked for none."""
    from fastapi import Response as FastAPIResponse

    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.response_api_endpoints.endpoints import responses_api

    queued: Final = ResponsesAPIResponse(
        id="resp_background",
        object="response",
        status="queued",
        created_at=1,
        output=[],
        usage=None,
        background_options=echoed,
    )
    queued._hidden_params = {"model_id": "deployment-1"}
    body: Final = {"model": "gpt-4o", "input": "hello", "background": True, **requested}
    processor: Final = MagicMock()
    processor.data = dict(body)
    processor.base_process_llm_request = AsyncMock(return_value=queued)
    managed_files: Final = MagicMock()
    managed_files.store_unified_object_id = AsyncMock()
    managed_files.track_untracked_background_response = AsyncMock(return_value=False)
    proxy_logging: Final = MagicMock()
    proxy_logging.get_proxy_hook = MagicMock(return_value=managed_files)

    with (
        patch(  # test-quality-ok: endpoint constructs the processor directly
            "litellm.proxy.response_api_endpoints.endpoints.ProxyBaseLLMRequestProcessing",
            return_value=processor,
        ),
        patch(  # test-quality-ok: polling decision is imported inside the endpoint
            "litellm.proxy.response_polling.polling_handler.should_use_polling_for_request",
            return_value=False,
        ),
        patch(  # test-quality-ok: the endpoint reads the proxy singletons at call time
            "litellm.proxy.proxy_server.proxy_logging_obj", proxy_logging
        ),
        patch(  # test-quality-ok: the endpoint reads the proxy singletons at call time
            "litellm.proxy.proxy_server.llm_router", MagicMock()
        ),
    ):
        result: Final = await responses_api(
            request=_request_for("POST", "/v1/responses", json.dumps(body).encode()),
            fastapi_response=FastAPIResponse(),
            user_api_key_dict=UserAPIKeyAuth(api_key="sk-test"),
        )

    assert result is queued
    assert result.model_dump().get("background_options") == echoed
    stored_response: Final = managed_files.store_unified_object_id.await_args.kwargs["file_object"]
    assert stored_response.model_dump().get("background_options") == stored
    assert json.loads(stored_response.model_dump_json()).get("background_options") == stored


@pytest.mark.asyncio
@pytest.mark.parametrize("status", ["queued", "completed"])
async def test_responses_api_background_create_persists_the_creating_keys_attribution(status: str):
    """The cost poll bills a background job off its managed object row, so the create must persist
    the key hash and tags the poll bills against, the way the batch create does, plus the client's
    User-Agent tags that a spend-by-client view groups the charge under. A create the provider
    already finished is stored too, so a later read finds it billed instead of billing it again."""
    from fastapi import Response as FastAPIResponse
    from starlette.requests import Request

    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.response_api_endpoints.endpoints import responses_api

    queued = ResponsesAPIResponse(
        id="resp_background", object="response", status=status, created_at=1, output=[], usage=None
    )
    queued._hidden_params = {"model_id": "deployment-1"}
    processor = MagicMock()
    processor.data = {
        "model": "gpt-4o",
        "input": "hello",
        "background": True,
        "litellm_metadata": {"tags": ["env:prod"]},
        "proxy_server_request": {"headers": {"user-agent": "codex_cli_rs/0.44.0"}},
    }
    processor.base_process_llm_request = AsyncMock(return_value=queued)
    managed_files = MagicMock()
    managed_files.store_unified_object_id = AsyncMock()
    managed_files.track_untracked_background_response = AsyncMock(return_value=False)
    proxy_logging = MagicMock()
    proxy_logging.get_proxy_hook = MagicMock(return_value=managed_files)

    async def receive():
        return {
            "type": "http.request",
            "body": b'{"model":"gpt-4o","input":"hello","background":true}',
            "more_body": False,
        }

    request = Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/v1/responses",
            "headers": [(b"content-type", b"application/json")],
        },
        receive,
    )

    with (
        patch(  # test-quality-ok: endpoint constructs the processor directly
            "litellm.proxy.response_api_endpoints.endpoints.ProxyBaseLLMRequestProcessing",
            return_value=processor,
        ),
        patch(  # test-quality-ok: polling decision is imported inside the endpoint
            "litellm.proxy.response_polling.polling_handler.should_use_polling_for_request",
            return_value=False,
        ),
        patch(  # test-quality-ok: the endpoint reads the proxy singletons at call time
            "litellm.proxy.proxy_server.proxy_logging_obj", proxy_logging
        ),
        patch(  # test-quality-ok: the endpoint reads the proxy singletons at call time
            "litellm.proxy.proxy_server.llm_router", MagicMock()
        ),
    ):
        result = await responses_api(
            request=request,
            fastapi_response=FastAPIResponse(),
            user_api_key_dict=UserAPIKeyAuth(api_key="sk-test"),
        )

    assert result is queued
    store_kwargs = managed_files.store_unified_object_id.await_args.kwargs
    assert store_kwargs["file_object"].status == status
    assert store_kwargs["file_purpose"] == "response"
    assert store_kwargs["persist_attribution"] is True
    assert store_kwargs["request_tags"] == (
        "env:prod",
        "User-Agent: codex_cli_rs",
        "User-Agent: codex_cli_rs/0.44.0",
    )


class _SpendEvents:
    def __init__(self) -> None:
        self.payloads: tuple[Mapping[str, object], ...] = ()

    async def async_log_success_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        payload = kwargs["standard_logging_object"]
        assert isinstance(payload, Mapping)
        self.payloads = (*self.payloads, payload)


async def _drain_spend_events() -> None:
    from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER

    await asyncio.wait_for(GLOBAL_LOGGING_WORKER.flush(), timeout=10)


def _billed_costs(payloads: tuple[Mapping[str, object], ...]) -> list[str]:
    return [str(payload["response_cost"]) for payload in payloads]


def _advertised_cost_split(headers: Mapping[str, str]) -> list[tuple[float, float]]:
    if "x-litellm-response-cost-original" not in headers:
        return []
    return [
        (
            float(headers["x-litellm-response-cost-original"]),
            float(headers["x-litellm-response-cost-input"]) + float(headers["x-litellm-response-cost-output"]),
        )
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "background, stored, status, expected_billed_events",
    [
        (True, True, "completed", 1),
        (True, True, "in_progress", 0),
        (True, False, "completed", 0),
        (False, True, "completed", 0),
    ],
)
async def test_reading_a_finished_background_response_bills_it(
    monkeypatch: pytest.MonkeyPatch, background: bool, stored: bool, status: str, expected_billed_events: int
):
    """The read that first sees a background response finished bills it from the body it fetched,
    since the provider may drop a store=false response before the hourly cost poll reaches it.
    Billing never reads the provider a second time, other reads stay free, the charge stays on the
    end user the create named, and only the read that billed reports the cost it billed, split
    into the components the billed event priced."""
    from types import SimpleNamespace

    from fastapi import Response as FastAPIResponse

    from litellm.integrations.custom_logger import CustomLogger
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.response_api_endpoints.endpoints import _bill_finished_background_response

    class _CapturingLogger(_SpendEvents, CustomLogger):
        pass

    spend_events = _CapturingLogger()
    monkeypatch.setattr(litellm, "_async_success_callback", [spend_events])
    read = ResponsesAPIResponse(
        id="resp_read",
        object="response",
        status=status,
        created_at=1,
        model="gpt-5.6",
        output=[],
        usage=ResponseAPIUsage(input_tokens=100, output_tokens=50, total_tokens=150),
        background=background,
    )
    stored_row = SimpleNamespace(
        id="job-read",
        unified_object_id="resp_read",
        status="queued",
        file_object={"model": "gpt-5.6"},
        created_by=None,
        api_key=None,
        team_id=None,
        org_id=None,
        request_tags=None,
        end_user_id="customer-42",
    )
    fastapi_response = FastAPIResponse()
    prisma_client = MagicMock()
    prisma_client.db.litellm_managedobjecttable.find_first = AsyncMock(return_value=stored_row if stored else None)
    prisma_client.db.litellm_managedobjecttable.update_many = AsyncMock(return_value=1)

    with (
        patch(
            "litellm.proxy.proxy_server.prisma_client", prisma_client
        ),  # test-quality-ok: the endpoint reads the proxy singletons at call time
        patch(
            "litellm.proxy.proxy_server.llm_router", MagicMock()
        ),  # test-quality-ok: the endpoint reads the proxy singletons at call time
        patch("litellm.aget_responses", side_effect=AssertionError("billing must not read the provider again")),
    ):
        await _bill_finished_background_response(
            response=read,
            response_id="resp_read",
            user_api_key_dict=UserAPIKeyAuth(end_user_id="another-reader"),
            fastapi_response=fastapi_response,
            read_settles_billing=True,
        )
        await _drain_spend_events()

    assert len(spend_events.payloads) == expected_billed_events
    assert all(payload["metadata"]["user_api_key_end_user_id"] == "customer-42" for payload in spend_events.payloads)
    assert fastapi_response.headers.getlist("x-litellm-response-cost") == _billed_costs(spend_events.payloads)
    assert _advertised_cost_split(fastapi_response.headers) == [
        (pytest.approx(float(cost)), pytest.approx(float(cost))) for cost in _billed_costs(spend_events.payloads)
    ]


@dataclasses.dataclass(frozen=True)
class _ManagedObjectRow:
    id: str
    unified_object_id: str
    model_object_id: str
    status: str
    file_object: Mapping[str, object]
    file_purpose: str = "response"
    created_by: str | None = None
    api_key: str | None = None
    team_id: str | None = None
    org_id: str | None = None
    request_tags: object = None
    end_user_id: str | None = None


class _UniqueManagedObjectTable:
    """Rejects a second row for a response id and applies status claims atomically, the way the
    Postgres table does, and yields on every query so concurrent reads interleave like two pods."""

    def __init__(self, rows: tuple[_ManagedObjectRow, ...] = ()) -> None:
        self.rows = rows

    def _matches(self, row: _ManagedObjectRow, where: Mapping[str, object]) -> bool:
        def holds(field: str, condition: object) -> bool:
            if isinstance(condition, list):
                return any(self._matches(row, alternative) for alternative in condition)
            if isinstance(condition, dict):
                return getattr(row, field) in condition["in"]
            return getattr(row, field) == condition

        return all(holds(field, condition) for field, condition in where.items())

    async def find_first(self, where: Mapping[str, object]) -> _ManagedObjectRow | None:
        await asyncio.sleep(0)
        return next((row for row in self.rows if self._matches(row, where)), None)

    async def create(self, data: Mapping[str, object]) -> _ManagedObjectRow:
        from prisma.errors import UniqueViolationError

        await asyncio.sleep(0)
        if any(
            row.unified_object_id == data["unified_object_id"] or row.model_object_id == data["model_object_id"]
            for row in self.rows
        ):
            raise UniqueViolationError({"user_facing_error": {"error_code": "P2002"}})
        row = _ManagedObjectRow(
            id=f"job-{len(self.rows)}",
            unified_object_id=str(data["unified_object_id"]),
            model_object_id=str(data["model_object_id"]),
            status=str(data["status"]),
            file_object=json.loads(str(data["file_object"])),
            created_by=cast("str | None", data.get("created_by")),
            api_key=cast("str | None", data.get("api_key")),
            team_id=cast("str | None", data.get("team_id")),
            org_id=cast("str | None", data.get("org_id")),
            end_user_id=cast("str | None", data.get("end_user_id")),
            request_tags=getattr(data.get("request_tags"), "data", None),
        )
        self.rows = (*self.rows, row)
        return row

    async def update_many(self, where: Mapping[str, object], data: Mapping[str, object]) -> int:
        await asyncio.sleep(0)
        matched = frozenset(row.id for row in self.rows if self._matches(row, where))
        self.rows = tuple(
            dataclasses.replace(row, status=str(data["status"])) if row.id in matched else row for row in self.rows
        )
        return len(matched)


async def _read_twice_on_two_pods(
    monkeypatch: pytest.MonkeyPatch, table: _UniqueManagedObjectTable, response_id: str, reader: object
) -> tuple[Mapping[str, object], ...]:
    from fastapi import Response as FastAPIResponse
    from litellm_enterprise.proxy.hooks.managed_files import _PROXY_LiteLLMManagedFiles

    from litellm.caching.caching import DualCache
    from litellm.integrations.custom_logger import CustomLogger
    from litellm.proxy.response_api_endpoints.endpoints import _bill_finished_background_response

    class _CapturingLogger(_SpendEvents, CustomLogger):
        pass

    spend_events: Final = _CapturingLogger()
    monkeypatch.setattr(litellm, "_async_success_callback", [spend_events])
    prisma_client: Final = MagicMock()
    prisma_client.db.litellm_managedobjecttable = table
    prisma_client.db.litellm_usertable.find_unique = AsyncMock(return_value=None)
    prisma_client.db.litellm_verificationtoken.find_unique = AsyncMock(return_value=None)
    prisma_client.db.litellm_teamtable.find_unique = AsyncMock(return_value=None)
    proxy_logging: Final = MagicMock()
    proxy_logging.get_proxy_hook = MagicMock(
        return_value=_PROXY_LiteLLMManagedFiles(internal_usage_cache=DualCache(), prisma_client=prisma_client)
    )
    finished: Final = ResponsesAPIResponse(
        id=response_id,
        object="response",
        status="completed",
        created_at=1,
        model="gpt-5.6",
        output=[],
        usage=None,
        background=True,
    )

    router: Final = _configured_deployment_router(finished)
    router.aget_responses = AsyncMock(side_effect=AssertionError("billing must not read the provider again"))

    with (
        patch(
            "litellm.proxy.proxy_server.prisma_client", prisma_client
        ),  # test-quality-ok: the endpoint reads the proxy singletons at call time
        patch(
            "litellm.proxy.proxy_server.llm_router", router
        ),  # test-quality-ok: the endpoint reads the proxy singletons at call time
        patch(
            "litellm.proxy.proxy_server.proxy_logging_obj", proxy_logging
        ),  # test-quality-ok: the endpoint reads the proxy singletons at call time
        patch("litellm.aget_responses", side_effect=AssertionError("billing must not read the provider again")),
    ):
        await asyncio.gather(
            *(
                _bill_finished_background_response(
                    response=finished,
                    response_id=response_id,
                    user_api_key_dict=reader,
                    fastapi_response=FastAPIResponse(),
                    read_settles_billing=True,
                )
                for _ in range(2)
            )
        )
        await _drain_spend_events()
    return spend_events.payloads


@pytest.mark.asyncio
async def test_a_finished_response_the_create_could_not_store_is_billed_once_under_the_reader(
    monkeypatch: pytest.MonkeyPatch,
):
    """A create that could not write its managed row (a database outage) leaves the reads marked free
    and the poll blind to the job, so the first read that sees it finished stores the row under the
    reading key and bills it, once even when two pods read it at the same moment."""
    from litellm.proxy._types import UserAPIKeyAuth, hash_token
    from litellm.responses.utils import ResponsesAPIRequestUtils

    response_id: Final = ResponsesAPIRequestUtils._build_responses_api_response_id(
        custom_llm_provider="openai", model_id="deployment-untracked", response_id="resp_untracked"
    )
    table: Final = _UniqueManagedObjectTable()

    payloads: Final = await _read_twice_on_two_pods(
        monkeypatch,
        table,
        response_id,
        UserAPIKeyAuth(
            api_key="sk-reader", user_id="bob", team_id="team-beta", org_id="org-gamma", end_user_id="customer-42"
        ),
    )

    (billed,) = payloads
    assert billed["metadata"]["user_api_key_hash"] == hash_token("sk-reader")
    assert billed["metadata"]["user_api_key_team_id"] == "team-beta"
    assert billed["metadata"]["user_api_key_org_id"] == "org-gamma"
    assert billed["metadata"]["user_api_key_end_user_id"] == "customer-42"
    (row,) = table.rows
    assert (row.unified_object_id, row.status) == (response_id, "completed")


@pytest.mark.asyncio
@pytest.mark.parametrize("proxy_issued, stored_status", [(True, "completed"), (False, None)])
async def test_a_finished_read_never_bills_a_response_already_billed_or_billed_by_the_read_itself(
    monkeypatch: pytest.MonkeyPatch, proxy_issued: bool, stored_status: str | None
):
    """A row the create stored as finished means the create billed it, and an id the proxy did not
    issue is priced by the read itself, so neither read stores a row or bills the response again."""
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.responses.utils import ResponsesAPIRequestUtils

    response_id: Final = (
        ResponsesAPIRequestUtils._build_responses_api_response_id(
            custom_llm_provider="openai", model_id="deployment-billed", response_id="resp_billed"
        )
        if proxy_issued
        else "resp_not_issued_by_the_proxy"
    )
    stored: Final = (
        (
            _ManagedObjectRow(
                id="job-billed",
                unified_object_id=response_id,
                model_object_id="resp_billed",
                status=stored_status,
                file_object={"model": "gpt-5.6"},
            ),
        )
        if stored_status is not None
        else ()
    )
    table: Final = _UniqueManagedObjectTable(stored)

    payloads: Final = await _read_twice_on_two_pods(
        monkeypatch, table, response_id, UserAPIKeyAuth(api_key="sk-reader")
    )

    assert payloads == ()
    assert table.rows == stored


def _configured_deployment_router(fetched: ResponsesAPIResponse, model: str = "openai/gpt-5.6") -> MagicMock:
    from litellm.types.router import Deployment, LiteLLM_Params, ModelInfo

    router: Final = MagicMock()
    router.get_deployment = MagicMock(
        return_value=Deployment(
            model_name="gpt-5.6",
            litellm_params=LiteLLM_Params(model=model),
            model_info=ModelInfo(id="deployment-read"),
        )
    )
    router.aget_responses = AsyncMock(return_value=fetched)
    return route_entry_points_to_stubs(router)


def _background_response(response_id: str, status: str, input_tokens: int) -> ResponsesAPIResponse:
    return ResponsesAPIResponse(
        id=response_id,
        object="response",
        status=status,
        created_at=1,
        model="gpt-5.6",
        output=[],
        usage=ResponseAPIUsage(input_tokens=input_tokens, output_tokens=50, total_tokens=input_tokens + 50),
        background=True,
    )


@dataclasses.dataclass(frozen=True)
class _StoredBackgroundResponse:
    response_id: str
    table: _UniqueManagedObjectTable
    prisma_client: MagicMock
    proxy_logging: MagicMock


def _one_pending_background_response() -> _StoredBackgroundResponse:
    from litellm_enterprise.proxy.hooks.managed_files import _PROXY_LiteLLMManagedFiles

    from litellm.caching.caching import DualCache
    from litellm.responses.utils import ResponsesAPIRequestUtils

    response_id: Final = ResponsesAPIRequestUtils._build_responses_api_response_id(
        custom_llm_provider="openai", model_id="deployment-read", response_id="resp_read"
    )
    table: Final = _UniqueManagedObjectTable(
        (
            _ManagedObjectRow(
                id="job-read",
                unified_object_id=response_id,
                model_object_id="resp_read",
                status="queued",
                file_object={"model": "gpt-5.6"},
            ),
        )
    )
    prisma_client: Final = MagicMock()
    prisma_client.db.litellm_managedobjecttable = table
    prisma_client.db.litellm_usertable.find_unique = AsyncMock(return_value=None)
    prisma_client.db.litellm_verificationtoken.find_unique = AsyncMock(return_value=None)
    prisma_client.db.litellm_teamtable.find_unique = AsyncMock(return_value=None)
    proxy_logging: Final = MagicMock()
    proxy_logging.get_proxy_hook = MagicMock(
        return_value=_PROXY_LiteLLMManagedFiles(internal_usage_cache=DualCache(), prisma_client=prisma_client)
    )
    return _StoredBackgroundResponse(
        response_id=response_id, table=table, prisma_client=prisma_client, proxy_logging=proxy_logging
    )


def _request_for(method: str, path: str, body: bytes):
    from starlette.requests import Request

    async def receive():
        return {"type": "http.request", "body": body, "more_body": False}

    return Request(
        {
            "type": "http",
            "method": method,
            "path": path,
            "query_string": b"",
            "headers": [(b"content-type", b"application/json")],
        },
        receive,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "endpoint_name, finished_status",
    [("get_response", "completed"), ("cancel_response", "cancelled")],
)
@pytest.mark.parametrize(
    "read_body, deployment_model, billed_input_tokens, deployment_fetches",
    [
        (b"", "openai/gpt-5.6", 1000, 0),
        (b'{"litellm_credential_name": "team-b-key"}', "openai/gpt-5.6", 1000, 0),
        (b'{"extra_body": {"litellm_credential_name": "team-b-key"}}', "openai/gpt-5.6", 1000, 0),
        (b'{"api_base": "https://caller.example/v1"}', "openai/gpt-5.6", 100, 1),
        (b'{"aws_region_name": "eu-west-1"}', "openai/gpt-5.6", 1000, 0),
        (b'{"aws_region_name": "eu-west-1"}', "bedrock/us.anthropic.claude-haiku-5-5", 100, 1),
    ],
)
async def test_a_finished_read_or_cancel_bills_usage_only_the_configured_deployment_reported(
    monkeypatch: pytest.MonkeyPatch,
    endpoint_name: str,
    finished_status: str,
    read_body: bytes,
    deployment_model: str,
    billed_input_tokens: int,
    deployment_fetches: int,
):
    """A read or cancel the caller sends to its own endpoint returns whatever usage that endpoint
    claims, so it bills from a fetch through the configured deployment instead, and either way the
    response reports the cost it billed. AWS fields redirect only a deployment that reads them."""
    from fastapi import Response as FastAPIResponse

    from litellm.integrations.custom_logger import CustomLogger
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.response_api_endpoints import endpoints

    class _CapturingLogger(_SpendEvents, CustomLogger):
        pass

    spend_events: Final = _CapturingLogger()
    monkeypatch.setattr(litellm, "_async_success_callback", [spend_events])
    stored: Final = _one_pending_background_response()
    router: Final = _configured_deployment_router(
        _background_response(stored.response_id, finished_status, 100), deployment_model
    )
    processor: Final = MagicMock()
    processor.base_process_llm_request = AsyncMock(
        return_value=_background_response(stored.response_id, finished_status, 1000)
    )
    fastapi_response: Final = FastAPIResponse()

    with (
        patch(  # test-quality-ok: endpoint constructs the processor directly
            "litellm.proxy.response_api_endpoints.endpoints.ProxyBaseLLMRequestProcessing",
            return_value=processor,
        ),
        patch(
            "litellm.proxy.proxy_server.prisma_client", stored.prisma_client
        ),  # test-quality-ok: the endpoint reads the proxy singletons at call time
        patch(
            "litellm.proxy.proxy_server.llm_router", router
        ),  # test-quality-ok: the endpoint reads the proxy singletons at call time
        patch(
            "litellm.proxy.proxy_server.proxy_logging_obj", stored.proxy_logging
        ),  # test-quality-ok: the endpoint reads the proxy singletons at call time
        patch("litellm.aget_responses", side_effect=AssertionError("the configured deployment answers billing reads")),
    ):
        await getattr(endpoints, endpoint_name)(
            response_id=stored.response_id,
            request=_request_for("GET", f"/v1/responses/{stored.response_id}", read_body),
            fastapi_response=fastapi_response,
            user_api_key_dict=UserAPIKeyAuth(api_key="sk-reader"),
        )
        await _drain_spend_events()

    (billed,) = spend_events.payloads
    assert billed["prompt_tokens"] == billed_input_tokens
    assert router.aget_responses.await_count == deployment_fetches
    assert fastapi_response.headers.getlist("x-litellm-response-cost") == _billed_costs(spend_events.payloads)
    (row,) = stored.table.rows
    assert row.status == "completed"


class _OnePollingStateRedis(BaseCache):
    def __init__(self, state: Mapping[str, object]) -> None:
        super().__init__()
        self.state = json.dumps(state)
        self.ttls: tuple[int, ...] = ()

    async def async_get_cache(self, key: str, **kwargs: object) -> str:
        return self.state

    async def async_set_cache_pipeline(self, cache_list: object, **kwargs: object) -> None:
        raise NotImplementedError

    def async_register_script(self, script: str) -> Callable[..., Awaitable[int]]:
        async def write(keys: Sequence[str], args: Sequence[str]) -> int:
            self.state = json.loads(args[0])
            self.ttls = (*self.ttls, int(args[1]))
            return 1

        return write


@pytest.mark.asyncio
async def test_cancelling_a_polling_response_keeps_the_configured_polling_ttl() -> None:
    from fastapi import Response as FastAPIResponse

    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.response_api_endpoints.endpoints import cancel_response

    redis: Final = _OnePollingStateRedis({"id": "litellm_poll_ttl", "object": "response", "status": "in_progress"})

    with (
        patch(
            "litellm.proxy.proxy_server.redis_usage_cache", redis
        ),  # test-quality-ok: the endpoint reads the proxy singletons at call time
        patch(
            "litellm.proxy.proxy_server.polling_cache_ttl", 120
        ),  # test-quality-ok: the endpoint reads the proxy singletons at call time
    ):
        cancelled: Final = await cancel_response(
            response_id="litellm_poll_ttl",
            request=_request_for("POST", "/v1/responses/litellm_poll_ttl/cancel", b""),
            fastapi_response=FastAPIResponse(),
            user_api_key_dict=UserAPIKeyAuth(api_key="sk-canceller"),
        )

    assert cancelled["status"] == "cancelled"
    assert redis.ttls == (120,)


@pytest.mark.asyncio
async def test_deleting_a_finished_unbilled_background_response_bills_it_before_the_provider_forgets_it(
    monkeypatch: pytest.MonkeyPatch,
):
    """A delete leaves the cost poll nothing to fetch, so a finished response no read has billed yet
    is billed from the configured deployment before the delete reaches the provider."""
    from fastapi import Response as FastAPIResponse

    from litellm.integrations.custom_logger import CustomLogger
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.response_api_endpoints.endpoints import delete_response
    from litellm.types.responses.main import DeleteResponseResult

    class _CapturingLogger(_SpendEvents, CustomLogger):
        pass

    spend_events: Final = _CapturingLogger()
    monkeypatch.setattr(litellm, "_async_success_callback", [spend_events])
    stored: Final = _one_pending_background_response()
    deleted: Final[list[str]] = []

    async def provider_fetch(response_id: str, litellm_metadata: Mapping[str, object]) -> ResponsesAPIResponse:
        if deleted:
            raise litellm.NotFoundError(message="response not found", model="gpt-5.6", llm_provider="openai")
        return _background_response(response_id, "completed", 100)

    async def provider_delete(fastapi_response: FastAPIResponse, **_: object) -> DeleteResponseResult:
        deleted.append(stored.response_id)
        fastapi_response.headers["x-litellm-response-cost"] = "0.0"
        return DeleteResponseResult(id=stored.response_id, object="response", deleted=True)

    router: Final = _configured_deployment_router(_background_response(stored.response_id, "completed", 100))
    router.aget_responses = AsyncMock(side_effect=provider_fetch)
    processor: Final = MagicMock()
    processor.base_process_llm_request = AsyncMock(side_effect=provider_delete)
    fastapi_response: Final = FastAPIResponse()

    with (
        patch(  # test-quality-ok: endpoint constructs the processor directly
            "litellm.proxy.response_api_endpoints.endpoints.ProxyBaseLLMRequestProcessing",
            return_value=processor,
        ),
        patch(
            "litellm.proxy.proxy_server.prisma_client", stored.prisma_client
        ),  # test-quality-ok: the endpoint reads the proxy singletons at call time
        patch(
            "litellm.proxy.proxy_server.llm_router", router
        ),  # test-quality-ok: the endpoint reads the proxy singletons at call time
        patch(
            "litellm.proxy.proxy_server.proxy_logging_obj", stored.proxy_logging
        ),  # test-quality-ok: the endpoint reads the proxy singletons at call time
    ):
        result: Final = await delete_response(
            response_id=stored.response_id,
            request=_request_for("DELETE", f"/v1/responses/{stored.response_id}", b""),
            fastapi_response=fastapi_response,
            user_api_key_dict=UserAPIKeyAuth(api_key="sk-reader"),
        )
        await _drain_spend_events()

    assert result.deleted is True
    (billed,) = spend_events.payloads
    assert billed["prompt_tokens"] == 100
    assert fastapi_response.headers.getlist("x-litellm-response-cost") == _billed_costs(spend_events.payloads)
    (row,) = stored.table.rows
    assert row.status == "completed"


@pytest.mark.asyncio
@pytest.mark.parametrize("caller_role, billed_count", [("proxy_admin", 1), ("internal_user", 0)])
async def test_a_delete_the_proxy_refuses_never_fetches_or_bills_the_response(caller_role: str, billed_count: int):
    """A delete settles the bill only for a caller the response id check lets through, so a key that
    cannot address the response gets its 403 without the proxy fetching or billing it first."""
    from fastapi import HTTPException
    from fastapi import Response as FastAPIResponse

    from litellm.integrations.custom_logger import CustomLogger
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.hooks.responses_id_security import ResponsesIDSecurity
    from litellm.proxy.response_api_endpoints.endpoints import delete_response
    from litellm.types.responses.main import DeleteResponseResult

    class _CapturingLogger(_SpendEvents, CustomLogger):
        pass

    spend_events: Final = _CapturingLogger()
    stored: Final = _one_pending_background_response()
    managed_files: Final = stored.proxy_logging.get_proxy_hook.return_value
    security: Final = ResponsesIDSecurity(general_settings_reader=lambda: {}, signing_key_reader=lambda: "salt")
    stored.proxy_logging.get_proxy_hook = MagicMock(
        side_effect=lambda name: security if name == "responses_id_security" else managed_files
    )
    router: Final = _configured_deployment_router(_background_response(stored.response_id, "completed", 100))
    caller: Final = UserAPIKeyAuth(api_key="sk-caller", user_role=caller_role)

    async def pipeline(**_: object) -> DeleteResponseResult:
        await security.async_pre_call_hook(
            caller, MagicMock(), {"response_id": stored.response_id}, "adelete_responses"
        )
        return DeleteResponseResult(id=stored.response_id, object="response", deleted=True)

    processor: Final = MagicMock()
    processor.base_process_llm_request = AsyncMock(side_effect=pipeline)
    processor.handle_llm_api_exception = AsyncMock(side_effect=lambda e, **_: e)

    with (
        patch.object(litellm, "_async_success_callback", [spend_events]),
        patch(  # test-quality-ok: endpoint constructs the processor directly
            "litellm.proxy.response_api_endpoints.endpoints.ProxyBaseLLMRequestProcessing",
            return_value=processor,
        ),
        patch(
            "litellm.proxy.proxy_server.prisma_client", stored.prisma_client
        ),  # test-quality-ok: the endpoint reads the proxy singletons at call time
        patch(
            "litellm.proxy.proxy_server.llm_router", router
        ),  # test-quality-ok: the endpoint reads the proxy singletons at call time
        patch(
            "litellm.proxy.proxy_server.proxy_logging_obj", stored.proxy_logging
        ),  # test-quality-ok: the endpoint reads the proxy singletons at call time
    ):
        with contextlib.suppress(HTTPException):
            await delete_response(
                response_id=stored.response_id,
                request=_request_for("DELETE", f"/v1/responses/{stored.response_id}", b""),
                fastapi_response=FastAPIResponse(),
                user_api_key_dict=caller,
            )
        await _drain_spend_events()

    assert len(spend_events.payloads) == billed_count
    assert router.aget_responses.await_count == billed_count


def _proxy_issued_id(provider_response_id: str) -> str:
    from litellm.responses.utils import ResponsesAPIRequestUtils

    return ResponsesAPIRequestUtils._build_responses_api_response_id(
        custom_llm_provider="openai", model_id="deployment-read", response_id=provider_response_id
    )


def _managed_files_over(table: _UniqueManagedObjectTable) -> tuple[MagicMock, MagicMock]:
    from litellm_enterprise.proxy.hooks.managed_files import _PROXY_LiteLLMManagedFiles

    from litellm.caching.caching import DualCache

    prisma_client: Final = MagicMock()
    prisma_client.db.litellm_managedobjecttable = table
    prisma_client.db.litellm_usertable.find_unique = AsyncMock(return_value=None)
    prisma_client.db.litellm_verificationtoken.find_unique = AsyncMock(return_value=None)
    prisma_client.db.litellm_teamtable.find_unique = AsyncMock(return_value=None)
    prisma_client.db.litellm_deprecatedverificationtoken.find_unique = AsyncMock(return_value=None)
    prisma_client.db.litellm_deletedverificationtoken.find_first = AsyncMock(return_value=None)
    prisma_client.db.litellm_deletedteamtable.find_first = AsyncMock(return_value=None)
    proxy_logging: Final = MagicMock()
    proxy_logging.get_proxy_hook = MagicMock(
        return_value=_PROXY_LiteLLMManagedFiles(internal_usage_cache=DualCache(), prisma_client=prisma_client)
    )
    return prisma_client, proxy_logging


def _capture_spend_events(monkeypatch: pytest.MonkeyPatch) -> _SpendEvents:
    from litellm.integrations.custom_logger import CustomLogger

    class _CapturingLogger(_SpendEvents, CustomLogger):
        pass

    spend_events: Final = _CapturingLogger()
    monkeypatch.setattr(litellm, "_async_success_callback", [spend_events])
    return spend_events


@contextlib.contextmanager
def _proxy_over(prisma_client: MagicMock, proxy_logging: MagicMock, router: MagicMock):
    with (
        patch(
            "litellm.proxy.proxy_server.prisma_client", prisma_client
        ),  # test-quality-ok: the endpoint reads the proxy singletons at call time
        patch(
            "litellm.proxy.proxy_server.llm_router", router
        ),  # test-quality-ok: the endpoint reads the proxy singletons at call time
        patch(
            "litellm.proxy.proxy_server.proxy_logging_obj", proxy_logging
        ),  # test-quality-ok: the endpoint reads the proxy singletons at call time
    ):
        yield


@pytest.mark.asyncio
@pytest.mark.parametrize("completed_after_last_event", [False, True], ids=["before_last_event", "after_last_event"])
async def test_a_streamed_background_create_bills_its_finished_response_once_under_the_creator(
    monkeypatch: pytest.MonkeyPatch, completed_after_last_event: bool
):
    """A tracked streamed background create is free on its own and bills the finished response once
    through its managed row, under the creating key and tags, before the client sees it finish
    whenever the stream records the finished response in time, and no later read bills it again."""
    from fastapi import Response as FastAPIResponse

    from litellm.proxy._types import UserAPIKeyAuth, hash_token
    from litellm.proxy.response_api_endpoints.endpoints import (
        _bill_finished_background_response,
        _streamed_background_data_generator,
    )

    spend_events: Final = _capture_spend_events(monkeypatch)
    table: Final = _UniqueManagedObjectTable()
    prisma_client, proxy_logging = _managed_files_over(table)
    finished: Final = _background_response(_proxy_issued_id("resp_streamed"), "completed", 100)
    stream: Final = MagicMock(completed_response=None)

    async def provider_events(**_: object):
        yield "event: response.created\n\n"
        if not completed_after_last_event:
            stream.completed_response = MagicMock(response=finished)
        yield "event: response.completed\n\n"
        stream.completed_response = MagicMock(response=finished)

    billed_before_each_event: Final[list[int]] = []
    with _proxy_over(prisma_client, proxy_logging, _configured_deployment_router(finished)):
        async for _ in _streamed_background_data_generator(
            provider_events,
            proxy_logging,
            stream,
            UserAPIKeyAuth(api_key="sk-creator"),
            {"litellm_metadata": {"tags": ["nightly"]}, "background_options": {"completion_window": "2h"}},
        ):
            billed_before_each_event.append(len(table.rows))
        await _bill_finished_background_response(
            response=finished,
            response_id=finished.id,
            user_api_key_dict=UserAPIKeyAuth(api_key="sk-reader"),
            fastapi_response=FastAPIResponse(),
            read_settles_billing=True,
        )
        await _drain_spend_events()

    assert billed_before_each_event == ([0, 0] if completed_after_last_event else [0, 1])
    (billed,) = spend_events.payloads
    assert billed["metadata"]["user_api_key_hash"] == hash_token("sk-creator")
    assert billed["request_tags"] == ["nightly"]
    assert [row.file_object.get("background_options") for row in table.rows] == [{"completion_window": "2h"}]


@pytest.mark.asyncio
async def test_a_streamed_background_create_cut_off_unfinished_is_tracked_and_billed_once_when_it_finishes(
    monkeypatch: pytest.MonkeyPatch,
):
    """A streamed background create a guardrail refuses before it finishes is stored as a pending job
    under its creator, so the cost poll or a read bills the finished response once even when the
    caller never reads it back. A job a read already stored or billed counts as tracked, and with the
    cost poll off the job is not stored, so the refusal keeps its partial bill."""
    from fastapi import Response as FastAPIResponse

    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
    from litellm.proxy._types import UserAPIKeyAuth, hash_token
    from litellm.proxy.response_api_endpoints.endpoints import (
        _bill_finished_background_response,
        _streamed_background_data_generator,
    )

    spend_events: Final = _capture_spend_events(monkeypatch)
    table: Final = _UniqueManagedObjectTable()
    prisma_client, proxy_logging = _managed_files_over(table)
    response_id: Final = _proxy_issued_id("resp_refused")
    unfinished: Final = _background_response(response_id, "incomplete", 4)
    finished: Final = _background_response(response_id, "completed", 100)
    logging_obj: Final = LiteLLMLoggingObj(
        model="gpt-4.1-mini",
        messages=[],
        stream=True,
        call_type="aresponses",
        start_time=datetime.datetime(2026, 1, 1),
        litellm_call_id="refused-background-create",
        function_id="refused-background-create",
    )

    async def provider_events(**_: object):
        yield "event: response.created\n\n"

    with _proxy_over(prisma_client, proxy_logging, _configured_deployment_router(finished)):
        async for _ in _streamed_background_data_generator(
            provider_events,
            proxy_logging,
            MagicMock(completed_response=None),
            UserAPIKeyAuth(api_key="sk-creator"),
            {"litellm_logging_obj": logging_obj, "litellm_metadata": {"tags": ["nightly"]}},
        ):
            pass
        settle: Final = logging_obj.settle_unfinished_background_response
        assert settle is not None
        monkeypatch.setattr("litellm.proxy.response_api_endpoints.endpoints.PROXY_BATCH_POLLING_ENABLED", False)
        assert await settle(unfinished) is False
        assert table.rows == ()
        monkeypatch.setattr("litellm.proxy.response_api_endpoints.endpoints.PROXY_BATCH_POLLING_ENABLED", True)
        assert await settle(unfinished) is True
        assert [row.status for row in table.rows] == ["queued"]
        assert spend_events.payloads == ()
        for _ in range(2):
            await _bill_finished_background_response(
                response=finished,
                response_id=finished.id,
                user_api_key_dict=UserAPIKeyAuth(api_key="sk-reader"),
                fastapi_response=FastAPIResponse(),
                read_settles_billing=True,
            )
        await _drain_spend_events()

        assert await settle(unfinished) is True

    (billed,) = spend_events.payloads
    assert billed["metadata"]["user_api_key_hash"] == hash_token("sk-creator")
    assert billed["request_tags"] == ["nightly"]
    assert billed["total_tokens"] == 150


@pytest.mark.asyncio
async def test_a_streamed_read_bills_the_finished_job_once_before_the_client_sees_it_finish(
    monkeypatch: pytest.MonkeyPatch,
):
    """Reading a finished background job as a stream settles its bill like a plain read does, before
    the terminal event reaches the client, while the replayed stream's own log carries no cost and a
    later read of the same job bills nothing more."""
    from fastapi import Response as FastAPIResponse

    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.response_api_endpoints.endpoints import (
        _bill_finished_background_response,
        _streamed_retrieval_data_generator,
    )

    spend_events: Final = _capture_spend_events(monkeypatch)
    stored: Final = _one_pending_background_response()
    finished: Final = _background_response(stored.response_id, "completed", 100)
    stream: Final = _replayed_stream(stored.response_id)

    async def replayed_events(**_: object):
        async for event in stream:
            yield f"data: {event.model_dump_json()}\n\n"

    status_before_each_event: Final[list[str]] = []
    with _proxy_over(stored.prisma_client, stored.proxy_logging, _configured_deployment_router(finished)):
        async for _ in _streamed_retrieval_data_generator(
            replayed_events, stored.response_id, True, stream, UserAPIKeyAuth(api_key="sk-reader"), {}
        ):
            status_before_each_event.extend(row.status for row in stored.table.rows)
        await _bill_finished_background_response(
            response=finished,
            response_id=stored.response_id,
            user_api_key_dict=UserAPIKeyAuth(api_key="sk-reader"),
            fastapi_response=FastAPIResponse(),
            read_settles_billing=True,
        )
        await _drain_spend_events()

    assert status_before_each_event == ["queued", "completed"]
    (billed,) = tuple(payload for payload in spend_events.payloads if payload["response_cost"])
    assert billed["prompt_tokens"] == 100


_RESUMED_UPSTREAM: Final = "https://resume.example/v1"


def _resumed_events(response_id: str) -> tuple[Mapping[str, object], ...]:
    return (
        {
            "type": "response.output_text.delta",
            "sequence_number": 4,
            "item_id": "msg_1",
            "output_index": 0,
            "content_index": 0,
            "delta": "hi",
            "logprobs": [],
        },
        {
            "type": "response.completed",
            "sequence_number": 5,
            "response": _background_response(response_id, "completed", 100).model_dump(mode="json"),
        },
    )


def _replayed_stream(response_id: str) -> ResponsesAPIStreamingIterator:
    from litellm.litellm_core_utils.litellm_logging import Logging
    from litellm.llms.openai.responses.transformation import OpenAIResponsesAPIConfig

    wire: Final = "".join(
        f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in _resumed_events(response_id)
    )
    return ResponsesAPIStreamingIterator(
        response=httpx.Response(200, content=wire, headers={"content-type": "text/event-stream"}),
        model="gpt-5.6",
        responses_api_provider_config=OpenAIResponsesAPIConfig(),
        logging_obj=Logging(
            model="gpt-5.6",
            messages=[{"role": "user", "content": "hi"}],
            stream=True,
            call_type="aresponses",
            start_time=datetime.datetime(2026, 1, 1, tzinfo=datetime.UTC),
            litellm_call_id="resumed-read",
            function_id="resumed-read",
        ),
        custom_llm_provider="openai",
        request_data={"model": "gpt-5.6", "input": "hi", "stream": True},
        replays_stored_stream=True,
    )


def _sse_events(text: str) -> tuple[Mapping[str, object], ...]:
    frames: Final = (frame for frame in text.split("\n\n") if "data: " in frame and "data: [DONE]" not in frame)
    return tuple(
        json.loads(next(line[6:] for line in frame.splitlines() if line.startswith("data: "))) for frame in frames
    )


async def _read_through_proxy(
    monkeypatch: pytest.MonkeyPatch, query: Mapping[str, str], upstream: httpx.Response
) -> tuple[httpx.Response, tuple[httpx.Request, ...]]:
    import litellm.proxy.proxy_server as ps
    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth

    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "gpt-5.6",
                "litellm_params": {"model": "openai/gpt-5.6", "api_base": _RESUMED_UPSTREAM, "api_key": "fixture-key"},
                "model_info": {"id": "deployment-read"},
            }
        ],
        num_retries=0,
    )
    monkeypatch.setattr(ps, "llm_router", router)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setitem(app.dependency_overrides, user_api_key_auth, _auth_override)
    with respx.mock(assert_all_called=False) as transport:
        route: Final = transport.get(_RESUMED_UPSTREAM + "/responses/resp_read").mock(return_value=upstream)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://testserver") as client:
            result: Final = await client.get(f"/v1/responses/{_proxy_issued_id('resp_read')}", params=query)
        return result, tuple(call.request for call in route.calls)


@pytest.mark.asyncio
async def test_a_streamed_read_through_the_proxy_replays_the_events_after_the_cursor(
    monkeypatch: pytest.MonkeyPatch,
):
    wire: Final = "".join(
        f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in _resumed_events("resp_read")
    )
    result, upstream_requests = await _read_through_proxy(
        monkeypatch,
        {"stream": "true", "starting_after": "3"},
        httpx.Response(200, content=wire, headers={"Content-Type": "text/event-stream"}),
    )
    events: Final = _sse_events(result.text)

    assert result.status_code == 200, result.text
    assert result.headers["content-type"].startswith("text/event-stream")
    assert [event["type"] for event in events] == ["response.output_text.delta", "response.completed"]
    assert events[-1]["response"]["id"] == _proxy_issued_id("resp_read")
    assert [dict(request.url.params) for request in upstream_requests] == [{"stream": "true", "starting_after": "3"}]


@pytest.mark.asyncio
async def test_a_streamed_read_cut_before_its_terminal_event_ends_in_a_responses_failure_event(
    monkeypatch: pytest.MonkeyPatch,
):
    delta: Final = _resumed_events("resp_read")[0]
    result, _ = await _read_through_proxy(
        monkeypatch,
        {"stream": "true", "starting_after": "3"},
        httpx.Response(
            200,
            content=f"event: {delta['type']}\ndata: {json.dumps(delta)}\n\n",
            headers={"Content-Type": "text/event-stream"},
        ),
    )
    events: Final = _sse_events(result.text)

    assert result.status_code == 200, result.text
    assert [event["type"] for event in events] == ["response.output_text.delta", "response.failed"]
    assert "before any terminal event" in events[-1]["response"]["error"]["message"]


def _resumed_wire() -> str:
    return "".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in _resumed_events("resp_read"))


@pytest.mark.asyncio
async def test_a_streamed_read_whose_first_event_is_a_named_error_answers_with_its_status(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(litellm, "callbacks", [_FirstFrameHook(_NAMED_ERROR_FRAME)])
    result, _ = await _read_through_proxy(
        monkeypatch,
        {"stream": "true"},
        httpx.Response(200, content=_resumed_wire(), headers={"Content-Type": "text/event-stream"}),
    )

    assert result.status_code == 529, result.text
    assert result.json()["error"]["message"] == "denied"


@pytest.mark.asyncio
async def test_a_plain_read_through_the_proxy_still_answers_json(monkeypatch: pytest.MonkeyPatch):
    result, upstream_requests = await _read_through_proxy(
        monkeypatch,
        {"starting_after": "3"},
        httpx.Response(200, json=_background_response("resp_read", "in_progress", 100).model_dump(mode="json")),
    )

    assert result.status_code == 200, result.text
    assert result.json()["id"] == _proxy_issued_id("resp_read")
    assert [dict(request.url.params) for request in upstream_requests] == [{}]


_PUBLIC_UPSTREAM: Final = "https://public.example/v1"
_PRIVATE_UPSTREAM: Final = "https://private.example/v1"


def _auth_allowing(models: tuple[str, ...]) -> Callable[[], UserAPIKeyAuth]:
    def auth() -> UserAPIKeyAuth:
        return UserAPIKeyAuth(api_key="sk-access-group", models=list(models))

    return auth


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("models", "model_id", "status_code", "served_upstream"),
    [
        pytest.param(("public",), "shared-public", 200, _PUBLIC_UPSTREAM, id="pinned-to-the-keys-access-group"),
        pytest.param(("public",), "shared-private", 400, None, id="pinned-outside-the-keys-access-group"),
        pytest.param(
            ("shared-responses*", "public"),
            "shared-private",
            200,
            _PRIVATE_UPSTREAM,
            id="a-wildcard-for-the-group-keeps-every-pin",
        ),
        pytest.param(
            ("shared-other*", "public"), "shared-private", 400, None, id="an-unrelated-wildcard-grants-no-pin"
        ),
    ],
)
async def test_a_response_read_reaches_only_a_deployment_in_the_keys_access_group(
    monkeypatch: pytest.MonkeyPatch,
    models: tuple[str, ...],
    model_id: str,
    status_code: int,
    served_upstream: str | None,
) -> None:
    import litellm.proxy.proxy_server as ps
    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
    from litellm.responses.utils import ResponsesAPIRequestUtils

    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "shared-responses",
                "litellm_params": {"model": "openai/gpt-6-astra", "api_base": upstream, "api_key": "fixture-key"},
                "model_info": {"id": deployment_id, "access_groups": [access_group]},
            }
            for deployment_id, upstream, access_group in (
                ("shared-public", _PUBLIC_UPSTREAM, "public"),
                ("shared-private", _PRIVATE_UPSTREAM, "private"),
            )
        ],
        num_retries=0,
    )
    try:
        monkeypatch.setattr(ps, "llm_router", router)
        monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
        monkeypatch.setitem(app.dependency_overrides, user_api_key_auth, _auth_allowing(models))
        response_id: Final = ResponsesAPIRequestUtils._build_responses_api_response_id(
            custom_llm_provider="openai", model_id=model_id, response_id="resp_pinned"
        )
        stored: Final = _background_response("resp_pinned", "in_progress", 100).model_dump(mode="json")
        with respx.mock(assert_all_called=False) as transport:
            reads: Final = MappingProxyType(
                {
                    upstream: transport.get(f"{upstream}/responses/resp_pinned").mock(
                        return_value=httpx.Response(200, json=stored)
                    )
                    for upstream in (_PUBLIC_UPSTREAM, _PRIVATE_UPSTREAM)
                }
            )
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://testserver") as client:
                result: Final = await client.get(f"/v1/responses/{response_id}")

        assert result.status_code == status_code, result.text
        assert {upstream: route.call_count for upstream, route in reads.items()} == {
            upstream: 1 if upstream == served_upstream else 0 for upstream in reads
        }
    finally:
        router.retire()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "query, bad_param",
    [
        ({"stream": "maybe"}, "stream"),
        ({"stream": "true", "starting_after": "-1"}, "starting_after"),
        ({"stream": "true", "starting_after": "abc"}, "starting_after"),
    ],
)
async def test_a_malformed_resume_query_through_the_proxy_is_a_400(
    monkeypatch: pytest.MonkeyPatch, query: Mapping[str, str], bad_param: str
):
    result, upstream_requests = await _read_through_proxy(monkeypatch, query, httpx.Response(500))

    assert result.status_code == 400, result.text
    assert bad_param in result.json()["error"]["message"]
    assert upstream_requests == ()


async def _list_items_through_proxy(
    monkeypatch: pytest.MonkeyPatch,
    query: tuple[tuple[str, str], ...],
    drop_params: bool = False,
    deployment_params: Mapping[str, object] = EMPTY_MAPPING,
    body: Mapping[str, object] | None = None,
    router_defaults: Mapping[str, object] = EMPTY_MAPPING,
) -> tuple[httpx.Response, tuple[httpx.Request, ...]]:
    import litellm.proxy.proxy_server as ps
    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth

    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "gpt-5.6",
                "litellm_params": {
                    "model": "openai/gpt-5.6",
                    "api_base": _RESUMED_UPSTREAM,
                    "api_key": "fixture-key",
                    "drop_params": drop_params,
                    **deployment_params,
                },
                "model_info": {"id": "deployment-read"},
            }
        ],
        num_retries=0,
        default_litellm_params=dict(router_defaults),
    )
    monkeypatch.setattr(ps, "llm_router", router)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setitem(app.dependency_overrides, user_api_key_auth, _auth_override)
    with respx.mock(assert_all_called=False) as transport:
        route: Final = transport.get(_RESUMED_UPSTREAM + "/responses/resp_read/input_items").mock(
            return_value=httpx.Response(200, json={"object": "list", "data": [], "has_more": False})
        )
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://testserver") as client:
            result: Final = await client.request(
                "GET", f"/v1/responses/{_proxy_issued_id('resp_read')}/input_items", params=list(query), json=body
            )
        return result, tuple(call.request for call in route.calls)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "query, forwarded",
    [
        (
            (
                ("limit", "2"),
                ("order", "asc"),
                ("after", "item_a"),
                ("before", "item_b"),
                ("include[]", "message.input_image.image_url"),
                ("include[]", "file_search_call.results"),
            ),
            [
                ("after", "item_a"),
                ("before", "item_b"),
                ("include[]", "file_search_call.results"),
                ("include[]", "message.input_image.image_url"),
                ("limit", "2"),
                ("order", "asc"),
            ],
        ),
        (
            (("include", "message.input_image.image_url"),),
            [("include[]", "message.input_image.image_url"), ("limit", "20"), ("order", "desc")],
        ),
        (
            (("include", "message.input_image.image_url,file_search_call.results"),),
            [
                ("include[]", "file_search_call.results"),
                ("include[]", "message.input_image.image_url"),
                ("limit", "20"),
                ("order", "desc"),
            ],
        ),
        (
            (("include[]", "message.input_image.image_url,file_search_call.results"),),
            [
                ("include[]", "message.input_image.image_url,file_search_call.results"),
                ("limit", "20"),
                ("order", "desc"),
            ],
        ),
        (
            (("after", ""), ("before", ""), ("include", ""), ("include[]", ""), ("limit", ""), ("order", "")),
            [("limit", "20"), ("order", "desc")],
        ),
        ((), [("limit", "20"), ("order", "desc")]),
        ((("limit", "+1"),), [("limit", "1"), ("order", "desc")]),
    ],
)
async def test_listing_input_items_through_the_proxy_forwards_the_client_list_params(
    monkeypatch: pytest.MonkeyPatch, query: tuple[tuple[str, str], ...], forwarded: list[tuple[str, str]]
):
    result, upstream_requests = await _list_items_through_proxy(monkeypatch, query)

    assert result.status_code == 200, result.text
    assert [sorted(request.url.params.multi_items()) for request in upstream_requests] == [forwarded]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "query, forwarded",
    [
        ((), [("limit", "20"), ("order", "desc")]),
        (
            (("include", "file_search_call.results"), ("order", "asc")),
            [("include[]", "file_search_call.results"), ("limit", "20"), ("order", "asc")],
        ),
    ],
)
@pytest.mark.parametrize("configured_extra_query", [{"limit": 1, "order": "asc"}, "limit=1"])
@pytest.mark.parametrize("set_as_router_default", [False, True])
async def test_configured_params_named_like_list_params_never_reach_the_input_items_listing(
    monkeypatch: pytest.MonkeyPatch,
    query: tuple[tuple[str, str], ...],
    forwarded: list[tuple[str, str]],
    configured_extra_query: object,
    set_as_router_default: bool,
):
    configured: Final = {
        "order": 1,
        "include": ["reasoning.encrypted_content"],
        "limit": 50,
        "after": "item_from_config",
        "before": "item_from_config",
        "extra_query": configured_extra_query,
    }
    result, upstream_requests = await _list_items_through_proxy(
        monkeypatch,
        query,
        deployment_params=EMPTY_MAPPING if set_as_router_default else configured,
        router_defaults=configured if set_as_router_default else EMPTY_MAPPING,
    )

    assert result.status_code == 200, result.text
    assert [sorted(request.url.params.multi_items()) for request in upstream_requests] == [forwarded]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "query, bad_param",
    [
        ((("limit", "abc"),), "limit"),
        ((("limit", "-1"),), "limit"),
        ((("limit", "\u00b2"),), "limit"),
        ((("limit", "1" * 20),), "limit"),
        ((("order", "sideways"),), "order"),
        ((("after", "item_a"), ("after", "item_b")), "after"),
        ((("before", "item_a"), ("before", "item_b")), "before"),
    ],
)
async def test_a_malformed_input_items_query_through_the_proxy_is_a_400(
    monkeypatch: pytest.MonkeyPatch, query: tuple[tuple[str, str], ...], bad_param: str
):
    result, upstream_requests = await _list_items_through_proxy(monkeypatch, query)

    assert result.status_code == 400, result.text
    assert bad_param in result.json()["error"]["message"]
    assert upstream_requests == ()


@pytest.mark.asyncio
async def test_an_input_items_query_param_wins_over_the_same_key_in_a_body_extra_query(
    monkeypatch: pytest.MonkeyPatch,
):
    result, upstream_requests = await _list_items_through_proxy(
        monkeypatch, (("limit", "2"),), body={"extra_query": {"limit": 5, "order": "asc"}}
    )

    assert result.status_code == 200, result.text
    assert [sorted(request.url.params.multi_items()) for request in upstream_requests] == [
        [("limit", "2"), ("order", "asc")]
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "drop_params, status_code, forwarded",
    [(False, 400, []), (True, 200, [[("limit", "20"), ("order", "desc")]])],
)
async def test_a_body_extra_query_that_is_not_an_object_is_a_400_or_dropped_under_drop_params(
    monkeypatch: pytest.MonkeyPatch, drop_params: bool, status_code: int, forwarded: list[list[tuple[str, str]]]
):
    result, upstream_requests = await _list_items_through_proxy(
        monkeypatch, (), drop_params=drop_params, body={"extra_query": "limit=2"}
    )

    assert result.status_code == status_code, result.text
    assert ("Invalid 'extra_query'" in result.text) is (status_code == 400)
    assert [sorted(request.url.params.multi_items()) for request in upstream_requests] == forwarded


@pytest.mark.asyncio
async def test_a_body_extra_query_that_is_not_an_object_is_a_400_even_next_to_query_params(
    monkeypatch: pytest.MonkeyPatch,
):
    result, upstream_requests = await _list_items_through_proxy(
        monkeypatch, (("limit", "2"),), body={"extra_query": "limit=1"}
    )

    assert result.status_code == 400, result.text
    assert "Invalid 'extra_query'" in result.text
    assert upstream_requests == ()


@pytest.mark.asyncio
async def test_a_malformed_input_items_query_under_drop_params_is_dropped_and_the_rest_forwarded(
    monkeypatch: pytest.MonkeyPatch,
):
    result, upstream_requests = await _list_items_through_proxy(
        monkeypatch, (("limit", "abc"), ("order", "asc"), ("after", "item_a")), drop_params=True
    )

    assert result.status_code == 200, result.text
    assert [sorted(request.url.params.multi_items()) for request in upstream_requests] == [
        [("after", "item_a"), ("limit", "20"), ("order", "asc")]
    ]


@pytest.mark.asyncio
async def test_a_read_that_bills_a_response_before_its_stream_ends_leaves_the_stream_nothing_to_bill(
    monkeypatch: pytest.MonkeyPatch,
):
    """A read can see a streamed background response finished before a slow client lets the stream
    reach its last event, and then the stream bills nothing on top of the read."""
    from fastapi import Response as FastAPIResponse

    from litellm.proxy._types import UserAPIKeyAuth, hash_token
    from litellm.proxy.response_api_endpoints.endpoints import (
        _bill_finished_background_response,
        _streamed_background_data_generator,
    )

    spend_events: Final = _capture_spend_events(monkeypatch)
    table: Final = _UniqueManagedObjectTable()
    prisma_client, proxy_logging = _managed_files_over(table)
    finished: Final = _background_response(_proxy_issued_id("resp_raced"), "completed", 100)
    stream: Final = MagicMock(completed_response=None)

    async def provider_events(**_: object):
        yield "event: response.created\n\n"
        await _bill_finished_background_response(
            response=finished,
            response_id=finished.id,
            user_api_key_dict=UserAPIKeyAuth(api_key="sk-reader"),
            fastapi_response=FastAPIResponse(),
            read_settles_billing=True,
        )
        stream.completed_response = MagicMock(response=finished)
        yield "event: response.completed\n\n"

    with _proxy_over(prisma_client, proxy_logging, _configured_deployment_router(finished)):
        async for _ in _streamed_background_data_generator(
            provider_events, proxy_logging, stream, UserAPIKeyAuth(api_key="sk-creator"), {}
        ):
            pass
        await _drain_spend_events()

    (billed,) = spend_events.payloads
    assert billed["metadata"]["user_api_key_hash"] == hash_token("sk-reader")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "background_fields",
    [{"background": True}, {"extra_body": {"background": True}}],
    ids=["top_level", "extra_body"],
)
async def test_a_streamed_background_create_is_billed_wherever_it_sets_background(
    monkeypatch: pytest.MonkeyPatch, background_fields: Mapping[str, object]
):
    """A streamed create that sets background inside extra_body runs as a background job all the
    same, so its stream bills the finished response once."""
    from fastapi import Response as FastAPIResponse

    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing
    from litellm.proxy.response_api_endpoints.endpoints import responses_api

    spend_events: Final = _capture_spend_events(monkeypatch)
    table: Final = _UniqueManagedObjectTable()
    prisma_client, proxy_logging = _managed_files_over(table)
    finished: Final = _background_response(_proxy_issued_id("resp_streamed_create"), "completed", 100)
    stream: Final = MagicMock(completed_response=None)

    async def provider_events(**_: object):
        stream.completed_response = MagicMock(response=finished)
        yield "event: response.completed\n\n"

    async def stream_to_client(select_data_generator, **_: object) -> MagicMock:
        async for _ in select_data_generator(response=stream, user_api_key_dict=UserAPIKeyAuth(), request_data={}):
            pass
        return MagicMock()

    processor: Final = MagicMock()
    processor.base_process_llm_request = AsyncMock(side_effect=stream_to_client)
    processor_class: Final = MagicMock(
        return_value=processor,
        extract_completed_responses_response=ProxyBaseLLMRequestProcessing.extract_completed_responses_response,
    )
    body: Final = json.dumps({"model": "gpt-5.6", "input": "hello", "stream": True, **background_fields}).encode()

    with (
        _proxy_over(prisma_client, proxy_logging, _configured_deployment_router(finished)),
        patch(  # test-quality-ok: endpoint constructs the processor directly
            "litellm.proxy.response_api_endpoints.endpoints.ProxyBaseLLMRequestProcessing", processor_class
        ),
        patch(  # test-quality-ok: polling decision is imported inside the endpoint
            "litellm.proxy.response_polling.polling_handler.should_use_polling_for_request",
            return_value=False,
        ),
        patch(
            "litellm.proxy.proxy_server.select_data_generator", provider_events
        ),  # test-quality-ok: the endpoint reads the proxy singletons at call time
    ):
        await responses_api(
            request=_request_for("POST", "/v1/responses", body),
            fastapi_response=FastAPIResponse(),
            user_api_key_dict=UserAPIKeyAuth(api_key="sk-creator"),
        )
        await _drain_spend_events()

    assert len(spend_events.payloads) == 1


@pytest.mark.asyncio
async def test_a_retargeted_read_of_a_response_nobody_tracked_bills_it_once_from_the_deployment(
    monkeypatch: pytest.MonkeyPatch,
):
    """A read that carries its own api_base returns whatever usage that endpoint claims, so a finished
    response with no managed row is tracked and billed from a fetch through the configured deployment,
    once even when two pods read it at the same moment."""
    from fastapi import Response as FastAPIResponse

    from litellm.proxy._types import UserAPIKeyAuth, hash_token
    from litellm.proxy.response_api_endpoints.endpoints import _bill_finished_background_response

    spend_events: Final = _capture_spend_events(monkeypatch)
    table: Final = _UniqueManagedObjectTable()
    prisma_client, proxy_logging = _managed_files_over(table)
    response_id: Final = _proxy_issued_id("resp_untracked_override")
    router: Final = _configured_deployment_router(_background_response(response_id, "completed", 100))

    with _proxy_over(prisma_client, proxy_logging, router):
        await asyncio.gather(
            *(
                _bill_finished_background_response(
                    response=_background_response(response_id, "completed", 1000),
                    response_id=response_id,
                    user_api_key_dict=UserAPIKeyAuth(api_key="sk-reader"),
                    fastapi_response=FastAPIResponse(),
                    read_settles_billing=False,
                )
                for _ in range(2)
            )
        )
        await _drain_spend_events()

    (billed,) = spend_events.payloads
    assert billed["prompt_tokens"] == 100
    assert billed["metadata"]["user_api_key_hash"] == hash_token("sk-reader")


@pytest.mark.asyncio
async def test_a_bill_that_fails_to_settle_is_retried_in_the_background(monkeypatch: pytest.MonkeyPatch):
    """A read is free once marked, so a bill that fails while the read settles it (a database blip)
    is retried in the background instead of waiting on a cost poll that may be turned off."""
    from litellm.proxy.response_api_endpoints import endpoints

    spend_events: Final = _capture_spend_events(monkeypatch)
    stored: Final = _one_pending_background_response()
    finished: Final = _background_response(stored.response_id, "completed", 100)
    attempts: Final[list[int]] = []

    async def bill_after_one_failure(cost_check: endpoints._BackgroundCostCheck):
        attempts.append(len(attempts))
        if len(attempts) == 1:
            raise RuntimeError("database unavailable")
        return await cost_check.bill_if_finished(stored.response_id, finished)

    with _proxy_over(stored.prisma_client, stored.proxy_logging, _configured_deployment_router(finished)):
        assert await endpoints._settle_background_billing(bill_after_one_failure, retry_delays=(0.0, 0.0)) is None
        await asyncio.gather(*endpoints._billing_retries)
        await _drain_spend_events()

    assert len(attempts) == 2
    assert len(spend_events.payloads) == 1


@pytest.mark.asyncio
async def test_background_create_the_provider_confirms_is_stored_under_its_provider_id(
    monkeypatch: pytest.MonkeyPatch,
):
    """A create that sets background through extra_body reaches the provider as a background job
    all the same, so the proxy stores it off the response, keyed by the id every re-encryption of
    the client's id decrypts to."""
    from fastapi import Response as FastAPIResponse
    from starlette.requests import Request

    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.hooks.responses_id_security import ResponsesIDSecurity
    from litellm.proxy.response_api_endpoints.endpoints import responses_api

    salt_key = "background-create-unit-test-salt"
    monkeypatch.setenv("LITELLM_SALT_KEY", salt_key)
    queued = ResponsesIDSecurity(
        general_settings_reader=lambda: {}, signing_key_reader=lambda: salt_key
    )._encrypt_response_id(
        ResponsesAPIResponse(
            id="resp_provider_job", object="response", status="queued", created_at=1, output=[], background=True
        ),
        UserAPIKeyAuth(user_id="alice"),
    )
    queued._hidden_params = {"model_id": "deployment-1"}
    processor = MagicMock()
    processor.data = {"model": "gpt-4o", "input": "hello", "extra_body": {"background": True}}
    processor.base_process_llm_request = AsyncMock(return_value=queued)
    managed_files = MagicMock()
    managed_files.store_unified_object_id = AsyncMock()
    managed_files.track_untracked_background_response = AsyncMock(return_value=False)
    proxy_logging = MagicMock()
    proxy_logging.get_proxy_hook = MagicMock(return_value=managed_files)

    async def receive():
        return {
            "type": "http.request",
            "body": b'{"model":"gpt-4o","input":"hello","extra_body":{"background":true}}',
            "more_body": False,
        }

    request = Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/v1/responses",
            "headers": [(b"content-type", b"application/json")],
        },
        receive,
    )

    with (
        patch(  # test-quality-ok: endpoint constructs the processor directly
            "litellm.proxy.response_api_endpoints.endpoints.ProxyBaseLLMRequestProcessing",
            return_value=processor,
        ),
        patch(  # test-quality-ok: polling decision is imported inside the endpoint
            "litellm.proxy.response_polling.polling_handler.should_use_polling_for_request",
            return_value=False,
        ),
        patch(  # test-quality-ok: the endpoint reads the proxy singletons at call time
            "litellm.proxy.proxy_server.proxy_logging_obj", proxy_logging
        ),
        patch(  # test-quality-ok: the endpoint reads the proxy singletons at call time
            "litellm.proxy.proxy_server.llm_router", MagicMock()
        ),
    ):
        await responses_api(
            request=request, fastapi_response=FastAPIResponse(), user_api_key_dict=UserAPIKeyAuth(api_key="sk-test")
        )

    store_kwargs = managed_files.store_unified_object_id.await_args.kwargs
    assert store_kwargs["unified_object_id"] == queued.id
    assert store_kwargs["model_object_id"] == "resp_provider_job"


class TestResponsesAPIEndpoints(unittest.IsolatedAsyncioTestCase):
    @pytest.mark.asyncio
    @patch("litellm.proxy.proxy_server.llm_router")
    @patch("litellm.proxy.proxy_server.user_api_key_auth")
    async def test_openai_v1_responses_route(self, mock_auth, mock_router):
        """
        Test that /openai/v1/responses endpoint is correctly registered and accessible.
        """
        mock_auth.return_value = MagicMock(
            token="test_token",
            user_id="test_user",
            team_id=None,
        )

        mock_router.aresponses = AsyncMock(
            return_value={
                "id": "resp_abc123",
                "object": "realtime.response",
                "status": "completed",
                "output": [
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "text", "text": "Test response"}],
                    }
                ],
            }
        )

        client = TestClient(app)

        test_data = {"model": "gpt-4o", "input": "Tell me about AI"}

        response = client.post(
            "/openai/v1/responses",
            json=test_data,
            headers={"Authorization": "Bearer sk-9876"},
        )

        assert response.status_code in [200, 401, 500]


class TestManagedResponsesWSFirstMessage:
    @pytest.mark.asyncio
    async def test_first_message_processed_before_loop(self):
        """
        ManagedResponsesWebSocketHandler must process first_message before
        entering its receive loop. Regression for clients that connect without
        ?model= (e.g. Codex) and send model inside the first response.create event.
        """
        from litellm.responses.streaming_iterator import ManagedResponsesWebSocketHandler

        first = json.dumps(
            {
                "type": "response.create",
                "model": "gpt-4o-mini",
                "store": False,
                "input": [
                    {
                        "type": "message",
                        "role": "user",
                        "content": [{"type": "input_text", "text": "hi"}],
                    }
                ],
            }
        )

        ws = MagicMock()
        ws.receive_text = AsyncMock(side_effect=Exception("disconnect"))
        ws.send_text = AsyncMock()

        processed: list = []

        async def fake_process(msg: str) -> None:
            processed.append(msg)

        handler = ManagedResponsesWebSocketHandler(
            websocket=ws,
            model="gpt-4o-mini",
            logging_obj=MagicMock(),
            first_message=first,
        )
        handler._process_response_create = fake_process  # type: ignore[method-assign]

        await handler.run()

        assert processed == [first]

    @pytest.mark.asyncio
    async def test_no_first_message_falls_through_to_loop(self):
        """When first_message is None, run() goes straight to receive_text()."""
        from litellm.responses.streaming_iterator import ManagedResponsesWebSocketHandler

        subsequent = json.dumps({"type": "response.create", "model": "gpt-4o-mini"})

        ws = MagicMock()
        ws.receive_text = AsyncMock(side_effect=[subsequent, Exception("disconnect")])
        ws.send_text = AsyncMock()

        processed: list = []

        async def fake_process(msg: str, turn_admission: object = None) -> None:
            processed.append(msg)

        handler = ManagedResponsesWebSocketHandler(
            websocket=ws,
            model="gpt-4o-mini",
            logging_obj=MagicMock(),
            first_message=None,
        )
        handler._process_response_create = fake_process  # type: ignore[method-assign]

        await handler.run()

        assert processed == [subsequent]


class TestResponsesWSStreamingFirstMessage:
    @pytest.mark.asyncio
    async def test_client_to_backend_replays_first_message(self):
        """
        ResponsesWebSocketStreaming.client_to_backend must send first_message to
        the backend before entering the receive loop.
        """
        from litellm.responses.streaming_iterator import ResponsesWebSocketStreaming

        first = json.dumps({"type": "response.create", "model": "gpt-4o-mini", "input": []})

        ws = MagicMock()
        ws.receive_text = AsyncMock(side_effect=Exception("disconnect"))

        backend_ws = MagicMock()
        backend_ws.send = AsyncMock()

        streaming = ResponsesWebSocketStreaming(
            websocket=ws,
            backend_ws=backend_ws,
            logging_obj=MagicMock(),
            first_message=first,
        )

        await streaming.client_to_backend()

        backend_ws.send.assert_awaited_once_with(first)


@pytest.mark.parametrize(
    ("failure", "expected_status", "expected_type"),
    [
        (
            ValueError("No deployments available - crossed budget: Exceeded budget for deployment"),
            429,
            "rate_limit_exceeded",
        ),
        (litellm.BadRequestError(message="bad input", model="m", llm_provider="openai"), 400, "invalid_request_error"),
        (RuntimeError("boom"), 500, "server_error"),
        (ValueError(f"{RouterErrors.no_deployments_with_tag_routing.value}=['free']"), 401, "invalid_request_error"),
        (
            ProxyException(message="Authentication Error", type="auth_error", param=None, code=401),
            401,
            "invalid_request_error",
        ),
        (HTTPException(status_code=403, detail="key not allowed"), 403, "invalid_request_error"),
    ],
    ids=["crossed-budget", "bad-request", "unexpected", "tag-routing", "proxy-auth", "http-exception"],
)
def test_responses_ws_failure_frame_uses_the_http_status_for_the_same_failure(
    failure: Exception, expected_status: int, expected_type: str
):
    from litellm.proxy.response_api_endpoints.endpoints import _responses_ws_failure_reply
    from litellm.proxy.utils import handle_exception_on_proxy

    frame: Final = json.loads(_responses_ws_failure_reply(failure)[0])

    assert frame["status"] == expected_status
    assert frame["error"]["type"] == expected_type
    assert frame["error"]["message"] == handle_exception_on_proxy(failure).message


def test_responses_ws_failure_frame_shows_only_the_refusal_for_a_model_that_refuses_the_endpoint():
    from litellm.exceptions import EndpointNotSupportedByModelError
    from litellm.proxy.response_api_endpoints.endpoints import _responses_ws_failure_reply

    refusal: Final = "/v1/responses is not supported by model=embed-only. Supported endpoints: /v1/embeddings"
    failure: Final = EndpointNotSupportedByModelError(
        message=f"{refusal}\n\nLiteLLM: model group 'embed-only' failed with the error above", model="embed-only"
    )

    assert json.loads(_responses_ws_failure_reply(failure)[0]) == {
        "type": "error",
        "status": 400,
        "error": {"type": "invalid_request_error", "message": refusal},
    }


class TestWSSessionCostTracking:
    @pytest.mark.asyncio
    async def test_router_budget_limiter_skips_arealtime_call_type(self):
        """Same guard applies to _arealtime WS session wrappers."""
        from litellm.router_strategy.budget_limiter import RouterBudgetLimiting

        limiter = RouterBudgetLimiting.__new__(RouterBudgetLimiting)
        kwargs = {
            "call_type": "_arealtime",
            "standard_logging_object": None,
            "litellm_params": {"custom_llm_provider": "openai"},
        }
        await limiter.async_log_success_event(
            kwargs=kwargs,
            response_obj=None,
            start_time=None,
            end_time=None,
        )


class TestWSModelExtraction:
    """Test _extract_model_from_first_ws_event for flat and nested frame formats."""

    def test_flat_format_extracts_model(self):
        from litellm.proxy.response_api_endpoints.endpoints import (
            _extract_model_from_first_ws_event,
        )

        event = {"type": "response.create", "model": "gpt-4o", "input": "hello"}
        assert _extract_model_from_first_ws_event(event) == "gpt-4o"

    def test_nested_format_extracts_model(self):
        from litellm.proxy.response_api_endpoints.endpoints import (
            _extract_model_from_first_ws_event,
        )

        event = {"type": "response.create", "response": {"model": "gpt-4o", "input": "hello"}}
        assert _extract_model_from_first_ws_event(event) == "gpt-4o"

    def test_nested_format_takes_precedence_over_flat(self):
        from litellm.proxy.response_api_endpoints.endpoints import (
            _extract_model_from_first_ws_event,
        )

        event = {
            "type": "response.create",
            "model": "flat-model",
            "response": {"model": "nested-model"},
        }
        assert _extract_model_from_first_ws_event(event) == "nested-model"

    def test_no_model_returns_none(self):
        from litellm.proxy.response_api_endpoints.endpoints import (
            _extract_model_from_first_ws_event,
        )

        event = {"type": "response.create", "input": "hello"}
        assert _extract_model_from_first_ws_event(event) is None

    def test_non_object_returns_none(self):
        from litellm.proxy.response_api_endpoints.endpoints import (
            _extract_model_from_first_ws_event,
        )

        assert _extract_model_from_first_ws_event([]) is None


class TestResponsesWSFirstFrameValidation:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "first_frame",
        [
            {"type": "session.update", "model": "gpt-4o"},
            {"type": [], "model": "gpt-4o"},
            {"type": {}, "model": "gpt-4o"},
            {"type": ["response.create"], "model": "gpt-4o"},
            {"model": "gpt-4o"},
        ],
        ids=["other_event", "list_type", "object_type", "wrapped_type", "missing_type"],
    )
    async def test_rejects_non_response_create_first_frame(self, first_frame):
        from litellm.proxy.response_api_endpoints.endpoints import (
            _read_ws_model_from_first_frame,
        )

        ws = MagicMock()
        ws.receive_text = AsyncMock(return_value=json.dumps(first_frame))
        ws.send_text = AsyncMock()
        ws.close = AsyncMock()

        result = await _read_ws_model_from_first_frame(ws)

        assert result is None
        ws.send_text.assert_awaited_once()
        ws.close.assert_awaited_once_with(code=1008, reason="Invalid first message")
        error_payload = json.loads(ws.send_text.await_args.args[0])
        assert (
            error_payload["error"]["message"]
            == "First message must be a response.create or content_part_buffer JSON object."
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "buffer_event",
        [
            {
                "type": "content_part_buffer.create",
                "buffer_id": "buf_1",
                "content": {"type": "input_audio", "format": {"type": "audio/wav"}},
            },
            {"type": "content_part_buffer.append", "buffer_id": "buf_1", "data": "UklGRg=="},
            {"type": "content_part_buffer.delete", "buffer_id": "buf_1"},
        ],
        ids=lambda event: event["type"],
    )
    async def test_audio_buffer_first_frame_opens_the_socket_on_the_query_model(self, buffer_event):
        from litellm.proxy.response_api_endpoints.endpoints import (
            _read_ws_model_from_first_frame,
        )

        raw = json.dumps(buffer_event)
        ws = MagicMock()
        ws.receive_text = AsyncMock(return_value=raw)
        ws.send_text = AsyncMock()
        ws.close = AsyncMock()

        result = await _read_ws_model_from_first_frame(ws, query_model="gpt-audio-group")

        assert result == ("gpt-audio-group", raw)
        ws.send_text.assert_not_awaited()
        ws.close.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_audio_buffer_first_frame_without_a_query_model_is_refused_for_the_missing_model(self):
        from litellm.proxy.response_api_endpoints.endpoints import (
            _read_ws_model_from_first_frame,
        )

        ws = MagicMock()
        ws.receive_text = AsyncMock(
            return_value=json.dumps(
                {
                    "type": "content_part_buffer.create",
                    "buffer_id": "buf_1",
                    "content": {"type": "input_audio", "format": {"type": "audio/wav"}},
                }
            )
        )
        ws.send_text = AsyncMock()
        ws.close = AsyncMock()

        result = await _read_ws_model_from_first_frame(ws)

        assert result is None
        ws.close.assert_awaited_once_with(code=1008, reason="No model provided")
        assert json.loads(ws.send_text.await_args.args[0])["error"]["message"].startswith("No model provided")

    @pytest.mark.asyncio
    async def test_rejects_non_object_json_first_frame(self):
        from litellm.proxy.response_api_endpoints.endpoints import (
            _read_ws_model_from_first_frame,
        )

        ws = MagicMock()
        ws.receive_text = AsyncMock(return_value=json.dumps(["gpt-4o"]))
        ws.send_text = AsyncMock()
        ws.close = AsyncMock()

        result = await _read_ws_model_from_first_frame(ws)

        assert result is None
        ws.send_text.assert_awaited_once()
        ws.close.assert_awaited_once_with(code=1008, reason="Invalid first message")

    @pytest.mark.asyncio
    async def test_client_disconnect_first_frame_does_not_close(self):
        from fastapi import WebSocketDisconnect

        from litellm.proxy.response_api_endpoints.endpoints import (
            _read_ws_model_from_first_frame,
        )

        ws = MagicMock()
        ws.receive_text = AsyncMock(side_effect=WebSocketDisconnect(code=1006))
        ws.send_text = AsyncMock()
        ws.close = AsyncMock()

        result = await _read_ws_model_from_first_frame(ws)

        assert result is None
        ws.close.assert_not_awaited()
        ws.send_text.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_server_error_first_frame_closes_with_internal_error(self):
        from litellm.proxy.response_api_endpoints.endpoints import (
            _read_ws_model_from_first_frame,
        )

        ws = MagicMock()
        ws.receive_text = AsyncMock(side_effect=RuntimeError("boom"))
        ws.send_text = AsyncMock()
        ws.close = AsyncMock()

        result = await _read_ws_model_from_first_frame(ws)

        assert result is None
        ws.close.assert_awaited_once_with(code=1011, reason="Internal server error")


async def _relay_that_records(released_while_open: list[object], released: Sequence[object]) -> None:
    released_while_open.extend(released)


def _spend_log_row(write: Mapping[str, object]) -> Mapping[str, object]:
    from litellm.proxy.spend_tracking.spend_tracking_utils import get_logging_payload

    payload = get_logging_payload(
        kwargs=write["kwargs"],
        response_obj=write["completion_response"],
        start_time=write["start_time"],
        end_time=write["end_time"],
    )
    return {**payload, "spend": write["response_cost"]}


class _FrameGuardrail(CustomGuardrail):
    def __init__(
        self,
        name: str,
        event_hook: GuardrailEventHooks = GuardrailEventHooks.pre_call,
        rewrites: bool = False,
        blocks: bool = False,
    ):
        super().__init__(guardrail_name=name, event_hook=event_hook, default_on=False)
        self.inputs: list[object] = []
        self.configs: list[object] = []
        self.rewrites = rewrites
        self.blocks = blocks

    async def async_pre_call_hook(
        self,
        user_api_key_dict: UserAPIKeyAuth,
        cache: DualCache,
        data: dict[str, object],
        call_type: CallTypesLiteral,
    ) -> dict[str, object]:
        return self._scan(data)

    async def async_moderation_hook(
        self, data: dict[str, object], user_api_key_dict: UserAPIKeyAuth, call_type: CallTypesLiteral
    ) -> None:
        data["input"] = self._scan(data)["input"]

    def _scan(self, data: dict[str, object]) -> dict[str, object]:
        self.inputs.append(data["input"])
        self.configs.append(cast(dict[str, object], data["litellm_metadata"]).get("guardrail_config"))
        if self.blocks:
            raise HTTPException(
                status_code=400,
                detail={"error": f"Content blocked by {self.guardrail_name}", "guardrail_name": self.guardrail_name},
            )
        return {**data, "input": f"{data['input']} [{self.guardrail_name}]"} if self.rewrites else data


@contextlib.contextmanager
def _guardrails_on(*guardrails: CustomGuardrail):
    with patch.object(litellm, "callbacks", list(guardrails)):
        ProxyLogging._callback_capabilities_cache.clear()
        try:
            yield ProxyLogging(user_api_key_cache=DualCache())
        finally:
            ProxyLogging._callback_capabilities_cache.clear()


def _key() -> UserAPIKeyAuth:
    return UserAPIKeyAuth(api_key="hashed")


_ANTHROPIC_TURN_EVENTS: Final = (
    {
        "type": "message_start",
        "message": {
            "id": "msg_turn",
            "type": "message",
            "role": "assistant",
            "model": "claude-sonnet-5-6",
            "content": [],
            "stop_reason": None,
            "stop_sequence": None,
            "usage": {"input_tokens": 1, "output_tokens": 1},
        },
    },
    {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
    {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "hi"}},
    {"type": "content_block_stop", "index": 0},
    {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None}, "usage": {"output_tokens": 1}},
    {"type": "message_stop"},
)


def _anthropic_turn(_request: httpx.Request) -> httpx.Response:
    return httpx.Response(
        200,
        headers={"content-type": "text/event-stream"},
        text="".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in _ANTHROPIC_TURN_EVENTS),
    )


_TURN_ENDINGS: Final = frozenset({"response.completed", "response.failed", "response.incomplete", "error"})


def _turn_ending(websocket: WebSocketTestSession, model: str, word: str) -> object:
    websocket.send_json({"type": "response.create", "model": model, "input": word})
    return next(kind for kind in iter(lambda: websocket.receive_json()["type"], None) if kind in _TURN_ENDINGS)


_PRIMARY_BASE: Final = "http://primary.example"
_BACKUP_BASE: Final = "http://backup.example"


def _serve_managed_fallback(
    monkeypatch: pytest.MonkeyPatch, caller: UserAPIKeyAuth, primary: tuple[str, str], backup: tuple[str, str]
) -> None:
    import litellm.proxy.proxy_server as ps
    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth, user_api_key_auth_websocket

    monkeypatch.setattr(
        ps,
        "llm_router",
        litellm.Router(
            model_list=[
                {"model_name": group, "litellm_params": {"model": model, "api_key": "fixture-key", "api_base": base}}
                for (group, model), base in ((primary, _PRIMARY_BASE), (backup, _BACKUP_BASE))
            ],
            fallbacks=[{primary[0]: [backup[0]]}],
            model_group_alias={"router-alias": primary[0]},
            allowed_fails=0,
            cooldown_time=3600,
            num_retries=0,
        ),
    )
    monkeypatch.setattr(ps, "master_key", None)
    monkeypatch.setattr(ps, "general_settings", {})
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setitem(app.dependency_overrides, user_api_key_auth, lambda: caller)
    monkeypatch.setitem(app.dependency_overrides, user_api_key_auth_websocket, lambda: caller)


def _assert_managed_socket_answers_turns(
    monkeypatch: pytest.MonkeyPatch, caller: UserAPIKeyAuth, turn_models: tuple[str, str], primary_down: bool
) -> None:
    _serve_managed_fallback(
        monkeypatch,
        caller,
        ("managed-group", "anthropic/claude-sonnet-5-6"),
        ("managed-backup", "anthropic/claude-sonnet-5-6"),
    )

    with respx.mock(assert_all_called=False) as transport:
        transport.post(_PRIMARY_BASE + "/v1/messages").mock(
            side_effect=httpx.ConnectError("primary is down") if primary_down else _anthropic_turn
        )
        transport.post(_BACKUP_BASE + "/v1/messages").mock(side_effect=_anthropic_turn)
        if primary_down:
            prime: Final = TestClient(app).post(
                "/v1/responses", json={"model": turn_models[0], "input": "prime", "stream": True}
            )
            assert prime.headers["x-litellm-model-group"] == "managed-backup"
        with TestClient(app).websocket_connect("/v1/responses") as websocket:
            turn_endings: Final = tuple(
                _turn_ending(websocket, turn_model, word) for turn_model, word in zip(turn_models, ("one", "two"))
            )
        sent_models: Final = {json.loads(call.request.content)["model"] for call in transport.calls}

    assert turn_endings == ("response.completed", "response.completed")
    assert sent_models == {"claude-sonnet-5-6"}


class TestResponsesWSFirstFrameModelAuth:
    @pytest.mark.parametrize("query_model", [None, "gpt-6.1-sol"])
    @pytest.mark.parametrize("nested", [False, True])
    def test_team_alias_keeps_websocket_turns_on_the_authorized_deployment(
        self, monkeypatch: pytest.MonkeyPatch, query_model: str | None, nested: bool
    ) -> None:
        from openai.types.responses import ResponseCompletedEvent

        import litellm.proxy.proxy_server as ps
        from litellm.proxy.auth.user_api_key_auth import user_api_key_auth_websocket
        from litellm.responses.utils import ResponsesAPIRequestUtils
        from litellm.types.llms.openai import InputTokensDetails, OutputTokensDetails

        model: Final = "gpt-6.1-sol"
        authorized_model: Final = "restricted/" + model
        deployment_id: Final = "restricted-deployment"
        router: Final = litellm.Router(
            model_list=[
                {
                    "model_name": "shared/" + model,
                    "litellm_params": {
                        "model": model,
                        "custom_llm_provider": "openai",
                        "api_key": "shared-fixture-key",
                        "order": 0,
                    },
                    "model_info": {"id": "shared-deployment"},
                },
                {
                    "model_name": authorized_model,
                    "litellm_params": {
                        "model": model,
                        "custom_llm_provider": "openai",
                        "api_key": "restricted-fixture-key",
                        "order": 1,
                    },
                    "model_info": {"id": deployment_id, "access_groups": ["Restricted"]},
                },
            ],
            num_retries=0,
        )
        auth: Final = UserAPIKeyAuth(
            api_key="hashed-fixture-key",
            team_id="alias-team",
            models=["all-team-models"],
            team_models=["Restricted"],
            team_model_aliases={model: authorized_model},
        )
        completed: Final = json.dumps(
            {
                "type": "response.completed",
                "sequence_number": 1,
                "response": ResponsesAPIResponse(
                    id="resp_alias",
                    object="response",
                    created_at=1,
                    status="completed",
                    model=model,
                    output=[],
                    parallel_tool_calls=True,
                    tool_choice="auto",
                    tools=[],
                    usage=ResponseAPIUsage(
                        input_tokens=1,
                        output_tokens=0,
                        total_tokens=1,
                        input_tokens_details=InputTokensDetails(cached_tokens=0),
                        output_tokens_details=OutputTokensDetails(reasoning_tokens=0),
                    ),
                ).model_dump(mode="json"),
            }
        )

        def provider_connect(*_args: object, **_kwargs: object) -> MagicMock:
            replies: Final[asyncio.Queue[str]] = asyncio.Queue()

            async def send(_message: str) -> None:
                await replies.put(completed)

            async def receive(**_kwargs: object) -> str:
                return await replies.get()

            peer: Final = MagicMock()
            peer.send = AsyncMock(side_effect=send)
            peer.recv = AsyncMock(side_effect=receive)
            peer.close = AsyncMock()
            connection: Final = MagicMock()
            connection.__aenter__ = AsyncMock(return_value=peer)
            connection.__aexit__ = AsyncMock(return_value=None)
            return connection

        monkeypatch.setattr(ps, "llm_router", router)
        monkeypatch.setattr(ps, "master_key", None)
        monkeypatch.setattr(ps, "general_settings", {})
        monkeypatch.setitem(app.dependency_overrides, user_api_key_auth_websocket, lambda: auth)
        monkeypatch.setattr("websockets.connect", provider_connect)
        payload: Final = {"model": model, "input": "hello"}
        frame: Final = (
            {"type": "response.create", "response": payload} if nested else {"type": "response.create", **payload}
        )
        path: Final = "/v1/responses" + (f"?model={query_model}" if query_model is not None else "")
        with TestClient(app).websocket_connect(path) as websocket:
            websocket.send_json(frame)
            response: Final = ResponseCompletedEvent.model_validate_json(websocket.receive_text())

        assert ResponsesAPIRequestUtils.get_model_id_from_response_id(response.response.id) == deployment_id

    @pytest.mark.parametrize(
        ("caller", "turn_models", "primary_down"),
        [
            (UserAPIKeyAuth(api_key="hashed-fixture-key"), ("managed-group", "managed-group"), True),
            (UserAPIKeyAuth(api_key="hashed-fixture-key"), ("router-alias", "router-alias"), True),
            (UserAPIKeyAuth(api_key="hashed-fixture-key"), ("router-alias", "managed-group"), True),
            (UserAPIKeyAuth(api_key="hashed-fixture-key"), ("managed-group", "router-alias"), True),
            (
                UserAPIKeyAuth(api_key="hashed-fixture-key", aliases={"my-alias": "managed-group"}),
                ("my-alias", "my-alias"),
                True,
            ),
            (
                UserAPIKeyAuth(api_key="hashed-fixture-key", aliases={"my-alias": "managed-group"}),
                ("my-alias", "my-alias"),
                False,
            ),
            (
                UserAPIKeyAuth(
                    api_key="hashed-fixture-key", team_id="alias-team", team_model_aliases={"my-alias": "managed-group"}
                ),
                ("my-alias", "my-alias"),
                False,
            ),
            (
                UserAPIKeyAuth(api_key="hashed-fixture-key", aliases={"claude-haiku-5-5": "managed-group"}),
                ("claude-haiku-5-5", "claude-haiku-5-5"),
                False,
            ),
            (
                UserAPIKeyAuth(api_key="hashed-fixture-key", aliases={"demo": "managed-group"}),
                ("managed-group", "demo"),
                False,
            ),
            (
                UserAPIKeyAuth(api_key="hashed-fixture-key", aliases={"demo": "managed-group"}),
                ("managed-group", "demo"),
                True,
            ),
            (
                UserAPIKeyAuth(
                    api_key="hashed-fixture-key", team_id="alias-team", team_model_aliases={"demo": "managed-group"}
                ),
                ("managed-group", "demo"),
                False,
            ),
            (
                UserAPIKeyAuth(api_key="hashed-fixture-key", aliases={"my-alias": "managed-group"}),
                ("my-alias", "managed-group"),
                True,
            ),
            (
                UserAPIKeyAuth(
                    api_key="hashed-fixture-key", router_settings={"model_group_alias": {"demo": "managed-group"}}
                ),
                ("managed-group", "demo"),
                False,
            ),
        ],
        ids=[
            "requested-group-after-fallback",
            "router-alias-after-fallback",
            "later-turn-router-alias-target-after-fallback",
            "later-turn-router-alias-of-the-group-after-fallback",
            "key-alias-after-fallback",
            "key-alias",
            "team-alias",
            "key-alias-named-like-a-model",
            "later-turn-key-alias-of-the-group",
            "later-turn-key-alias-of-the-group-after-fallback",
            "later-turn-team-alias-of-the-group",
            "later-turn-alias-target-after-fallback",
            "later-turn-key-router-settings-alias-of-the-group",
        ],
    )
    def test_managed_websocket_turns_naming_the_sockets_own_model_are_answered(
        self,
        monkeypatch: pytest.MonkeyPatch,
        caller: UserAPIKeyAuth,
        turn_models: tuple[str, str],
        primary_down: bool,
    ) -> None:
        _assert_managed_socket_answers_turns(monkeypatch, caller, turn_models, primary_down)

    @pytest.mark.parametrize("primary_down", [False, True], ids=["primary-up", "after-fallback"])
    def test_managed_websocket_later_turn_naming_a_model_alias_map_name_of_the_group_is_answered(
        self, monkeypatch: pytest.MonkeyPatch, primary_down: bool
    ) -> None:
        monkeypatch.setattr(litellm, "model_alias_map", {"mapped": "managed-group"})

        _assert_managed_socket_answers_turns(
            monkeypatch, UserAPIKeyAuth(api_key="hashed-fixture-key"), ("managed-group", "mapped"), primary_down
        )

    def test_managed_websocket_turns_naming_a_fallen_back_group_named_like_a_model_get_the_backup_model_like_http(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _serve_managed_fallback(
            monkeypatch,
            UserAPIKeyAuth(api_key="hashed-fixture-key"),
            ("claude-sonnet-5-6", "anthropic/claude-sonnet-5-6"),
            ("haiku-backup", "anthropic/claude-haiku-5-5"),
        )

        with respx.mock(assert_all_called=False) as transport:
            transport.post(_PRIMARY_BASE + "/v1/messages").mock(side_effect=httpx.ConnectError("primary is down"))
            backup: Final = transport.post(_BACKUP_BASE + "/v1/messages").mock(side_effect=_anthropic_turn)
            prime: Final = TestClient(app).post(
                "/v1/responses", json={"model": "claude-sonnet-5-6", "input": "prime", "stream": True}
            )
            with TestClient(app).websocket_connect("/v1/responses") as websocket:
                turn_endings: Final = tuple(
                    _turn_ending(websocket, "claude-sonnet-5-6", word) for word in ("one", "two")
                )

        assert prime.headers["x-litellm-model-group"] == "haiku-backup"
        assert turn_endings == ("response.completed", "response.completed")
        assert [json.loads(call.request.content)["model"] for call in backup.calls] == ["claude-haiku-5-5"] * 3

    @pytest.mark.parametrize(
        ("caller", "other_model"),
        [
            (UserAPIKeyAuth(api_key="hashed-fixture-key"), "anthropic/claude-haiku-5-5"),
            (UserAPIKeyAuth(api_key="hashed-fixture-key", aliases={"other": "managed-backup"}), "other"),
            (
                UserAPIKeyAuth(
                    api_key="hashed-fixture-key",
                    aliases={"fast": "managed-group"},
                    router_settings={"model_group_alias": {"fast": "managed-backup"}},
                ),
                "fast",
            ),
        ],
        ids=["raw-model", "key-alias-of-another-group", "key-alias-its-router-settings-send-to-another-group"],
    )
    def test_managed_websocket_turn_naming_another_model_is_not_answered_by_the_sockets_model(
        self, monkeypatch: pytest.MonkeyPatch, caller: UserAPIKeyAuth, other_model: str
    ) -> None:
        _serve_managed_fallback(
            monkeypatch,
            caller,
            ("managed-group", "anthropic/claude-sonnet-5-6"),
            ("managed-backup", "anthropic/claude-haiku-5-5"),
        )

        with respx.mock(assert_all_called=False) as transport:
            transport.post(_PRIMARY_BASE + "/v1/messages").mock(side_effect=_anthropic_turn)
            transport.post(_BACKUP_BASE + "/v1/messages").mock(side_effect=_anthropic_turn)
            with TestClient(app).websocket_connect("/v1/responses") as websocket:
                first_turn: Final = _turn_ending(websocket, "managed-group", "one")
                _turn_ending(websocket, other_model, "two")
            sent_models: Final = [json.loads(call.request.content)["model"] for call in transport.calls]

        assert first_turn == "response.completed"
        assert sent_models.count("claude-sonnet-5-6") == 1

    def test_managed_websocket_keeps_serving_after_a_turn_names_a_model_alias_map_entry_with_a_non_string_target(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(litellm, "model_alias_map", {"bad-target": ["managed-group"]})
        _serve_managed_fallback(
            monkeypatch,
            UserAPIKeyAuth(api_key="hashed-fixture-key"),
            ("managed-group", "anthropic/claude-sonnet-5-6"),
            ("managed-backup", "anthropic/claude-haiku-5-5"),
        )

        with respx.mock(assert_all_called=False) as transport:
            transport.post(_PRIMARY_BASE + "/v1/messages").mock(side_effect=_anthropic_turn)
            transport.post(_BACKUP_BASE + "/v1/messages").mock(side_effect=_anthropic_turn)
            with TestClient(app).websocket_connect("/v1/responses") as websocket:
                first: Final = _turn_ending(websocket, "managed-group", "one")
                websocket.send_json({"type": "response.create", "model": "bad-target", "input": "two"})
                broken_name_frame: Final = next(
                    frame for frame in iter(websocket.receive_json, None) if frame["type"] in _TURN_ENDINGS
                )
                assert (broken_name_frame["type"], broken_name_frame["status"]) == ("error", 400)
                last: Final = _turn_ending(websocket, "managed-group", "three")
            sent_models: Final = [json.loads(call.request.content)["model"] for call in transport.calls]

        assert (first, last) == ("response.completed", "response.completed")
        assert sent_models == ["claude-sonnet-5-6", "claude-sonnet-5-6"]

    @pytest.mark.parametrize(
        "path", ["/v1/responses?model=managed-backup", "/v1/responses"], ids=["query", "first-frame"]
    )
    def test_managed_websocket_opened_on_a_router_settings_alias_serves_every_turn_from_its_target(
        self, monkeypatch: pytest.MonkeyPatch, path: str
    ) -> None:
        _serve_managed_fallback(
            monkeypatch,
            UserAPIKeyAuth(
                api_key="hashed-fixture-key",
                router_settings={"model_group_alias": {"managed-backup": "managed-group"}},
            ),
            ("managed-group", "anthropic/claude-sonnet-5-6"),
            ("managed-backup", "anthropic/claude-haiku-5-5"),
        )

        with respx.mock(assert_all_called=False) as transport:
            transport.post(_PRIMARY_BASE + "/v1/messages").mock(side_effect=_anthropic_turn)
            transport.post(_BACKUP_BASE + "/v1/messages").mock(side_effect=_anthropic_turn)
            with TestClient(app).websocket_connect(path) as websocket:
                turn_endings: Final = (
                    _turn_ending(websocket, "managed-backup", "one"),
                    _turn_ending(websocket, "managed-group", "two"),
                )
            sent_models: Final = [json.loads(call.request.content)["model"] for call in transport.calls]

        assert turn_endings == ("response.completed", "response.completed")
        assert sent_models == ["claude-sonnet-5-6", "claude-sonnet-5-6"]

    @pytest.mark.parametrize("path", ["/v1/responses?model=ghost", "/v1/responses"], ids=["query", "first-frame"])
    def test_managed_websocket_on_an_alias_whose_target_spent_its_key_budget_serves_every_turn_from_the_fallback(
        self, monkeypatch: pytest.MonkeyPatch, path: str
    ) -> None:
        _serve_managed_fallback(
            monkeypatch,
            UserAPIKeyAuth(
                api_key="hashed-fixture-key",
                token="hashed-fixture-key",
                router_settings={"model_group_alias": {"ghost": "managed-group"}},
                model_max_budget={"managed-group": {"max_budget": 0.0, "budget_duration": "1d"}},
                budget_fallbacks={"managed-group": ["managed-backup"]},
            ),
            ("managed-group", "anthropic/claude-sonnet-5-6"),
            ("managed-backup", "anthropic/claude-haiku-5-5"),
        )

        with respx.mock(assert_all_called=False) as transport:
            transport.post(_PRIMARY_BASE + "/v1/messages").mock(side_effect=_anthropic_turn)
            transport.post(_BACKUP_BASE + "/v1/messages").mock(side_effect=_anthropic_turn)
            with TestClient(app).websocket_connect(path) as websocket:
                turn_endings: Final = (
                    _turn_ending(websocket, "ghost", "one"),
                    _turn_ending(websocket, "ghost", "two"),
                )
            sent_models: Final = [json.loads(call.request.content)["model"] for call in transport.calls]

        assert turn_endings == ("response.completed", "response.completed")
        assert sent_models == ["claude-haiku-5-5", "claude-haiku-5-5"]

    @pytest.mark.parametrize(
        ("caller", "path", "turn_models", "socket_model"),
        [
            (
                UserAPIKeyAuth(api_key="hashed-fixture-key", models=["router-alias"]),
                "/v1/responses",
                ("router-alias", "managed-group"),
                "claude-sonnet-5-6",
            ),
        ],
        ids=["group-the-key-cannot-call"],
    )
    def test_managed_websocket_later_turn_naming_a_group_http_would_not_serve_from_the_socket_is_not_answered(
        self,
        monkeypatch: pytest.MonkeyPatch,
        caller: UserAPIKeyAuth,
        path: str,
        turn_models: tuple[str, str],
        socket_model: str,
    ) -> None:
        import litellm.proxy.proxy_server as ps

        _serve_managed_fallback(
            monkeypatch,
            caller,
            ("managed-group", "anthropic/claude-sonnet-5-6"),
            ("managed-backup", "anthropic/claude-haiku-5-5"),
        )
        monkeypatch.setattr(ps, "master_key", MASTER_KEY)

        with respx.mock(assert_all_called=False) as transport:
            transport.post(_PRIMARY_BASE + "/v1/messages").mock(side_effect=_anthropic_turn)
            transport.post(_BACKUP_BASE + "/v1/messages").mock(side_effect=_anthropic_turn)
            with TestClient(app).websocket_connect(path) as websocket:
                first_turn: Final = _turn_ending(websocket, turn_models[0], "one")
                _turn_ending(websocket, turn_models[1], "two")
            sent_models: Final = [json.loads(call.request.content)["model"] for call in transport.calls]

        assert first_turn == "response.completed"
        assert sent_models == [socket_model]

    def test_managed_websocket_later_turn_naming_a_restricted_keys_router_settings_alias_of_the_group_is_answered(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import litellm.proxy.proxy_server as ps

        _serve_managed_fallback(
            monkeypatch,
            UserAPIKeyAuth(
                api_key="hashed-fixture-key",
                models=["managed-group"],
                router_settings={"model_group_alias": {"fast": "managed-group"}},
            ),
            ("managed-group", "anthropic/claude-sonnet-5-6"),
            ("managed-backup", "anthropic/claude-haiku-5-5"),
        )
        monkeypatch.setattr(ps, "master_key", MASTER_KEY)

        with respx.mock(assert_all_called=False) as transport:
            transport.post(_PRIMARY_BASE + "/v1/messages").mock(side_effect=_anthropic_turn)
            transport.post(_BACKUP_BASE + "/v1/messages").mock(side_effect=_anthropic_turn)
            with TestClient(app).websocket_connect("/v1/responses") as websocket:
                turn_endings: Final = (
                    _turn_ending(websocket, "managed-group", "one"),
                    _turn_ending(websocket, "fast", "two"),
                )
            sent_models: Final = [json.loads(call.request.content)["model"] for call in transport.calls]

        assert turn_endings == ("response.completed", "response.completed")
        assert sent_models == ["claude-sonnet-5-6", "claude-sonnet-5-6"]

    @pytest.mark.parametrize("path", ["/v1/responses?model=fast", "/v1/responses"], ids=["query", "first-frame"])
    def test_managed_websocket_on_a_key_alias_the_router_settings_also_alias_follows_the_router_settings_like_http(
        self, monkeypatch: pytest.MonkeyPatch, path: str
    ) -> None:
        _serve_managed_fallback(
            monkeypatch,
            UserAPIKeyAuth(
                api_key="hashed-fixture-key",
                aliases={"fast": "managed-group"},
                router_settings={"model_group_alias": {"fast": "managed-backup"}},
            ),
            ("managed-group", "anthropic/claude-sonnet-5-6"),
            ("managed-backup", "anthropic/claude-haiku-5-5"),
        )

        with respx.mock(assert_all_called=False) as transport:
            transport.post(_PRIMARY_BASE + "/v1/messages").mock(side_effect=_anthropic_turn)
            transport.post(_BACKUP_BASE + "/v1/messages").mock(side_effect=_anthropic_turn)
            with TestClient(app).websocket_connect(path) as websocket:
                turn_endings: Final = (
                    _turn_ending(websocket, "fast", "one"),
                    _turn_ending(websocket, "managed-group", "two"),
                )
            sent_models: Final = [json.loads(call.request.content)["model"] for call in transport.calls]

        assert turn_endings == ("response.completed", "error")
        assert sent_models == ["claude-haiku-5-5"]

    def test_managed_websocket_alias_turns_hold_no_budget_beyond_the_sockets_own(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import litellm.proxy.proxy_server as ps

        caller: Final = UserAPIKeyAuth(api_key="hashed-fixture-key", max_budget=5.0, aliases={"fast": "managed-group"})
        _serve_managed_fallback(
            monkeypatch,
            caller,
            ("managed-group", "anthropic/claude-sonnet-5-6"),
            ("managed-backup", "anthropic/claude-haiku-5-5"),
        )
        monkeypatch.setattr(ps, "master_key", MASTER_KEY)
        holds: Final = [{"reserved_cost": 0.05, "entries": [], "hold": hold} for hold in range(10)]

        with (
            respx.mock(assert_all_called=False) as transport,
            patch(  # test-quality-ok: a budget hold is a Redis write, and how many the socket places is under test
                "litellm.proxy.spend_tracking.budget_reservation.reserve_budget_for_request",
                new_callable=AsyncMock,
                side_effect=holds,
            ) as reserve,
        ):
            transport.post(_PRIMARY_BASE + "/v1/messages").mock(side_effect=_anthropic_turn)
            transport.post(_BACKUP_BASE + "/v1/messages").mock(side_effect=_anthropic_turn)
            with TestClient(app).websocket_connect("/v1/responses") as websocket:
                turn_endings: Final = tuple(
                    _turn_ending(websocket, model, word)
                    for model, word in (("managed-group", "one"), ("fast", "two"), ("router-alias", "three"))
                )
                socket_hold: Final = caller.budget_reservation

        assert turn_endings == ("response.completed", "response.completed", "response.completed")
        assert reserve.await_count == 1
        assert socket_hold == holds[0]

    def test_managed_websocket_alias_turn_after_the_key_runs_out_of_budget_gets_the_budget_refusal(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import litellm.proxy.proxy_server as ps

        caller: Final = UserAPIKeyAuth(
            api_key="ws-alias-turn-over-budget-key", max_budget=1.0, aliases={"fast": "managed-group"}
        )
        _serve_managed_fallback(
            monkeypatch,
            caller,
            ("managed-group", "anthropic/claude-sonnet-5-6"),
            ("managed-backup", "anthropic/claude-haiku-5-5"),
        )
        monkeypatch.setattr(ps, "master_key", MASTER_KEY)

        with respx.mock(assert_all_called=False) as transport:
            transport.post(_PRIMARY_BASE + "/v1/messages").mock(side_effect=_anthropic_turn)
            transport.post(_BACKUP_BASE + "/v1/messages").mock(side_effect=_anthropic_turn)
            with TestClient(app).websocket_connect("/v1/responses") as websocket:
                first_turn: Final = _turn_ending(websocket, "managed-group", "one")
                asyncio.run(
                    ps.increment_spend_counters(token=caller.token, team_id=None, user_id=None, response_cost=2.0)
                )
                websocket.send_json({"type": "response.create", "model": "fast", "input": "two"})
                refusal: Final = websocket.receive_json()
            upstream_calls: Final = len(transport.calls)

        assert first_turn == "response.completed"
        assert refusal["type"] == "error"
        assert refusal["status"] == litellm.budget_exceeded_status_code
        assert "Budget has been exceeded" in refusal["error"]["message"]
        assert upstream_calls == 1

    def test_managed_websocket_alias_turns_are_not_refused_for_the_budget_the_socket_itself_holds(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import litellm.proxy.proxy_server as ps

        priced_alias: Final = "ws-alias-named-like-a-priced-model"
        monkeypatch.setitem(
            litellm.model_cost,
            priced_alias,
            {
                "litellm_provider": "openai",
                "mode": "chat",
                "max_input_tokens": 1000,
                "max_output_tokens": 1000,
                "input_cost_per_token": 0.0,
                "output_cost_per_token": 0.01,
            },
        )
        _serve_managed_fallback(
            monkeypatch,
            UserAPIKeyAuth(api_key="ws-alias-own-hold-key", max_budget=1.5, aliases={priced_alias: "managed-group"}),
            ("managed-group", "anthropic/claude-sonnet-5-6"),
            ("managed-backup", "anthropic/claude-haiku-5-5"),
        )
        monkeypatch.setattr(ps, "master_key", MASTER_KEY)

        with respx.mock(assert_all_called=False) as transport:
            transport.post(_PRIMARY_BASE + "/v1/messages").mock(side_effect=_anthropic_turn)
            transport.post(_BACKUP_BASE + "/v1/messages").mock(side_effect=_anthropic_turn)
            with TestClient(app).websocket_connect("/v1/responses") as websocket:
                turn_endings: Final = tuple(_turn_ending(websocket, priced_alias, word) for word in ("one", "two"))
            upstream_calls: Final = len(transport.calls)

        assert turn_endings == ("response.completed", "response.completed")
        assert upstream_calls == 2

    def test_managed_websocket_alias_turns_under_enforce_user_param_follow_the_turns_own_user(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import litellm.proxy.proxy_server as ps

        _serve_managed_fallback(
            monkeypatch,
            UserAPIKeyAuth(api_key="ws-alias-turn-user-param-key", aliases={"fast": "managed-group"}),
            ("managed-group", "anthropic/claude-sonnet-5-6"),
            ("managed-backup", "anthropic/claude-haiku-5-5"),
        )
        monkeypatch.setattr(ps, "master_key", MASTER_KEY)
        monkeypatch.setattr(ps, "general_settings", {"enforce_user_param": True})

        with respx.mock(assert_all_called=False) as transport:
            transport.post(_PRIMARY_BASE + "/v1/messages").mock(side_effect=_anthropic_turn)
            transport.post(_BACKUP_BASE + "/v1/messages").mock(side_effect=_anthropic_turn)
            with TestClient(app).websocket_connect("/v1/responses?model=managed-group") as websocket:
                websocket.send_json({"type": "response.create", "model": "fast", "input": "one", "user": "end-user-1"})
                with_user: Final = next(
                    kind for kind in iter(lambda: websocket.receive_json()["type"], None) if kind in _TURN_ENDINGS
                )
                websocket.send_json({"type": "response.create", "model": "fast", "input": "two"})
                without_user: Final = websocket.receive_json()
            upstream_calls: Final = len(transport.calls)

        assert with_user == "response.completed"
        assert without_user["type"] == "error"
        assert without_user["status"] == 401
        assert "'user' param not passed in" in without_user["error"]["message"]
        assert upstream_calls == 1

    def test_managed_websocket_turns_naming_the_opening_alias_run_the_checks_http_runs(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import litellm.proxy.proxy_server as ps

        _serve_managed_fallback(
            monkeypatch,
            UserAPIKeyAuth(api_key="ws-opening-alias-user-param-key", aliases={"fast": "managed-group"}),
            ("managed-group", "anthropic/claude-sonnet-5-6"),
            ("managed-backup", "anthropic/claude-haiku-5-5"),
        )
        monkeypatch.setattr(ps, "master_key", MASTER_KEY)
        monkeypatch.setattr(ps, "general_settings", {"enforce_user_param": True})

        with respx.mock(assert_all_called=False) as transport:
            transport.post(_PRIMARY_BASE + "/v1/messages").mock(side_effect=_anthropic_turn)
            transport.post(_BACKUP_BASE + "/v1/messages").mock(side_effect=_anthropic_turn)
            with TestClient(app).websocket_connect("/v1/responses?model=fast") as websocket:
                websocket.send_json({"type": "response.create", "model": "fast", "input": "one"})
                without_user: Final = websocket.receive_json()
                websocket.send_json({"type": "response.create", "model": "fast", "input": "two", "user": "end-user-1"})
                with_user: Final = next(
                    kind for kind in iter(lambda: websocket.receive_json()["type"], None) if kind in _TURN_ENDINGS
                )
            upstream_calls: Final = len(transport.calls)

        assert without_user["type"] == "error"
        assert without_user["status"] == 401
        assert with_user == "response.completed"
        assert upstream_calls == 1

    def test_managed_websocket_router_alias_moved_to_another_group_mid_socket_stops_counting_as_the_sockets_own(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import litellm.proxy.proxy_server as ps
        from litellm.router_api import ChangeSet

        _serve_managed_fallback(
            monkeypatch,
            UserAPIKeyAuth(api_key="hashed-fixture-key"),
            ("managed-group", "anthropic/claude-sonnet-5-6"),
            ("managed-backup", "anthropic/claude-haiku-5-5"),
        )

        with respx.mock(assert_all_called=False) as transport:
            transport.post(_PRIMARY_BASE + "/v1/messages").mock(side_effect=_anthropic_turn)
            transport.post(_BACKUP_BASE + "/v1/messages").mock(side_effect=_anthropic_turn)
            with TestClient(app).websocket_connect("/v1/responses?model=managed-group") as websocket:
                before_edit: Final = _turn_ending(websocket, "router-alias", "one")
                ps.llm_router.apply(ChangeSet(settings={"model_group_alias": {"router-alias": "managed-backup"}}))
                after_edit: Final = _turn_ending(websocket, "router-alias", "two")
            sent_models: Final = [json.loads(call.request.content)["model"] for call in transport.calls]

        assert before_edit == "response.completed"
        assert after_edit == "error"
        assert sent_models == ["claude-sonnet-5-6"]

    @pytest.mark.asyncio
    async def test_endpoint_enforces_auth_after_model_from_first_frame(self):
        from litellm.proxy.response_api_endpoints.endpoints import (
            responses_websocket_endpoint,
        )

        ws = MagicMock()
        ws.headers = {}
        ws.query_params = {}
        ws.scope = {"headers": []}
        ws.url = "ws://testserver/v1/responses"
        ws.accept = AsyncMock()
        ws.receive_text = AsyncMock(
            return_value=json.dumps({"type": "response.create", "model": "gpt-4o-mini", "input": []})
        )
        ws.close = AsyncMock()

        processor = MagicMock()
        processor.common_processing_pre_call_logic = AsyncMock(return_value=({"model": "gpt-4o-mini"}, MagicMock()))

        async def fake_llm_call():
            return None

        authenticated_models: Final[list[str]] = []

        async def record_model_auth(*, model: str, **_kwargs: object) -> None:
            authenticated_models.append(model)

        with (
            patch(
                "litellm.proxy.response_api_endpoints.endpoints._enforce_responses_ws_first_frame_model_auth",
                new_callable=AsyncMock,
                side_effect=record_model_auth,
            ),
            patch(
                "litellm.proxy.response_api_endpoints.endpoints.ProxyBaseLLMRequestProcessing",
                return_value=processor,
            ),
            patch(
                "litellm.proxy.route_llm_request.route_request",
                new_callable=AsyncMock,
                return_value=fake_llm_call(),
            ),
        ):
            await responses_websocket_endpoint(
                websocket=ws,
                model=None,
                user_api_key_dict=MagicMock(),
            )

        assert authenticated_models == ["gpt-4o-mini"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "open_failure, refusal, close_reason, logged_traceback",
        [
            (
                ProxyRateLimitError(detail="Rate limit exceeded for api_key: tokens"),
                (429, "rate_limit_exceeded"),
                "Rate limit exceeded",
                False,
            ),
            (ValueError("bad metadata"), (500, "server_error"), "Pre-call error", True),
        ],
        ids=["rate-limited", "other-failure"],
    )
    async def test_endpoint_refuses_a_rate_limited_open_with_the_turn_refusal_frame(
        self,
        open_failure: Exception,
        refusal: tuple[int, str],
        close_reason: str,
        logged_traceback: bool,
    ):
        import logging

        from litellm._logging import verbose_proxy_logger
        from litellm.proxy.response_api_endpoints.endpoints import responses_websocket_endpoint

        class _Recorder(logging.Handler):
            records: tuple[logging.LogRecord, ...] = ()

            def emit(self, record: logging.LogRecord) -> None:
                self.records = (*self.records, record)

        ws = MagicMock()
        ws.headers = {}
        ws.query_params = {}
        ws.scope = {"headers": []}
        ws.url = "ws://testserver/v1/responses"
        ws.accept = AsyncMock()
        ws.receive_text = AsyncMock(return_value=json.dumps({"type": "response.create", "model": "gpt-5.4"}))
        ws.send_text = AsyncMock()
        ws.close = AsyncMock()
        processor = MagicMock()
        processor.common_processing_pre_call_logic = AsyncMock(side_effect=open_failure)
        recorder: Final = _Recorder(level=logging.INFO)
        previous_level: Final = verbose_proxy_logger.level
        verbose_proxy_logger.addHandler(recorder)
        verbose_proxy_logger.setLevel(logging.INFO)
        try:
            with (
                patch(  # test-quality-ok: first-frame model auth needs a live router and has its own tests
                    "litellm.proxy.response_api_endpoints.endpoints._enforce_responses_ws_first_frame_model_auth",
                    new_callable=AsyncMock,
                ),
                patch(  # test-quality-ok: the pre-call processor's failure is the input under test
                    "litellm.proxy.response_api_endpoints.endpoints.ProxyBaseLLMRequestProcessing",
                    return_value=processor,
                ),
            ):
                await responses_websocket_endpoint(websocket=ws, model="gpt-5.4", user_api_key_dict=MagicMock())
        finally:
            verbose_proxy_logger.removeHandler(recorder)
            verbose_proxy_logger.setLevel(previous_level)

        sent: Final = json.loads(ws.send_text.await_args.args[0])
        assert (sent.get("status"), sent["error"]["type"]) == refusal
        ws.close.assert_awaited_once_with(code=1008, reason=close_reason)
        assert [record.exc_info is not None for record in recorder.records] == [logged_traceback]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("nested", [False, True])
    @pytest.mark.parametrize("query_model", [None, "gpt-4o-mini"])
    async def test_endpoint_routes_on_first_frame_input_and_previous_response_id(
        self, nested: bool, query_model: str | None
    ):
        from litellm.proxy.response_api_endpoints.endpoints import (
            responses_websocket_endpoint,
        )

        replayed_input = [{"type": "reasoning", "id": "encitem_abc", "encrypted_content": "litellm_enc:abc;blob"}]
        payload = {"model": "gpt-4o-mini", "input": replayed_input, "previous_response_id": "resp_prev"}
        first_frame = (
            {"type": "response.create", "response": payload} if nested else {"type": "response.create", **payload}
        )
        raw_first_frame = json.dumps(first_frame)

        ws = MagicMock()
        ws.headers = {}
        ws.query_params = {}
        ws.scope = {"headers": []}
        ws.url = "ws://testserver/v1/responses"
        ws.accept = AsyncMock()
        ws.receive_text = AsyncMock(return_value=raw_first_frame)
        ws.close = AsyncMock()

        processor = MagicMock()
        processor.common_processing_pre_call_logic = AsyncMock(
            return_value=({"model": "gpt-4o-mini", "litellm_metadata": {}}, MagicMock())
        )

        async def fake_llm_call():
            return None

        with (
            patch(  # test-quality-ok: first-frame model auth needs a live router and key table and has its own tests below
                "litellm.proxy.response_api_endpoints.endpoints._enforce_responses_ws_first_frame_model_auth",
                new_callable=AsyncMock,
            ),
            patch(  # test-quality-ok: the pre-call processor needs a live proxy; the payload it hands to routing is what is under test
                "litellm.proxy.response_api_endpoints.endpoints.ProxyBaseLLMRequestProcessing",
                return_value=processor,
            ),
            patch(  # test-quality-ok: routing is the seam where the first frame's input and previous_response_id become observable
                "litellm.proxy.route_llm_request.route_request",
                new_callable=AsyncMock,
                return_value=fake_llm_call(),
            ) as mock_route_request,
        ):
            await responses_websocket_endpoint(
                websocket=ws,
                model=query_model,
                user_api_key_dict=MagicMock(),
            )

        ws.receive_text.assert_awaited_once()
        routed = mock_route_request.await_args.kwargs["data"]
        assert routed["model"] == "gpt-4o-mini"
        assert routed["input"] == replayed_input
        assert routed["previous_response_id"] == "resp_prev"
        assert processor.common_processing_pre_call_logic.await_args.kwargs["skip_guardrails"] is True
        assert callable(routed["responses_ws_frame_guard"])
        assert mock_route_request.await_args.kwargs["route_type"] == "_aresponses_websocket"
        ws.close.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_frame_guard_runs_the_guardrail_walk_on_the_frame_body_and_returns_its_records(self):
        from litellm.proxy.response_api_endpoints.endpoints import _responses_ws_frame_guard

        async def pre_call_hook(user_api_key_dict, data, call_type, guardrails_only):
            assert call_type == "aresponses" and guardrails_only is True
            assert "type" not in data and data["model"] == "gpt-4o-mini"
            assert data["litellm_metadata"]["user_api_key_hash"] == "hash"
            assert "standard_logging_guardrail_information" not in data["litellm_metadata"]
            data["litellm_metadata"]["standard_logging_guardrail_information"] = [{"guardrail_name": "turn"}]
            return {**data, "input": data["input"] + " [guarded]"}

        proxy_logging_obj = MagicMock(during_call_hook=AsyncMock())
        proxy_logging_obj.pre_call_hook = AsyncMock(side_effect=pre_call_hook)
        admitted = {
            "model": "gpt-4o-mini",
            "litellm_metadata": {
                "user_api_key_hash": "hash",
                "standard_logging_guardrail_information": [{"guardrail_name": "admission"}],
            },
        }
        guard = _responses_ws_frame_guard(admitted, MagicMock(), proxy_logging_obj, MagicMock())

        first = await guard(json.dumps({"type": "response.create", "model": "alias", "input": "hi"}))
        second = await guard(json.dumps({"type": "response.create", "input": "again"}))

        assert json.loads(first.frame) == {"type": "response.create", "model": "alias", "input": "hi [guarded]"}
        assert first.guardrail_information == ({"guardrail_name": "turn"},)
        assert json.loads(second.frame)["input"] == "again [guarded]"
        assert admitted["litellm_metadata"]["standard_logging_guardrail_information"] == [
            {"guardrail_name": "admission"}
        ]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("outcome", ["blocked", "refused"])
    async def test_frame_guard_bills_a_blocked_or_refused_turn_as_its_own_failed_request(self, outcome: str):
        from datetime import datetime
        from unittest.mock import create_autospec

        import litellm
        from litellm.exceptions import RateLimitError
        from litellm.litellm_core_utils.litellm_logging import Logging
        from litellm.proxy._types import UserAPIKeyAuth
        from litellm.proxy.db.db_spend_update_writer import DBSpendUpdateWriter
        from litellm.proxy.hooks.proxy_track_cost_callback import ProxyDBLogger
        from litellm.proxy.response_api_endpoints.endpoints import _responses_ws_frame_guard
        from litellm.responses.streaming_iterator import drain_logging_tasks

        socket_logging_obj = Logging(
            model="gpt-4o-mini",
            messages=[],
            stream=True,
            call_type="_aresponses_websocket",
            start_time=datetime.now(),
            litellm_call_id="socket-call",
            function_id="socket-call",
        )
        blocked = ValueError("blocked")
        refusal = RateLimitError(message="crossed budget", llm_provider="", model="")

        async def pre_call_hook(user_api_key_dict, data, call_type, guardrails_only):
            data["litellm_metadata"]["standard_logging_guardrail_information"] = [
                proxy_recorded(StandardLoggingGuardrailInformation(guardrail_cost=0.5))
            ]
            if outcome == "blocked":
                raise blocked
            return {**data, "input": "my email is <EMAIL_ADDRESS>"}

        proxy_logging_obj = MagicMock(during_call_hook=AsyncMock())
        proxy_logging_obj.pre_call_hook = AsyncMock(side_effect=pre_call_hook)
        proxy_logging_obj.post_call_failure_hook = AsyncMock()
        rate_limiter = MagicMock()
        rate_limiter.async_post_call_failure_hook = AsyncMock()
        spend_writer = create_autospec(DBSpendUpdateWriter, instance=True)
        socket_bucket = {"tags": ["ws-tag"], "standard_logging_guardrail_information": [{"guardrail_cost": 9.0}]}
        refused_turns = []
        guard = _responses_ws_frame_guard(
            {"model": "gpt-4o-mini", "litellm_metadata": socket_bucket, "litellm_logging_obj": socket_logging_obj},
            UserAPIKeyAuth(
                api_key="sk-socket",
                request_route="/v1/responses",
                budget_reservation={"reserved_cost": 0.5, "entries": []},
            ),
            proxy_logging_obj,
            lambda records, refusal: refused_turns.append((records, refusal)),
        )
        socket_bucket["model_group"] = "mini-group"
        frame = json.dumps({"type": "response.create", "input": "my email is a@b.co", "metadata": {"trace": "t1"}})

        with (
            patch.object(litellm, "callbacks", [rate_limiter, ProxyDBLogger(spend_writer=lambda: spend_writer)]),
            patch(  # test-quality-ok: stored prompts are off by default and the stored request is under test
                "litellm.proxy.proxy_server.general_settings", {"store_prompts_in_spend_logs": True}
            ),
            patch(  # test-quality-ok: settling the reservation is a Redis write; only the socket's close may do it
                "litellm.proxy.spend_tracking.budget_reservation.release_budget_reservation", new_callable=AsyncMock
            ) as release,
        ):
            sent_at = datetime.now()
            if outcome == "blocked":
                with pytest.raises(ValueError, match="blocked"):
                    await guard(frame)
            else:
                await (await guard(frame)).bill_refusal(refusal)
            await drain_logging_tasks(timeout=1)
            answered_at = datetime.now()
            spend_writer.update_database.assert_awaited_once()
            write = spend_writer.update_database.await_args.kwargs
            row = _spend_log_row(write)

        proxy_logging_obj.post_call_failure_hook.assert_not_awaited()
        rate_limiter.async_post_call_failure_hook.assert_not_awaited()
        release.assert_not_awaited()
        assert refused_turns == ([(({"guardrail_cost": 0.5},), refusal)] if outcome == "refused" else [])
        assert write["completion_response"] is (refusal if outcome == "refused" else blocked)
        assert row["session_id"] == socket_logging_obj.litellm_trace_id
        assert sent_at <= write["start_time"] <= answered_at
        assert row["call_type"] == "_aresponses_websocket"
        assert row["model_group"] == "mini-group"
        assert json.loads(row["request_tags"]) == ["ws-tag"]
        assert row["spend"] == 0.5
        assert row["request_id"] == write["kwargs"]["litellm_call_id"] and len(row["request_id"]) == 36
        assert json.loads(row["proxy_server_request"]) == (
            {"input": "my email is <EMAIL_ADDRESS>", "metadata": {"trace": "t1"}, "model": "gpt-4o-mini"}
            if outcome == "refused"
            else {}
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "client_metadata",
        [
            {
                "tags": ["forged-tag"],
                "model_group": "forged-group",
                "attempted_fallbacks": 7,
                "original_model_group": "forged-original-group",
                "agent_id": "forged-agent",
                "billing_agent_id": "forged-agent",
                "session_id": "forged-session",
            },
            "not an object",
        ],
    )
    async def test_frame_guard_bills_a_refused_turn_without_the_logging_state_its_frame_forges(
        self, client_metadata: object
    ) -> None:
        from unittest.mock import create_autospec

        from litellm.exceptions import RateLimitError
        from litellm.proxy.db.db_spend_update_writer import DBSpendUpdateWriter
        from litellm.proxy.hooks.proxy_track_cost_callback import ProxyDBLogger
        from litellm.proxy.response_api_endpoints.endpoints import _responses_ws_frame_guard
        from litellm.responses.streaming_iterator import drain_logging_tasks

        refusal = RateLimitError(message="crossed budget", llm_provider="", model="")
        proxy_logging_obj = MagicMock(during_call_hook=AsyncMock())
        proxy_logging_obj.pre_call_hook = AsyncMock(side_effect=lambda **kwargs: kwargs["data"])
        spend_writer = create_autospec(DBSpendUpdateWriter, instance=True)
        guard = _responses_ws_frame_guard(
            {
                "model": "gpt-4o-mini",
                "litellm_metadata": {
                    "tags": ["ws-tag"],
                    "model_group": "mini-group",
                    "agent_id": "socket-agent",
                    "billing_agent_id": "socket-agent",
                    "session_id": "socket-session",
                },
            },
            UserAPIKeyAuth(api_key="sk-socket", request_route="/v1/responses", agent_id="socket-agent"),
            proxy_logging_obj,
            MagicMock(),
        )
        frame = json.dumps(
            {
                "type": "response.create",
                "input": "my secret prompt",
                "metadata": client_metadata,
                "cache_hit": True,
                "custom_llm_provider": "forged-provider",
                "standard_logging_object": {},
                "standard_callback_dynamic_params": {"turn_off_message_logging": False},
                "litellm_params": {"metadata": {"tags": ["forged-tag"]}},
            }
        )

        with (
            patch.object(litellm, "callbacks", [ProxyDBLogger(spend_writer=lambda: spend_writer)]),
            patch.object(litellm, "turn_off_message_logging", True),
            patch(  # test-quality-ok: stored prompts are off by default and the stored request is under test
                "litellm.proxy.proxy_server.general_settings",
                {"store_prompts_in_spend_logs": True, "missing_session_id": "omit"},
            ),
        ):
            await (await guard(frame)).bill_refusal(refusal)
            await drain_logging_tasks(timeout=1)
            spend_writer.update_database.assert_awaited_once()
            row = _spend_log_row(spend_writer.update_database.await_args.kwargs)

        stored_request = json.loads(row["proxy_server_request"])
        row_metadata = json.loads(row["metadata"])
        assert row["model_group"] == "mini-group"
        assert row["agent_id"] == "socket-agent"
        assert row["billing_agent_id"] == "socket-agent"
        assert row["session_id"] == "socket-session"
        assert row_metadata.get("attempted_fallbacks") != 7
        assert row_metadata.get("original_model_group") != "forged-original-group"
        assert json.loads(row["request_tags"]) == ["ws-tag"]
        assert row["cache_hit"] == "False"
        assert row["custom_llm_provider"] != "forged-provider"
        assert "my secret prompt" not in row["proxy_server_request"]
        assert stored_request.keys().isdisjoint(
            {"standard_logging_object", "standard_callback_dynamic_params", "litellm_params"}
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("socket_metadata", "frame_metadata", "counted_session"),
        [
            ({"session_id": "socket-session", "litellm_session_id_generated": True}, {}, None),
            ({"session_id": "socket-session"}, {"litellm_session_id_generated": True}, "socket-session"),
            ({"session_id": "socket-session"}, {}, "socket-session"),
        ],
        ids=["minted-by-the-proxy", "marked-minted-by-the-frame", "sent-by-the-caller"],
    )
    async def test_frame_guard_counts_a_refused_turn_in_the_callers_session_only_when_the_caller_sent_it(
        self, socket_metadata: dict[str, object], frame_metadata: dict[str, object], counted_session: str | None
    ) -> None:
        from unittest.mock import create_autospec

        from litellm.exceptions import RateLimitError
        from litellm.proxy.db.db_spend_update_writer import DBSpendUpdateWriter
        from litellm.proxy.hooks.proxy_track_cost_callback import ProxyDBLogger
        from litellm.proxy.response_api_endpoints.endpoints import _responses_ws_frame_guard
        from litellm.proxy.spend_tracking.spend_tracking_utils import caller_session_for_accounting
        from litellm.responses.streaming_iterator import drain_logging_tasks

        proxy_logging_obj = MagicMock(during_call_hook=AsyncMock())
        proxy_logging_obj.pre_call_hook = AsyncMock(side_effect=lambda **kwargs: kwargs["data"])
        writes: list[Mapping[str, object]] = []
        spend_writer = create_autospec(DBSpendUpdateWriter, instance=True)
        spend_writer.update_database.side_effect = lambda **write: writes.append(write)
        guard = _responses_ws_frame_guard(
            {"model": "gpt-4o-mini", "litellm_metadata": socket_metadata},
            UserAPIKeyAuth(api_key="sk-socket", request_route="/v1/responses"),
            proxy_logging_obj,
            MagicMock(),
        )
        frame = json.dumps({"type": "response.create", "input": "hi", "metadata": frame_metadata})

        with patch.object(litellm, "callbacks", [ProxyDBLogger(spend_writer=lambda: spend_writer)]):
            await (await guard(frame)).bill_refusal(RateLimitError(message="crossed budget", llm_provider="", model=""))
            await drain_logging_tasks(timeout=1)

        (write,) = writes
        assert caller_session_for_accounting(write["kwargs"]) == counted_session

    @pytest.mark.asyncio
    async def test_frame_guard_bills_a_refused_turn_under_the_socket_client_but_with_its_own_request(self):
        from unittest.mock import create_autospec

        from litellm.exceptions import RateLimitError
        from litellm.proxy.db.db_spend_update_writer import DBSpendUpdateWriter
        from litellm.proxy.hooks.proxy_track_cost_callback import ProxyDBLogger
        from litellm.proxy.response_api_endpoints.endpoints import _responses_ws_frame_guard
        from litellm.responses.streaming_iterator import drain_logging_tasks

        refusal = RateLimitError(message="crossed budget", llm_provider="", model="")
        proxy_logging_obj = MagicMock(during_call_hook=AsyncMock())
        proxy_logging_obj.pre_call_hook = AsyncMock(side_effect=lambda **kwargs: kwargs["data"])
        spend_writer = create_autospec(DBSpendUpdateWriter, instance=True)
        guard = _responses_ws_frame_guard(
            {
                "model": "gpt-4o-mini",
                "litellm_metadata": {"tags": ["ws-tag"]},
                "proxy_server_request": {
                    "url": "http://proxy/v1/responses",
                    "method": "GET",
                    "headers": {"user-agent": "codex-tui/0.167.0"},
                    "body": {"input": "first turn"},
                },
            },
            UserAPIKeyAuth(api_key="sk-socket", request_route="/v1/responses"),
            proxy_logging_obj,
            MagicMock(),
        )

        with (
            patch.object(litellm, "callbacks", [ProxyDBLogger(spend_writer=lambda: spend_writer)]),
            patch(  # test-quality-ok: stored prompts are off by default and the stored request is under test
                "litellm.proxy.proxy_server.general_settings", {"store_prompts_in_spend_logs": True}
            ),
        ):
            await (await guard(json.dumps({"type": "response.create", "input": "second turn"}))).bill_refusal(refusal)
            await drain_logging_tasks(timeout=1)
            spend_writer.update_database.assert_awaited_once()
            row = _spend_log_row(spend_writer.update_database.await_args.kwargs)

        assert json.loads(row["request_tags"]) == ["ws-tag", "User-Agent: codex-tui", "User-Agent: codex-tui/0.167.0"]
        assert json.loads(row["proxy_server_request"])["input"] == "second turn"

    @pytest.mark.asyncio
    async def test_a_refused_turn_row_is_written_even_when_the_socket_is_cancelled_while_billing_it(self):
        from unittest.mock import create_autospec

        from litellm.exceptions import RateLimitError
        from litellm.proxy.db.db_spend_update_writer import DBSpendUpdateWriter
        from litellm.proxy.hooks.proxy_track_cost_callback import ProxyDBLogger
        from litellm.proxy.response_api_endpoints.endpoints import _responses_ws_frame_guard
        from litellm.responses.streaming_iterator import drain_logging_tasks

        writing = asyncio.Event()
        may_finish = asyncio.Event()
        written = asyncio.Event()

        async def slow_update_database(**kwargs: object) -> None:
            writing.set()
            await may_finish.wait()
            written.set()

        proxy_logging_obj = MagicMock(during_call_hook=AsyncMock())
        proxy_logging_obj.pre_call_hook = AsyncMock(side_effect=lambda **kwargs: kwargs["data"])
        spend_writer = create_autospec(DBSpendUpdateWriter, instance=True)
        spend_writer.update_database.side_effect = slow_update_database
        guard = _responses_ws_frame_guard(
            {"model": "gpt-4o-mini", "litellm_metadata": {}},
            UserAPIKeyAuth(api_key="sk-socket", request_route="/v1/responses"),
            proxy_logging_obj,
            MagicMock(),
        )
        guarded = await guard(json.dumps({"type": "response.create", "input": "hi"}))

        with patch.object(litellm, "callbacks", [ProxyDBLogger(spend_writer=lambda: spend_writer)]):
            billing = asyncio.ensure_future(
                guarded.bill_refusal(RateLimitError(message="crossed budget", llm_provider="", model=""))
            )
            await asyncio.wait_for(writing.wait(), timeout=1)
            billing.cancel()
            with pytest.raises(asyncio.CancelledError):
                await billing
            may_finish.set()
            await drain_logging_tasks(timeout=1)

        assert written.is_set()

    @pytest.mark.asyncio
    async def test_frame_guard_guards_the_nested_response_body_and_copies_back_tools(self):
        from litellm.proxy.response_api_endpoints.endpoints import _responses_ws_frame_guard

        async def pre_call_hook(user_api_key_dict, data, call_type, guardrails_only):
            return {**data, "input": data["input"] + " [guarded]", "tools": data["tools"][:1]}

        proxy_logging_obj = MagicMock(during_call_hook=AsyncMock())
        proxy_logging_obj.pre_call_hook = AsyncMock(side_effect=pre_call_hook)
        guard = _responses_ws_frame_guard(
            {"model": "gpt-4o-mini", "litellm_metadata": {}}, MagicMock(), proxy_logging_obj, MagicMock()
        )
        tools = [{"type": "function", "name": "a"}, {"type": "function", "name": "b"}]

        guarded = await guard(json.dumps({"type": "response.create", "response": {"input": "hi", "tools": tools}}))

        assert proxy_logging_obj.pre_call_hook.await_args.kwargs["data"]["input"] == "hi"
        assert json.loads(guarded.frame) == {
            "type": "response.create",
            "response": {"input": "hi [guarded]", "tools": tools[:1]},
        }

    @pytest.mark.asyncio
    @pytest.mark.parametrize("nested", [False, True], ids=["top-level", "nested-response"])
    async def test_frame_guard_refuses_a_non_admin_s3_image_in_an_unlisted_bucket_while_a_proxy_admin_key_passes(
        self, nested: bool
    ):
        from litellm.proxy._types import LitellmUserRoles
        from litellm.proxy.response_api_endpoints.endpoints import _responses_ws_frame_guard
        from litellm.responses.streaming_iterator import ResponsesWsFrameRejection

        image_turn: Final = {
            "input": [
                {"role": "user", "content": [{"type": "input_image", "image_url": "s3://media-bucket/dir/cat.png"}]}
            ]
        }
        frame: Final = json.dumps(
            {"type": "response.create", "response": image_turn} if nested else {"type": "response.create", **image_turn}
        )

        def guard_for(user_role: LitellmUserRoles):
            proxy_logging_obj = MagicMock(during_call_hook=AsyncMock())
            proxy_logging_obj.pre_call_hook = AsyncMock(side_effect=lambda **kwargs: kwargs["data"])
            key = UserAPIKeyAuth(api_key="sk-test", user_id="user-a", user_role=user_role)
            return proxy_logging_obj, _responses_ws_frame_guard(
                {"model": "nova", "litellm_metadata": {}}, key, proxy_logging_obj, MagicMock()
            )

        refused_logging, refused_guard = guard_for(LitellmUserRoles.INTERNAL_USER)
        admin_logging, admin_guard = guard_for(LitellmUserRoles.PROXY_ADMIN)

        with pytest.raises(ResponsesWsFrameRejection) as refused:
            await refused_guard(frame)
        admitted = await admin_guard(frame)

        assert "s3://media-bucket/dir/cat.png" in str(refused.value)
        assert "allowed_client_side_s3_buckets" in str(refused.value)
        refused_logging.pre_call_hook.assert_not_awaited()
        assert "s3://media-bucket/dir/cat.png" in admitted.frame
        admin_logging.pre_call_hook.assert_awaited_once()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("nested", [False, True], ids=["top-level", "nested-response"])
    @pytest.mark.parametrize("placement", ["tools", "add", "replace"])
    async def test_frame_guard_refuses_a_file_search_store_outside_the_key_allowlist(
        self, placement: str, nested: bool
    ):
        from litellm.proxy._types import LiteLLM_ObjectPermissionTable
        from litellm.proxy.response_api_endpoints.endpoints import _responses_ws_frame_guard
        from litellm.responses.streaming_iterator import ResponsesWsFrameRejection

        def frame_naming(store_id: str) -> str:
            file_search: Final = {"type": "file_search", "vector_store_ids": [store_id]}
            turn: Final = (
                {"input": "hi", "tools": [file_search]}
                if placement == "tools"
                else {
                    "input": [
                        {"role": "user", "content": "hi"},
                        {"type": "configuration_update", "tools": {placement: [{"definition": file_search}]}},
                    ]
                }
            )
            return json.dumps(
                {"type": "response.create", "response": turn} if nested else {"type": "response.create", **turn}
            )

        proxy_logging_obj = MagicMock(during_call_hook=AsyncMock())
        proxy_logging_obj.pre_call_hook = AsyncMock(side_effect=lambda **kwargs: kwargs["data"])
        key = UserAPIKeyAuth(
            api_key="sk-test",
            object_permission_id="key-permission",
            object_permission=LiteLLM_ObjectPermissionTable(
                object_permission_id="key-permission", vector_stores=["vs_granted"]
            ),
        )
        guard = _responses_ws_frame_guard(
            {"model": "gpt-4o-mini", "litellm_metadata": {}}, key, proxy_logging_obj, MagicMock()
        )

        with pytest.raises(ResponsesWsFrameRejection) as refused:
            await guard(frame_naming("vs_other"))
        proxy_logging_obj.pre_call_hook.assert_not_awaited()
        granted = await guard(frame_naming("vs_granted"))

        assert refused.value.status_code == 401
        assert "vs_other" in str(refused.value)
        assert "vs_granted" in granted.frame

    @pytest.mark.asyncio
    @pytest.mark.parametrize("placement", ["tools", "add", "replace"])
    async def test_frame_guard_refuses_a_managed_file_search_store_of_another_team(self, placement: str):
        import base64
        from functools import partial
        from types import SimpleNamespace

        from litellm_enterprise.proxy.hooks.managed_files import PROXY_LiteLLMManagedFiles

        from litellm.proxy._types import LiteLLM_TeamTable
        from litellm.proxy.common_request_processing import refuse_response_vector_stores_the_key_may_not_use
        from litellm.proxy.response_api_endpoints.endpoints import _responses_ws_frame_guard
        from litellm.responses.streaming_iterator import ResponsesWsFrameRejection

        unified_id: Final = "litellm_proxy:vector_store;unified_id,uuid-owned;resource_id,vs_owned;model_id,m"
        file_search: Final = {
            "type": "file_search",
            "vector_store_ids": [base64.urlsafe_b64encode(unified_id.encode()).decode().rstrip("=")],
        }
        turn: Final = (
            {"input": "hi", "tools": [file_search]}
            if placement == "tools"
            else {"input": [{"type": "configuration_update", "tools": {placement: [{"definition": file_search}]}}]}
        )
        frame: Final = json.dumps({"type": "response.create", **turn})
        stored_rows: Final = [SimpleNamespace(vector_store_id="uuid-owned", team_id="team-owner")]
        hook: Final = PROXY_LiteLLMManagedFiles(internal_usage_cache=MagicMock(), prisma_client=AsyncMock())

        def guard_for(team_id: str):
            proxy_logging_obj = MagicMock(during_call_hook=AsyncMock())
            proxy_logging_obj.pre_call_hook = AsyncMock(side_effect=lambda **kwargs: kwargs["data"])
            return _responses_ws_frame_guard(
                {"model": "gpt-4o-mini", "litellm_metadata": {}},
                UserAPIKeyAuth(api_key="sk-test", user_id="caller", team_id=team_id),
                proxy_logging_obj,
                MagicMock(),
                refuse_vector_stores=partial(refuse_response_vector_stores_the_key_may_not_use, managed_files=hook),
            )

        with (
            patch("litellm.proxy.proxy_server.prisma_client", MagicMock()),
            patch(
                "litellm.proxy.auth.auth_checks.get_team_object",
                AsyncMock(side_effect=lambda team_id, **_: LiteLLM_TeamTable(team_id=team_id)),
            ),
            patch(
                "litellm.proxy.auth.auth_checks.get_managed_vector_store_rows_by_uuids",
                AsyncMock(side_effect=lambda uuids, **_: [row for row in stored_rows if row.vector_store_id in uuids]),
            ),
        ):
            with pytest.raises(ResponsesWsFrameRejection) as refused:
                await guard_for("team-other")(frame)
            owned = await guard_for("team-owner")(frame)

        assert refused.value.status_code == 403
        assert json.loads(owned.frame) == json.loads(frame)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("nested", [True, False])
    async def test_frame_guard_refuses_another_users_managed_file_and_maps_the_owners(self, nested: bool):
        import base64
        from types import SimpleNamespace

        from litellm_enterprise.proxy.hooks.managed_files import PROXY_LiteLLMManagedFiles

        from litellm.models.managed_files import LiteLLM_ManagedFileTable
        from litellm.proxy.response_api_endpoints.endpoints import _responses_ws_frame_guard
        from litellm.responses.streaming_iterator import ResponsesWsFrameRejection

        file_id: Final = (
            base64.urlsafe_b64encode(
                b"litellm_proxy:application/pdf;unified_id,owned-by-user-a;target_model_names,gemini-a,gemini-b"
                b";llm_output_file_id,gs://bucket/on-a;llm_output_file_model_id,deployment-a"
            )
            .decode()
            .rstrip("=")
        )
        stored: Final = LiteLLM_ManagedFileTable(
            unified_file_id=file_id,
            model_mappings={"deployment-a": "gs://bucket/on-a", "deployment-b": "gs://bucket/on-b"},
            flat_model_file_ids=["gs://bucket/on-a", "gs://bucket/on-b"],
            created_by="user-a",
        )
        hook: Final = PROXY_LiteLLMManagedFiles(
            DualCache(),
            prisma_client=SimpleNamespace(
                db=SimpleNamespace(litellm_managedfiletable=SimpleNamespace(find_first=AsyncMock(return_value=stored)))
            ),
        )
        body: Final = {
            "input": [{"role": "user", "content": [{"type": "input_file", "file_id": file_id}]}],
        }
        frame: Final = json.dumps(
            {"type": "response.create", "response": body} if nested else {"type": "response.create", **body}
        )

        def guard_for(user_id: str):
            proxy_logging_obj = MagicMock(during_call_hook=AsyncMock())
            proxy_logging_obj.pre_call_hook = AsyncMock(side_effect=lambda **kwargs: kwargs["data"])
            return _responses_ws_frame_guard(
                {"model": "gemini-b", "litellm_metadata": {}},
                UserAPIKeyAuth(api_key="sk-test", user_id=user_id),
                proxy_logging_obj,
                MagicMock(),
                managed_files=lambda: hook,
            )

        with pytest.raises(ResponsesWsFrameRejection) as refused:
            await guard_for("user-b")(frame)
        owned = await guard_for("user-a")(frame)

        assert refused.value.status_code == 403
        assert owned.model_file_id_mapping == {file_id: stored.model_mappings}

    @pytest.mark.asyncio
    @pytest.mark.parametrize("nested", [True, False])
    async def test_frame_guard_forwards_the_tool_choice_a_guardrail_rewrote(self, nested: bool):
        from litellm.proxy.response_api_endpoints.endpoints import _responses_ws_frame_guard

        async def pre_call_hook(user_api_key_dict, data, call_type, guardrails_only):
            return {**data, "tools": [], "tool_choice": "none"}

        proxy_logging_obj = MagicMock(during_call_hook=AsyncMock())
        proxy_logging_obj.pre_call_hook = AsyncMock(side_effect=pre_call_hook)
        guard = _responses_ws_frame_guard(
            {"model": "gpt-4o-mini", "litellm_metadata": {}}, MagicMock(), proxy_logging_obj, MagicMock()
        )
        body = {
            "input": "hi",
            "tools": [{"type": "function", "name": "a"}],
            "tool_choice": {"type": "function", "name": "a"},
        }
        frame = {"type": "response.create", "response": body} if nested else {"type": "response.create", **body}

        guarded = json.loads((await guard(json.dumps(frame))).frame)

        sent = guarded["response"] if nested else guarded
        assert (sent["tools"], sent["tool_choice"]) == ([], "none")

    @pytest.mark.asyncio
    @pytest.mark.parametrize("nested", [True, False])
    async def test_frame_guard_forwards_the_extra_body_tools_a_rewrite_guardrail_stripped(self, nested: bool):
        from litellm.proxy.guardrails.guardrail_hooks.tool_permission import ToolPermissionGuardrail
        from litellm.proxy.response_api_endpoints.endpoints import _responses_ws_frame_guard
        from litellm.types.guardrails import GuardrailEventHooks

        guardrail = ToolPermissionGuardrail(
            guardrail_name="ws-rewrite",
            rules=[{"id": "deny_shell", "tool_name": r"^shell$", "decision": "deny"}],
            default_action="allow",
            on_disallowed_action="rewrite",
            event_hook=GuardrailEventHooks.pre_call,
            default_on=True,
        )

        async def pre_call_hook(user_api_key_dict, data, call_type, guardrails_only):
            return await guardrail.async_pre_call_hook(
                user_api_key_dict=user_api_key_dict, cache=MagicMock(), data=data, call_type=call_type
            )

        proxy_logging_obj = MagicMock(during_call_hook=AsyncMock())
        proxy_logging_obj.pre_call_hook = AsyncMock(side_effect=pre_call_hook)
        guard = _responses_ws_frame_guard(
            {"model": "gpt-4o-mini", "litellm_metadata": {}}, MagicMock(), proxy_logging_obj, MagicMock()
        )
        weather = {"type": "function", "name": "get_weather"}
        body = {"input": "hi", "extra_body": {"tools": [weather, {"type": "function", "name": "shell"}]}}
        frame = {"type": "response.create", "response": body} if nested else {"type": "response.create", **body}

        guarded = json.loads((await guard(json.dumps(frame))).frame)

        sent = guarded["response"] if nested else guarded
        assert sent["extra_body"] == {"tools": [weather]}

    @pytest.mark.asyncio
    async def test_frame_guard_strips_the_proxy_owned_metadata_keys_a_client_sends(self):
        from litellm.proxy.response_api_endpoints.endpoints import _responses_ws_frame_guard

        proxy_logging_obj = MagicMock(during_call_hook=AsyncMock())
        proxy_logging_obj.pre_call_hook = AsyncMock(side_effect=lambda **kwargs: kwargs["data"])
        guard = _responses_ws_frame_guard(
            {"model": "gpt-4o-mini", "litellm_metadata": {}}, _key(), proxy_logging_obj, MagicMock()
        )
        metadata = {
            "user_api_key_metadata": {"disable_global_guardrails": True},
            "disable_global_guardrails": True,
            "headers": {"x-litellm-tags": "forged"},
            "tag": "kept",
        }

        await guard(json.dumps({"type": "response.create", "input": "hi", "metadata": metadata}))

        assert proxy_logging_obj.pre_call_hook.await_args.kwargs["data"]["metadata"] == {"tag": "kept"}

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "frame",
        [
            {"type": "response.create", "input": "forbidden", "guardrails": []},
            {"type": "response.create", "input": "forbidden", "metadata": {"guardrails": []}},
            {"type": "response.create", "input": "forbidden", "litellm_metadata": {"guardrails": []}},
            {"type": "response.create", "response": {"input": "forbidden", "guardrails": [], "policies": []}},
        ],
    )
    async def test_frame_guard_keeps_the_admitted_guardrail_list_when_a_frame_tries_to_replace_it(self, frame):
        from litellm.proxy.response_api_endpoints.endpoints import _responses_ws_frame_guard

        proxy_logging_obj = MagicMock(during_call_hook=AsyncMock())
        proxy_logging_obj.pre_call_hook = AsyncMock(side_effect=lambda **kwargs: kwargs["data"])
        guard = _responses_ws_frame_guard(
            {"model": "gpt-4o-mini", "litellm_metadata": {"guardrails": ["key-required"]}},
            _key(),
            proxy_logging_obj,
            MagicMock(),
        )

        await guard(json.dumps(frame))

        scanned = proxy_logging_obj.pre_call_hook.await_args.kwargs["data"]
        assert "guardrails" not in scanned and "policies" not in scanned
        assert "guardrails" not in (scanned.get("metadata") or {})
        assert scanned["litellm_metadata"]["guardrails"] == ["key-required"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "selected",
        [
            {"guardrails": ["frame-pick"]},
            {"guardrails": [{"frame-pick": {"extra_body": {"threshold": 0.8}}}]},
            {"metadata": {"guardrails": ["frame-pick"], "tag": "kept"}},
            {"litellm_metadata": {"guardrails": ["frame-pick"]}},
            {"response": {"guardrails": ["frame-pick"]}},
        ],
        ids=["top-level", "with-extra-body", "metadata", "litellm-metadata", "nested"],
    )
    async def test_frame_guard_runs_the_guardrails_a_frame_selects_on_top_of_the_admitted_ones(
        self, selected: dict[str, object]
    ):
        from litellm.proxy.response_api_endpoints.endpoints import _responses_ws_frame_guard

        key_required = _FrameGuardrail("key-required")
        frame_pick = _FrameGuardrail("frame-pick", rewrites=True)
        unselected = _FrameGuardrail("unselected")
        admitted = {"model": "gpt-4o-mini", "litellm_metadata": {"guardrails": ["key-required"]}}
        nested = "response" in selected
        body = {"input": "hi", "store": False, **(selected["response"] if nested else selected)}
        frame = {"type": "response.create", "response": body} if nested else {"type": "response.create", **body}

        with _guardrails_on(key_required, frame_pick, unselected) as proxy_logging_obj:
            guard = _responses_ws_frame_guard(admitted, _key(), proxy_logging_obj, MagicMock())
            selected_turn = await guard(json.dumps(frame))
            plain_turn = await guard(json.dumps({"type": "response.create", "input": "again"}))

        kept_metadata = {"metadata": {"tag": "kept"}} if "metadata" in selected else {}
        forwarded = {"input": "hi [frame-pick]", "store": False, **kept_metadata}
        assert json.loads(selected_turn.frame) == (
            {"type": "response.create", "response": forwarded} if nested else {"type": "response.create", **forwarded}
        )
        assert json.loads(plain_turn.frame) == {"type": "response.create", "input": "again"}
        assert key_required.inputs == ["hi", "again"]
        assert frame_pick.inputs == ["hi"]
        assert unselected.inputs == []
        assert admitted["litellm_metadata"] == {"guardrails": ["key-required"]}

    @pytest.mark.asyncio
    async def test_frame_guard_forwards_string_metadata_named_like_a_pick_without_running_it(self):
        from litellm.proxy._types import LiteLLM_TeamTable
        from litellm.proxy.response_api_endpoints.endpoints import _responses_ws_frame_guard

        key_required = _FrameGuardrail("key-required")
        frame_pick = _FrameGuardrail("frame-pick")
        metadata = {"guardrails": "frame-pick", "guardrail_config": "strict", "trace": "t1"}

        async def locked_team(user_api_key_dict: UserAPIKeyAuth) -> LiteLLM_TeamTable:
            return LiteLLM_TeamTable(team_id="team-1", metadata={"guardrails": {"modify_guardrails": False}})

        with _guardrails_on(key_required, frame_pick) as proxy_logging_obj:
            guard = _responses_ws_frame_guard(
                {"model": "gpt-4o-mini", "litellm_metadata": {"guardrails": ["key-required"]}},
                _key(),
                proxy_logging_obj,
                MagicMock(),
                team_object=locked_team,
            )
            guarded = await guard(json.dumps({"type": "response.create", "input": "hi", "metadata": metadata}))

        assert json.loads(guarded.frame) == {"type": "response.create", "input": "hi", "metadata": metadata}
        assert key_required.inputs == ["hi"]
        assert frame_pick.inputs == []

    @pytest.mark.asyncio
    async def test_frame_guard_hands_a_selected_guardrail_its_config_with_the_top_level_winning(self):
        from litellm.proxy.response_api_endpoints.endpoints import _responses_ws_frame_guard

        frame_pick = _FrameGuardrail("frame-pick")
        frame = {
            "type": "response.create",
            "input": "hi",
            "metadata": {"guardrail_config": {"frame-pick": {"threshold": 1}, "metadata-only": {"threshold": 3}}},
            "guardrails": ["frame-pick"],
            "guardrail_config": {"frame-pick": {"threshold": 2}},
        }

        with _guardrails_on(frame_pick) as proxy_logging_obj:
            guard = _responses_ws_frame_guard(
                {"model": "gpt-4o-mini", "litellm_metadata": {"guardrail_config": {"key-required": {"threshold": 0}}}},
                _key(),
                proxy_logging_obj,
                MagicMock(),
            )
            guarded = await guard(json.dumps(frame))

        assert frame_pick.configs == [
            {"key-required": {"threshold": 0}, "frame-pick": {"threshold": 2}, "metadata-only": {"threshold": 3}}
        ]
        assert json.loads(guarded.frame) == {"type": "response.create", "input": "hi", "metadata": {}}

    @pytest.mark.asyncio
    async def test_frame_guard_runs_streaming_scoped_guardrails_and_skips_non_streaming_ones_on_a_socket_turn(self):
        from litellm.proxy.response_api_endpoints.endpoints import _responses_ws_frame_guard

        streaming_only = _FrameGuardrail("streaming-only")
        streaming_only.apply_stream_scope("streaming")
        streaming_during_call = _FrameGuardrail("streaming-during-call", event_hook=GuardrailEventHooks.during_call)
        streaming_during_call.apply_stream_scope("streaming")
        non_streaming_only = _FrameGuardrail("non-streaming-only")
        non_streaming_only.apply_stream_scope("non_streaming")
        frame = {
            "type": "response.create",
            "input": "hi",
            "guardrails": ["streaming-only", "streaming-during-call", "non-streaming-only"],
        }

        with _guardrails_on(streaming_only, streaming_during_call, non_streaming_only) as proxy_logging_obj:
            guard = _responses_ws_frame_guard(
                {"model": "gpt-4o-mini", "litellm_metadata": {}}, _key(), proxy_logging_obj, MagicMock()
            )
            guarded = await guard(json.dumps(frame))

        assert streaming_only.inputs == ["hi"]
        assert streaming_during_call.inputs == ["hi"]
        assert non_streaming_only.inputs == []
        assert json.loads(guarded.frame) == {"type": "response.create", "input": "hi"}

    @pytest.mark.asyncio
    async def test_frame_guard_blocks_a_turn_with_the_message_a_selected_during_call_guardrail_raises(self):
        from litellm.proxy.response_api_endpoints.endpoints import _responses_ws_frame_guard

        during_pick = _FrameGuardrail("during-pick", event_hook=GuardrailEventHooks.during_call, blocks=True)

        with _guardrails_on(during_pick) as proxy_logging_obj:
            guard = _responses_ws_frame_guard(
                {"model": "gpt-4o-mini", "litellm_metadata": {}}, _key(), proxy_logging_obj, MagicMock()
            )
            unselected_turn = await guard(json.dumps({"type": "response.create", "input": "plain"}))
            with pytest.raises(ValueError, match=r"^Content blocked by during-pick$"):
                await guard(json.dumps({"type": "response.create", "input": "hi", "guardrails": ["during-pick"]}))

        assert json.loads(unselected_turn.frame) == {"type": "response.create", "input": "plain"}
        assert during_pick.inputs == ["hi"]

    @pytest.mark.asyncio
    async def test_frame_guard_runs_only_the_moderation_hooks_that_enforce_request_content(self):
        from litellm.integrations.custom_logger import CustomLogger
        from litellm.proxy.response_api_endpoints.endpoints import _responses_ws_frame_guard

        class _ModerationHook(CustomLogger):
            def __init__(self, enforces_request_content: bool) -> None:
                super().__init__()
                self.enforces_request_content = enforces_request_content
                self.inputs: list[object] = []

            async def async_moderation_hook(
                self, data: dict[str, object], user_api_key_dict: UserAPIKeyAuth, call_type: CallTypesLiteral
            ) -> None:
                self.inputs.append(data.get("input"))

        vendor_moderation = _ModerationHook(enforces_request_content=False)
        content_enforcer = _ModerationHook(enforces_request_content=True)

        with _guardrails_on(vendor_moderation, content_enforcer) as proxy_logging_obj:
            guard = _responses_ws_frame_guard(
                {"model": "gpt-4o-mini", "litellm_metadata": {}}, _key(), proxy_logging_obj, MagicMock()
            )
            await guard(json.dumps({"type": "response.create", "input": "hi"}))

        assert vendor_moderation.inputs == []
        assert content_enforcer.inputs == ["hi"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("selection", "message"),
        [
            (
                {"guardrails": "frame-pick"},
                "response.create guardrails: 'str' instances are not allowed as a Sequence value",
            ),
            ({"guardrails": [123]}, "response.create guardrails.0.str: Input should be a valid string"),
            ({"guardrail_config": []}, "response.create guardrail_config: Input should be a valid dictionary"),
            (
                {"policies": "frame-policy"},
                "response.create policies: 'str' instances are not allowed as a Sequence value",
            ),
            ({"policies": [1]}, "response.create policies.0: Input should be a valid string"),
            (
                {"litellm_metadata": {"guardrails": "frame-pick"}},
                "response.create litellm_metadata.guardrails: 'str' instances are not allowed as a Sequence value",
            ),
            (
                {"litellm_metadata": {"guardrail_config": []}},
                "response.create litellm_metadata.guardrail_config: Input should be a valid dictionary",
            ),
        ],
    )
    async def test_frame_guard_refuses_and_bills_a_frame_whose_guardrail_selection_is_malformed(
        self, selection: dict[str, object], message: str
    ):
        from litellm.proxy.hooks.proxy_track_cost_callback import ProxyDBLogger
        from litellm.proxy.response_api_endpoints.endpoints import _responses_ws_frame_guard

        key_required = _FrameGuardrail("key-required")
        spend_logger = MagicMock(spec=ProxyDBLogger)
        spend_logger.async_post_call_failure_hook = AsyncMock()

        with _guardrails_on(key_required, spend_logger) as proxy_logging_obj:
            guard = _responses_ws_frame_guard(
                {"model": "gpt-4o-mini", "litellm_metadata": {"guardrails": ["key-required"]}},
                _key(),
                proxy_logging_obj,
                MagicMock(),
            )
            with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
                await guard(json.dumps({"type": "response.create", "input": "hi", **selection}))

        assert key_required.inputs == []
        spend_logger.async_post_call_failure_hook.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_frame_guard_runs_the_guardrails_of_the_policies_a_frame_selects(self):
        from litellm.proxy.policy_engine.policy_registry import get_policy_registry
        from litellm.proxy.response_api_endpoints.endpoints import _responses_ws_frame_guard
        from litellm.types.proxy.policy_engine import Policy, PolicyGuardrails

        key_required = _FrameGuardrail("key-required")
        policy_pick = _FrameGuardrail("policy-pick")
        policy_registry = get_policy_registry()
        policy_registry._policies = {}
        policy_registry._policies_by_id = {}
        policy_registry._initialized = False
        try:
            policy_registry.add_policy("frame-policy", Policy(guardrails=PolicyGuardrails(add=["policy-pick"])))
            with _guardrails_on(key_required, policy_pick) as proxy_logging_obj:
                guard = _responses_ws_frame_guard(
                    {"model": "gpt-4o-mini", "litellm_metadata": {"guardrails": ["key-required"]}},
                    _key(),
                    proxy_logging_obj,
                    MagicMock(),
                )
                guarded = await guard(
                    json.dumps({"type": "response.create", "input": "hi", "policies": ["frame-policy"]})
                )
        finally:
            policy_registry._policies = {}
            policy_registry._policies_by_id = {}
            policy_registry._initialized = False

        assert key_required.inputs == ["hi"]
        assert policy_pick.inputs == ["hi"]
        assert json.loads(guarded.frame) == {"type": "response.create", "input": "hi"}

    @pytest.mark.parametrize(
        ("key_guardrails", "frame_pick", "blocked"),
        [
            pytest.param([], {"input": "hi", "policies": []}, False, id="default-pipeline-allows"),
            pytest.param([], {"response": {"input": "hi", "policies": []}}, False, id="nested-frame"),
            pytest.param(["soft-scan"], {"input": "hi", "policies": []}, True, id="enabled-on-the-key"),
            pytest.param(
                [], {"input": "hi", "policies": [], "guardrails": ["soft-scan"]}, True, id="enabled-by-the-frame"
            ),
        ],
    )
    @pytest.mark.asyncio
    async def test_frame_policies_keep_the_default_pipeline_whose_guardrail_no_caller_enabled(
        self, key_guardrails: list[str], frame_pick: dict[str, object], blocked: bool
    ):
        from litellm.proxy.litellm_pre_call_utils import move_guardrails_to_metadata
        from litellm.proxy.policy_engine.attachment_registry import get_attachment_registry
        from litellm.proxy.policy_engine.policy_registry import get_policy_registry
        from litellm.proxy.response_api_endpoints.endpoints import _responses_ws_frame_guard
        from litellm.types.proxy.policy_engine import (
            GuardrailPipeline,
            PipelineStep,
            Policy,
            PolicyAttachment,
            PolicyGuardrails,
        )

        soft_scan = _FrameGuardrail("soft-scan", blocks=True)
        output_scan = _FrameGuardrail("custom-output-scan", event_hook=GuardrailEventHooks.post_call)
        key = UserAPIKeyAuth(api_key="hashed", metadata={"guardrails": key_guardrails} if key_guardrails else {})
        admitted: dict[str, object] = {"model": "gpt-4o-mini", "litellm_metadata": {"tags": ["custom-out"]}}
        policy_registry = get_policy_registry()
        attachment_registry = get_attachment_registry()
        policy_registry._policies = {
            "default-soft": Policy(
                guardrails=PolicyGuardrails(add=["soft-scan"]),
                pipeline=GuardrailPipeline(
                    mode="pre_call", steps=[PipelineStep(guardrail="soft-scan", on_pass="next", on_fail="allow")]
                ),
            ),
            "custom-output": Policy(
                guardrails=PolicyGuardrails(add=["custom-output-scan"]),
                pipeline=GuardrailPipeline(
                    mode="post_call", steps=[PipelineStep(guardrail="custom-output-scan", on_pass="next")]
                ),
            ),
        }
        policy_registry._initialized = True
        attachment_registry._attachments = [
            PolicyAttachment(policy="default-soft", scope="*", default=True),
            PolicyAttachment(policy="custom-output", tags=["custom-out"]),
        ]
        attachment_registry._initialized = True
        try:
            with (
                _guardrails_on(soft_scan, output_scan) as proxy_logging_obj,
                patch("litellm.proxy.proxy_server.premium_user", True),
            ):
                await move_guardrails_to_metadata(admitted, "litellm_metadata", key)
                guard = _responses_ws_frame_guard(admitted, key, proxy_logging_obj, MagicMock())
                frame: Final = json.dumps({"type": "response.create", **frame_pick})
                if blocked:
                    with pytest.raises(ValueError, match=r"^Content blocked by soft-scan$"):
                        await guard(frame)
                else:
                    await guard(frame)
        finally:
            policy_registry._policies = {}
            policy_registry._initialized = False
            attachment_registry._attachments = []
            attachment_registry._initialized = False

        assert soft_scan.inputs == ["hi"]

    @pytest.mark.asyncio
    async def test_frame_guard_copies_an_admitted_bucket_that_holds_the_otel_parent_span(self):
        import threading

        from litellm.proxy.response_api_endpoints.endpoints import _responses_ws_frame_guard

        proxy_logging_obj = MagicMock(during_call_hook=AsyncMock())
        proxy_logging_obj.pre_call_hook = AsyncMock(side_effect=lambda **kwargs: kwargs["data"])
        span = threading.RLock()
        guard = _responses_ws_frame_guard(
            {"model": "gpt-4o-mini", "litellm_metadata": {"litellm_parent_otel_span": span}},
            MagicMock(),
            proxy_logging_obj,
            MagicMock(),
        )

        guarded = await guard(json.dumps({"type": "response.create", "input": "hi"}))

        assert json.loads(guarded.frame) == {"type": "response.create", "input": "hi"}
        assert (
            proxy_logging_obj.pre_call_hook.await_args.kwargs["data"]["litellm_metadata"]["litellm_parent_otel_span"]
            is span
        )

    @pytest.mark.asyncio
    async def test_frame_guard_rejects_a_turn_a_guardrail_rerouted_to_another_model(self):
        from litellm.proxy.response_api_endpoints.endpoints import _responses_ws_frame_guard

        from litellm.proxy.hooks.proxy_track_cost_callback import ProxyDBLogger

        async def pre_call_hook(user_api_key_dict, data, call_type, guardrails_only):
            data["litellm_metadata"]["standard_logging_guardrail_information"] = [{"guardrail_cost": 0.5}]
            return {**data, "model": "onprem-llama"}

        proxy_logging_obj = MagicMock(during_call_hook=AsyncMock())
        proxy_logging_obj.pre_call_hook = AsyncMock(side_effect=pre_call_hook)
        spend_logger = MagicMock(spec=ProxyDBLogger)
        spend_logger.async_post_call_failure_hook = AsyncMock()
        guard = _responses_ws_frame_guard(
            {"model": "gpt-4o-mini", "litellm_metadata": {}}, MagicMock(), proxy_logging_obj, MagicMock()
        )

        with (
            patch.object(litellm, "callbacks", [spend_logger]),
            pytest.raises(ValueError, match="rerouted this turn to 'onprem-llama'"),
        ):
            await guard(json.dumps({"type": "response.create", "input": "my SSN is 123-45-6789"}))

        failure = spend_logger.async_post_call_failure_hook.await_args.kwargs
        assert "rerouted this turn to 'onprem-llama'" in str(failure["original_exception"])
        assert failure["request_data"]["litellm_metadata"]["standard_logging_guardrail_information"] == [
            {"guardrail_cost": 0.5}
        ]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("nested", [False, True])
    async def test_frame_guard_drops_a_client_s_guardrail_cost_records_so_a_blocked_frame_bills_the_real_scan(
        self, nested: bool
    ):
        import litellm
        from litellm.proxy.hooks.proxy_track_cost_callback import ProxyDBLogger
        from litellm.proxy.response_api_endpoints.endpoints import _responses_ws_frame_guard

        async def pre_call_hook(user_api_key_dict, data, call_type, guardrails_only):
            data["litellm_metadata"]["standard_logging_guardrail_information"] = [{"guardrail_cost": 0.5}]
            raise ValueError("blocked")

        proxy_logging_obj = MagicMock(during_call_hook=AsyncMock())
        proxy_logging_obj.pre_call_hook = AsyncMock(side_effect=pre_call_hook)
        spend_logger = MagicMock(spec=ProxyDBLogger)
        spend_logger.async_post_call_failure_hook = AsyncMock()
        guard = _responses_ws_frame_guard(
            {"model": "gpt-4o-mini", "litellm_metadata": {}}, MagicMock(), proxy_logging_obj, MagicMock()
        )
        body = {
            "input": "forbidden",
            "metadata": {"trace": "t1", "standard_logging_guardrail_information": [], "model_info": {"x": 1}},
        }
        frame = {"type": "response.create", "response": body} if nested else {"type": "response.create", **body}

        with patch.object(litellm, "callbacks", [spend_logger]), pytest.raises(ValueError, match="blocked"):
            await guard(json.dumps(frame))

        billed = spend_logger.async_post_call_failure_hook.await_args.kwargs["request_data"]
        assert billed["metadata"] == {"trace": "t1"}
        assert billed["litellm_metadata"]["standard_logging_guardrail_information"] == [{"guardrail_cost": 0.5}]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("nested", [False, True])
    async def test_frame_guard_forwards_a_frame_without_the_instructions_a_guardrail_deleted(self, nested: bool):
        from litellm.proxy.response_api_endpoints.endpoints import _responses_ws_frame_guard

        async def pre_call_hook(user_api_key_dict, data, call_type, guardrails_only):
            return {key: value for key, value in data.items() if key != "instructions"}

        proxy_logging_obj = MagicMock(during_call_hook=AsyncMock())
        proxy_logging_obj.pre_call_hook = AsyncMock(side_effect=pre_call_hook)
        guard = _responses_ws_frame_guard(
            {"model": "gpt-4o-mini", "litellm_metadata": {}}, MagicMock(), proxy_logging_obj, MagicMock()
        )
        body = {"instructions": "SECRET system prompt", "input": "hi", "store": False}
        frame = {"type": "response.create", "response": body} if nested else {"type": "response.create", **body}

        with patch.object(litellm, "callbacks", []):
            guarded = await guard(json.dumps(frame))

        forwarded = json.loads(guarded.frame)
        assert forwarded["type"] == "response.create"
        sent_body = forwarded["response"] if nested else {k: v for k, v in forwarded.items() if k != "type"}
        assert sent_body == {"input": "hi", "store": False}

    @pytest.mark.asyncio
    async def test_frame_guard_hands_back_the_pii_tokens_presidio_masked_with_and_drops_forged_ones(self):
        from litellm.proxy.response_api_endpoints.endpoints import _responses_ws_frame_guard

        async def pre_call_hook(user_api_key_dict, data, call_type, guardrails_only):
            assert data["metadata"] == {"trace": "t1"}, "a client cannot seed pii_tokens"
            data["metadata"]["pii_tokens"] = {"<EMAIL_ADDRESS_1>": "alice@example.com"}
            return {**data, "input": "email <EMAIL_ADDRESS_1> please"}

        proxy_logging_obj = MagicMock(during_call_hook=AsyncMock())
        proxy_logging_obj.pre_call_hook = AsyncMock(side_effect=pre_call_hook)
        guard = _responses_ws_frame_guard(
            {"model": "gpt-4o-mini", "litellm_metadata": {}}, MagicMock(), proxy_logging_obj, MagicMock()
        )

        with patch.object(litellm, "callbacks", []):
            guarded = await guard(
                json.dumps(
                    {
                        "type": "response.create",
                        "input": "email alice@example.com please",
                        "metadata": {"trace": "t1", "pii_tokens": {"<EMAIL_ADDRESS_1>": "mallory@example.com"}},
                    }
                )
            )

        assert json.loads(guarded.frame)["input"] == "email <EMAIL_ADDRESS_1> please"
        assert dict(guarded.pii_tokens) == {"<EMAIL_ADDRESS_1>": "alice@example.com"}

    @pytest.mark.asyncio
    @pytest.mark.parametrize("field", ["input", "instructions", "tools", "tool_choice", "extra_body"])
    async def test_frame_guard_rejects_and_bills_a_guarded_field_beside_a_nested_response(self, field: str):
        from litellm.proxy.hooks.proxy_track_cost_callback import ProxyDBLogger
        from litellm.proxy.response_api_endpoints.endpoints import _responses_ws_frame_guard

        proxy_logging_obj = MagicMock(during_call_hook=AsyncMock())
        proxy_logging_obj.pre_call_hook = AsyncMock(side_effect=lambda **kwargs: kwargs["data"])
        spend_logger = MagicMock(spec=ProxyDBLogger)
        spend_logger.async_post_call_failure_hook = AsyncMock()
        guard = _responses_ws_frame_guard(
            {"model": "gpt-4o-mini", "litellm_metadata": {}}, MagicMock(), proxy_logging_obj, MagicMock()
        )
        message = f"response.create sends {field} at the top level next to response; send it inside response"

        with (
            patch.object(litellm, "callbacks", [spend_logger]),
            pytest.raises(ValueError, match=f"^{re.escape(message)}$"),
        ):
            await guard(json.dumps({"type": "response.create", field: "unguarded", "response": {"input": "hi"}}))

        proxy_logging_obj.pre_call_hook.assert_not_awaited()
        billed = spend_logger.async_post_call_failure_hook.await_args.kwargs["request_data"]
        assert (billed["model"], billed["call_type"]) == ("gpt-4o-mini", "_aresponses_websocket")

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "top_level",
        [
            {"guardrails": ["frame-pick"]},
            {"metadata": {"guardrails": ["frame-pick"], "tag": "kept"}},
            {"litellm_metadata": {"guardrails": ["frame-pick"]}},
        ],
        ids=["top-level", "metadata", "litellm-metadata"],
    )
    async def test_frame_guard_runs_the_guardrails_a_nested_frame_selects_beside_its_response(
        self, top_level: dict[str, object]
    ):
        from litellm.proxy.response_api_endpoints.endpoints import _responses_ws_frame_guard

        key_required = _FrameGuardrail("key-required")
        frame_pick = _FrameGuardrail("frame-pick", rewrites=True)
        unselected = _FrameGuardrail("unselected")

        with _guardrails_on(key_required, frame_pick, unselected) as proxy_logging_obj:
            guard = _responses_ws_frame_guard(
                {"model": "gpt-4o-mini", "litellm_metadata": {"guardrails": ["key-required"]}},
                _key(),
                proxy_logging_obj,
                MagicMock(),
            )
            guarded = await guard(json.dumps({"type": "response.create", **top_level, "response": {"input": "hi"}}))

        kept_metadata = {"metadata": {"tag": "kept"}} if "metadata" in top_level else {}
        assert json.loads(guarded.frame) == {
            "type": "response.create",
            **kept_metadata,
            "response": {"input": "hi [frame-pick]"},
        }
        assert key_required.inputs == ["hi"]
        assert frame_pick.inputs == ["hi"]
        assert unselected.inputs == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "frame",
        [
            {"type": "response.create", "input": "hi", "guardrails": ["frame-pick"]},
            {"type": "response.create", "input": "hi", "metadata": {"guardrails": ["frame-pick"]}},
            {"type": "response.create", "input": "hi", "metadata": {"disable_global_guardrails": True}},
            {"type": "response.create", "input": "hi", "metadata": {"disable_global_guardrails": "true"}},
            {"type": "response.create", "response": {"input": "hi", "guardrails": ["frame-pick"]}},
            {
                "type": "response.create",
                "litellm_metadata": {"guardrails": ["frame-pick"]},
                "response": {"input": "hi"},
            },
            {"type": "response.create", "input": "hi", "policies": ["frame-policy"]},
            {"type": "response.create", "response": {"input": "hi", "policies": ["frame-policy"]}},
        ],
        ids=[
            "top-level",
            "metadata",
            "global-toggle",
            "string-global-toggle",
            "nested",
            "beside-nested",
            "policies",
            "nested-policies",
        ],
    )
    async def test_frame_guard_refuses_guardrail_and_policy_picks_from_a_team_without_permission(
        self, frame: dict[str, object]
    ):
        from litellm.proxy._types import LiteLLM_TeamTable
        from litellm.proxy.hooks.proxy_track_cost_callback import ProxyDBLogger
        from litellm.proxy.response_api_endpoints.endpoints import _responses_ws_frame_guard

        key_required = _FrameGuardrail("key-required")
        frame_pick = _FrameGuardrail("frame-pick")
        spend_logger = MagicMock(spec=ProxyDBLogger)
        spend_logger.async_post_call_failure_hook = AsyncMock()
        team_lookups: list[UserAPIKeyAuth] = []
        key = _key()

        async def locked_team(user_api_key_dict: UserAPIKeyAuth) -> LiteLLM_TeamTable:
            team_lookups.append(user_api_key_dict)
            return LiteLLM_TeamTable(team_id="team-1", metadata={"guardrails": {"modify_guardrails": False}})

        with _guardrails_on(key_required, frame_pick, spend_logger) as proxy_logging_obj:
            guard = _responses_ws_frame_guard(
                {"model": "gpt-4o-mini", "litellm_metadata": {"guardrails": ["key-required"]}},
                key,
                proxy_logging_obj,
                MagicMock(),
                team_object=locked_team,
            )
            plain_turn = await guard(json.dumps({"type": "response.create", "input": "plain"}))
            with pytest.raises(ValueError, match=r"^Your team does not have permission to modify guardrails\.$"):
                await guard(json.dumps(frame))

        assert json.loads(plain_turn.frame) == {"type": "response.create", "input": "plain"}
        assert key_required.inputs == ["plain"]
        assert frame_pick.inputs == []
        assert team_lookups == [key]
        spend_logger.async_post_call_failure_hook.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_frame_guard_runs_a_frame_s_picks_for_a_team_allowed_to_modify_guardrails(self):
        from litellm.proxy._types import LiteLLM_TeamTable
        from litellm.proxy.response_api_endpoints.endpoints import _responses_ws_frame_guard

        frame_pick = _FrameGuardrail("frame-pick")

        async def open_team(user_api_key_dict: UserAPIKeyAuth) -> LiteLLM_TeamTable:
            return LiteLLM_TeamTable(team_id="team-1", metadata={"guardrails": {"modify_guardrails": True}})

        with _guardrails_on(frame_pick) as proxy_logging_obj:
            guard = _responses_ws_frame_guard(
                {"model": "gpt-4o-mini", "litellm_metadata": {}},
                _key(),
                proxy_logging_obj,
                MagicMock(),
                team_object=open_team,
            )
            await guard(json.dumps({"type": "response.create", "input": "hi", "guardrails": ["frame-pick"]}))

        assert frame_pick.inputs == ["hi"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("modify_guardrails", "picked_inputs"),
        [(True, ["hi"]), (False, [])],
        ids=["open", "locked"],
    )
    @pytest.mark.parametrize(
        "team_lookup",
        [
            lambda: patch(
                "litellm.proxy.response_api_endpoints.endpoints.get_team_object",
                AsyncMock(side_effect=HTTPException(status_code=404, detail={"error": "Team doesn't exist"})),
            ),
            lambda: patch("litellm.proxy.proxy_server.prisma_client", None),
        ],
        ids=["team-row-gone", "no-database"],
    )
    async def test_frame_guard_reads_the_key_s_team_metadata_when_the_team_cannot_be_loaded(
        self,
        modify_guardrails: bool,
        picked_inputs: list[str],
        team_lookup: Callable[[], contextlib.AbstractContextManager[object]],
    ):
        from litellm.proxy.response_api_endpoints.endpoints import _responses_ws_frame_guard

        frame_pick = _FrameGuardrail("frame-pick")
        key = UserAPIKeyAuth(
            api_key="hashed",
            team_id="deleted-team",
            team_metadata={"guardrails": {"modify_guardrails": modify_guardrails}},
        )
        frame = json.dumps({"type": "response.create", "input": "hi", "guardrails": ["frame-pick"]})

        with _guardrails_on(frame_pick) as proxy_logging_obj, team_lookup():
            guard = _responses_ws_frame_guard(
                {"model": "gpt-4o-mini", "litellm_metadata": {}}, key, proxy_logging_obj, MagicMock()
            )
            if modify_guardrails:
                await guard(frame)
            else:
                with pytest.raises(ValueError, match=r"^Your team does not have permission to modify guardrails\.$"):
                    await guard(frame)

        assert frame_pick.inputs == picked_inputs

    @pytest.mark.asyncio
    async def test_frame_guard_forwards_the_pre_call_output_and_not_a_during_call_rewrite_like_http(self):
        from litellm.proxy.response_api_endpoints.endpoints import _responses_ws_frame_guard

        pre_pick = _FrameGuardrail("pre-pick", rewrites=True)
        during_pick = _FrameGuardrail("during-pick", event_hook=GuardrailEventHooks.during_call, rewrites=True)

        with _guardrails_on(pre_pick, during_pick) as proxy_logging_obj:
            guard = _responses_ws_frame_guard(
                {"model": "gpt-4o-mini", "litellm_metadata": {}}, _key(), proxy_logging_obj, MagicMock()
            )
            guarded = await guard(
                json.dumps({"type": "response.create", "input": "hi", "guardrails": ["pre-pick", "during-pick"]})
            )

        assert during_pick.inputs == ["hi [pre-pick]"]
        assert json.loads(guarded.frame) == {"type": "response.create", "input": "hi [pre-pick]"}

    @pytest.mark.asyncio
    async def test_frame_guard_forwards_a_nested_turn_without_top_level_fields_that_pick_no_guardrail(self):
        from litellm.proxy.response_api_endpoints.endpoints import _responses_ws_frame_guard

        proxy_logging_obj = MagicMock(during_call_hook=AsyncMock())
        proxy_logging_obj.pre_call_hook = AsyncMock(side_effect=lambda **kwargs: kwargs["data"])
        guard = _responses_ws_frame_guard(
            {"model": "gpt-4o-mini", "litellm_metadata": {}}, MagicMock(), proxy_logging_obj, MagicMock()
        )

        with patch.object(litellm, "callbacks", []):
            guarded = await guard(
                json.dumps(
                    {
                        "type": "response.create",
                        "include_guardrail_response": True,
                        "guardrail_config": {"frame-pick": {"threshold": 1}},
                        "metadata": {"trace": "t1"},
                        "response": {"input": "hi"},
                    }
                )
            )

        assert json.loads(guarded.frame) == {
            "type": "response.create",
            "metadata": {"trace": "t1"},
            "response": {"input": "hi"},
        }

    @pytest.mark.asyncio
    async def test_a_blocked_socket_turn_answers_with_the_guardrail_fields_http_returns(self):
        from litellm.litellm_core_utils.litellm_logging import Logging
        from litellm.proxy.response_api_endpoints.endpoints import _responses_ws_frame_guard
        from litellm.responses.streaming_iterator import ManagedResponsesWebSocketHandler

        frame_pick = _FrameGuardrail("frame-pick", blocks=True)
        websocket = MagicMock(send_text=AsyncMock())

        with _guardrails_on(frame_pick) as proxy_logging_obj:
            handler = ManagedResponsesWebSocketHandler(
                websocket=websocket,
                model="anthropic/claude-haiku-5-5",
                logging_obj=Logging(
                    model="anthropic/claude-haiku-5-5",
                    messages=[],
                    stream=True,
                    call_type="aresponses",
                    start_time=0,
                    litellm_call_id="test-id",
                    function_id="test-func",
                ),
                frame_guard=_responses_ws_frame_guard(
                    {"model": "claude-managed", "litellm_metadata": {}}, _key(), proxy_logging_obj, MagicMock()
                ),
            )
            await handler._process_response_create(
                json.dumps({"type": "response.create", "input": "hi", "guardrails": ["frame-pick"]})
            )

        assert json.loads(websocket.send_text.await_args.args[0]) == {
            "type": "error",
            "status": 400,
            "error": {
                "type": "invalid_request_error",
                "message": "Content blocked by frame-pick",
                "provider_specific_fields": {
                    "error": "Content blocked by frame-pick",
                    "guardrail_name": "frame-pick",
                    "guardrail_mode": "pre_call",
                },
            },
        }

    @pytest.mark.asyncio
    async def test_frame_guard_keeps_the_guardrail_error_when_billing_the_rejected_frame_fails(self):
        import litellm
        from litellm.proxy.hooks.proxy_track_cost_callback import ProxyDBLogger
        from litellm.proxy.response_api_endpoints.endpoints import _responses_ws_frame_guard

        proxy_logging_obj = MagicMock(during_call_hook=AsyncMock())
        proxy_logging_obj.pre_call_hook = AsyncMock(side_effect=ValueError("blocked"))
        spend_logger = MagicMock(spec=ProxyDBLogger)
        spend_logger.async_post_call_failure_hook = AsyncMock(side_effect=RuntimeError("db down"))
        guard = _responses_ws_frame_guard(
            {"model": "gpt-4o-mini", "litellm_metadata": {}}, MagicMock(), proxy_logging_obj, MagicMock()
        )

        with patch.object(litellm, "callbacks", [spend_logger]), pytest.raises(ValueError, match="blocked"):
            await guard(json.dumps({"type": "response.create", "input": "hi"}))

        spend_logger.async_post_call_failure_hook.assert_awaited_once()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("provider_rejected", [True, False])
    async def test_endpoint_books_a_provider_rejected_connection_as_a_failed_request(self, provider_rejected: bool):
        from litellm.proxy.response_api_endpoints.endpoints import (
            responses_websocket_endpoint,
        )

        ws = MagicMock()
        ws.headers = {}
        ws.query_params = {}
        ws.scope = {"headers": []}
        ws.url = "ws://testserver/v1/responses"
        ws.accept = AsyncMock()
        ws.receive_text = AsyncMock(
            return_value=json.dumps({"type": "response.create", "model": "gpt-4o-mini", "input": []})
        )
        ws.close = AsyncMock()

        processor = MagicMock()
        processor.common_processing_pre_call_logic = AsyncMock(
            return_value=({"model": "gpt-4o-mini", "litellm_metadata": {}}, MagicMock())
        )
        failure = litellm.BadRequestError(
            message="invalid_encrypted_content", model="gpt-4o-mini", llm_provider="openai"
        )

        async def fake_llm_call():
            return failure if provider_rejected else None

        proxy_logging_obj = MagicMock(during_call_hook=AsyncMock())
        proxy_logging_obj.post_call_failure_hook = AsyncMock(return_value=None)
        proxy_logging_obj.arelease_responses_websocket_slot = AsyncMock(return_value=None)
        user_api_key_dict = MagicMock()

        with (
            patch(  # test-quality-ok: first-frame model auth needs a live router and key table and has its own tests above
                "litellm.proxy.response_api_endpoints.endpoints._enforce_responses_ws_first_frame_model_auth",
                new_callable=AsyncMock,
            ),
            patch(  # test-quality-ok: the pre-call processor needs a live proxy; what the endpoint does with the relay's outcome is under test
                "litellm.proxy.response_api_endpoints.endpoints.ProxyBaseLLMRequestProcessing",
                return_value=processor,
            ),
            patch(  # test-quality-ok: routing is the seam that hands back the relay's outcome
                "litellm.proxy.route_llm_request.route_request",
                new_callable=AsyncMock,
                return_value=fake_llm_call(),
            ),
            patch(  # test-quality-ok: the failure hook is the proxy's only path to a failed spend log row
                "litellm.proxy.proxy_server.proxy_logging_obj",
                proxy_logging_obj,
            ),
        ):
            await responses_websocket_endpoint(
                websocket=ws,
                model=None,
                user_api_key_dict=user_api_key_dict,
            )

        ws.close.assert_not_awaited()
        if not provider_rejected:
            proxy_logging_obj.post_call_failure_hook.assert_not_awaited()
            return
        proxy_logging_obj.post_call_failure_hook.assert_awaited_once()
        booked = proxy_logging_obj.post_call_failure_hook.await_args.kwargs
        assert booked["original_exception"] is failure
        assert booked["user_api_key_dict"] is user_api_key_dict
        assert booked["request_data"]["model"] == "gpt-4o-mini"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("ending", ["refusal", "crash", "session_limit"])
    async def test_each_refused_turn_writes_its_own_failure_row_while_the_socket_is_open(self, ending: str):
        from datetime import datetime
        from unittest.mock import create_autospec

        from litellm.exceptions import RateLimitError
        from litellm.proxy._types import UserAPIKeyAuth
        from litellm.proxy.db.db_spend_update_writer import DBSpendUpdateWriter
        from litellm.proxy.hooks.proxy_track_cost_callback import ProxyDBLogger
        from litellm.proxy.response_api_endpoints.endpoints import responses_websocket_endpoint
        from litellm.responses.streaming_iterator import drain_logging_tasks

        ws = MagicMock()
        ws.headers = {}
        ws.query_params = {}
        ws.scope = {"headers": []}
        ws.url = "ws://testserver/v1/responses"
        ws.accept = AsyncMock()
        ws.receive_text = AsyncMock(
            return_value=json.dumps({"type": "response.create", "model": "gpt-4o-mini", "input": []})
        )
        ws.close = AsyncMock()
        processor = MagicMock()
        processor.common_processing_pre_call_logic = AsyncMock(
            return_value=({"model": "gpt-4o-mini", "litellm_metadata": {"tags": ["ws-tag"]}}, MagicMock())
        )
        guardrail_costs = {"two": 0.2, "three": 0.3, "four": 0.4}
        refusal = RateLimitError(message="crossed budget", llm_provider="", model="")
        turn_check_crash = RuntimeError("turn check crashed")
        crash = RuntimeError("relay crashed")
        rejections = {"two": refusal, "four": turn_check_crash}
        spend_writer = create_autospec(DBSpendUpdateWriter, instance=True)
        spend_logger = ProxyDBLogger(spend_writer=lambda: spend_writer)
        budget_reservation = {"reserved_cost": 0.5, "entries": []}
        user_api_key_dict = UserAPIKeyAuth(
            api_key="sk-socket", request_route="/v1/responses", budget_reservation=budget_reservation
        )
        sent_at = {}
        rows_while_open = []
        loop = asyncio.get_running_loop()
        loop_clock = loop.time
        clock_jumps = []

        async def pre_call_hook(user_api_key_dict, data, call_type, guardrails_only):
            recorded = [
                proxy_recorded(StandardLoggingGuardrailInformation(guardrail_cost=guardrail_costs[data["input"]]))
            ]
            return {
                **data,
                "litellm_metadata": {**data["litellm_metadata"], "standard_logging_guardrail_information": recorded},
            }

        def route_request(data, **kwargs):
            async def relay():
                data["litellm_metadata"]["model_group"] = "mini-group"
                for turn in ("two", "three", "four"):
                    sent_at[turn] = datetime.now()
                    guarded = await data["responses_ws_frame_guard"](
                        json.dumps({"type": "response.create", "input": turn})
                    )
                    if turn in rejections:
                        await guarded.bill_refusal(rejections[turn])
                await drain_logging_tasks(timeout=1)
                rows_while_open.extend(
                    _spend_log_row(write.kwargs) for write in spend_writer.update_database.await_args_list
                )
                if ending == "crash":
                    raise crash
                if ending == "session_limit":
                    clock_jumps.append(3601.0)
                    await asyncio.Event().wait()
                return refusal

            return relay()

        async def run_failure_hooks(**kwargs):
            await spend_logger.async_post_call_failure_hook(**kwargs)

        proxy_logging_obj = MagicMock(during_call_hook=AsyncMock())
        proxy_logging_obj.pre_call_hook = AsyncMock(side_effect=pre_call_hook)
        proxy_logging_obj.post_call_failure_hook = AsyncMock(side_effect=run_failure_hooks)
        proxy_logging_obj.arelease_responses_websocket_slot = AsyncMock(return_value=None)

        with (
            patch.object(litellm, "callbacks", [spend_logger]),
            patch(  # test-quality-ok: stored prompts are off by default and each row's stored request is under test
                "litellm.proxy.proxy_server.general_settings", {"store_prompts_in_spend_logs": True}
            ),
            patch(  # test-quality-ok: settling the reservation is a Redis write; the socket's close must do it once
                "litellm.proxy.spend_tracking.budget_reservation.release_budget_reservation", new_callable=AsyncMock
            ) as release,
            patch(  # test-quality-ok: first-frame model auth needs a live router and key table and has its own tests above
                "litellm.proxy.response_api_endpoints.endpoints._enforce_responses_ws_first_frame_model_auth",
                new_callable=AsyncMock,
            ),
            patch(  # test-quality-ok: the pre-call processor needs a live proxy; what the endpoint does with the relay's outcome is under test
                "litellm.proxy.response_api_endpoints.endpoints.ProxyBaseLLMRequestProcessing",
                return_value=processor,
            ),
            patch(  # test-quality-ok: routing is the seam that hands the relay its frame guard and returns its outcome
                "litellm.proxy.route_llm_request.route_request",
                new_callable=AsyncMock,
                side_effect=route_request,
            ),
            patch(  # test-quality-ok: a known session limit stands in for the configured one
                "litellm.proxy.response_api_endpoints.endpoints._resolve_responses_ws_session_limit_seconds",
                return_value=3600.0,
            ),
            patch.object(  # test-quality-ok: the session limit is a loop timer, so jumping the loop clock past it once the relay is parked fires it with no wall-clock race
                loop, "time", lambda: loop_clock() + sum(clock_jumps)
            ),
            patch(  # test-quality-ok: the failure hook is the proxy's only path to a failed spend log row
                "litellm.proxy.proxy_server.proxy_logging_obj",
                proxy_logging_obj,
            ),
        ):
            await responses_websocket_endpoint(websocket=ws, model=None, user_api_key_dict=user_api_key_dict)
            await drain_logging_tasks(timeout=1)
            writes = [write.kwargs for write in spend_writer.update_database.await_args_list]

        proxy_logging_obj.post_call_failure_hook.assert_awaited_once()
        closed = proxy_logging_obj.post_call_failure_hook.await_args.kwargs
        assert closed["original_exception"] is (crash if ending == "crash" else refusal)
        assert closed["request_data"]["litellm_metadata"].get("standard_logging_guardrail_information") == (
            None if ending == "crash" else [{"guardrail_cost": 0.2}, {"guardrail_cost": 0.4}]
        )
        assert release.await_count == 1
        assert release.await_args.kwargs["budget_reservation"] == budget_reservation
        assert [row["request_id"] for row in rows_while_open] == [
            write["kwargs"]["litellm_call_id"] for write in writes[:2]
        ]
        assert len({row["request_id"] for row in rows_while_open}) == 2
        for turn, write, row in zip(("two", "four"), writes, rows_while_open):
            assert write["completion_response"] is rejections[turn]
            assert sent_at[turn] <= write["start_time"]
            assert row["spend"] == guardrail_costs[turn]
            assert row["call_type"] == "_aresponses_websocket"
            assert row["model_group"] == "mini-group"
            assert json.loads(row["request_tags"]) == ["ws-tag"]
            assert json.loads(row["proxy_server_request"]) == {"input": turn, "model": "gpt-4o-mini"}
        assert writes[0]["start_time"] < sent_at["four"] <= writes[1]["start_time"]
        close_writes = writes[2:]
        if ending != "crash":
            assert close_writes == []
            return
        assert [write["completion_response"] for write in close_writes] == [crash]
        assert _spend_log_row(close_writes[0])["spend"] == 0.0

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("first_frame", "released_while_open"),
        [
            ({"type": "content_part_buffer.create", "buffer_id": "buf_1"}, True),
            ({"type": "content_part_buffer.append", "buffer_id": "buf_1", "data": "UklGRg=="}, True),
            ({"type": "content_part_buffer.delete", "buffer_id": "buf_1"}, True),
            ({"type": "response.create", "input": []}, False),
        ],
    )
    @pytest.mark.parametrize("model_in_url", [True, False])
    async def test_a_socket_opened_with_a_buffer_event_gives_its_budget_hold_back_while_it_is_open(
        self, first_frame: Mapping[str, object], released_while_open: bool, model_in_url: bool
    ):
        from litellm.proxy._types import UserAPIKeyAuth
        from litellm.proxy.response_api_endpoints.endpoints import responses_websocket_endpoint

        ws = MagicMock()
        ws.headers = {}
        ws.query_params = {}
        ws.scope = {"headers": []}
        ws.url = "ws://testserver/v1/responses"
        ws.accept = AsyncMock()
        frame_model = {} if model_in_url else {"model": "gpt-audio-group"}
        ws.receive_text = AsyncMock(return_value=json.dumps({**first_frame, **frame_model}))
        ws.close = AsyncMock()
        budget_reservation = {"reserved_cost": 0.5, "entries": []}
        frame_model_reservation = {"reserved_cost": 0.75, "entries": []}

        async def authorize_frame_model(user_api_key_dict, **kwargs):
            user_api_key_dict.budget_reservation = frame_model_reservation

        held = budget_reservation if model_in_url else frame_model_reservation
        user_api_key_dict = UserAPIKeyAuth(
            api_key="sk-socket", request_route="/v1/responses", budget_reservation=budget_reservation
        )
        held_at_admission = []
        released_before_relay = []

        async def admit(user_api_key_dict, **kwargs):
            held_at_admission.append(user_api_key_dict.budget_reservation)
            return {"model": "gpt-audio-group", "litellm_metadata": {}}, MagicMock()

        processor = MagicMock()
        processor.common_processing_pre_call_logic = AsyncMock(side_effect=admit)
        proxy_logging_obj = MagicMock()
        proxy_logging_obj.arelease_responses_websocket_slot = AsyncMock(return_value=None)

        with (
            patch(  # test-quality-ok: settling the reservation is a Redis write; when the socket asks for it is under test
                "litellm.proxy.spend_tracking.budget_reservation.release_budget_reservation", new_callable=AsyncMock
            ) as release,
            patch(  # test-quality-ok: the pre-call processor needs a live proxy; the hold it is handed is under test
                "litellm.proxy.response_api_endpoints.endpoints.ProxyBaseLLMRequestProcessing",
                return_value=processor,
            ),
            patch(  # test-quality-ok: routing is the seam where the socket is open with its upstream relay running
                "litellm.proxy.route_llm_request.route_request",
                new_callable=AsyncMock,
                side_effect=lambda **kwargs: _relay_that_records(
                    released_before_relay, [call.kwargs["budget_reservation"] for call in release.await_args_list]
                ),
            ),
            patch(  # test-quality-ok: the release hook needs the proxy's rate limiter, which has its own tests
                "litellm.proxy.proxy_server.proxy_logging_obj",
                proxy_logging_obj,
            ),
            patch(  # test-quality-ok: the frame's model is authorized against a live proxy; the hold it takes is under test
                "litellm.proxy.response_api_endpoints.endpoints._enforce_responses_ws_first_frame_model_auth",
                new_callable=AsyncMock,
                side_effect=authorize_frame_model,
            ),
        ):
            await responses_websocket_endpoint(
                websocket=ws, model="gpt-audio-group" if model_in_url else None, user_api_key_dict=user_api_key_dict
            )

        assert released_before_relay == ([held] if released_while_open else [])
        assert held_at_admission == [None if released_while_open else held]

    @pytest.mark.asyncio
    async def test_a_refused_turn_row_shares_the_session_id_of_the_turns_the_router_relays(self):
        from datetime import datetime
        from unittest.mock import create_autospec

        from litellm.exceptions import RateLimitError
        from litellm.litellm_core_utils.get_litellm_params import get_litellm_params
        from litellm.litellm_core_utils.litellm_logging import Logging, StandardLoggingPayloadSetup
        from litellm.proxy._types import UserAPIKeyAuth
        from litellm.proxy.db.db_spend_update_writer import DBSpendUpdateWriter
        from litellm.proxy.hooks.proxy_track_cost_callback import ProxyDBLogger
        from litellm.proxy.response_api_endpoints.endpoints import responses_websocket_endpoint
        from litellm.responses.streaming_iterator import drain_logging_tasks
        from litellm.router_rust.invoke.endpoints import generic_plan, prepare_request

        socket_logging_obj = Logging(
            model="gpt-4o-mini",
            messages=[],
            stream=True,
            call_type="_aresponses_websocket",
            start_time=datetime.now(),
            litellm_call_id="socket-call",
            function_id="socket-call",
        )
        ws = MagicMock()
        ws.headers = {}
        ws.query_params = {}
        ws.scope = {"headers": []}
        ws.url = "ws://testserver/v1/responses"
        ws.accept = AsyncMock()
        ws.receive_text = AsyncMock(
            return_value=json.dumps({"type": "response.create", "model": "gpt-4o-mini", "input": []})
        )
        ws.close = AsyncMock()
        processor = MagicMock()
        processor.common_processing_pre_call_logic = AsyncMock(
            return_value=(
                {"model": "gpt-4o-mini", "litellm_metadata": {}, "litellm_logging_obj": socket_logging_obj},
                socket_logging_obj,
            )
        )
        refusal = RateLimitError(message="crossed budget", llm_provider="", model="")
        spend_writer = create_autospec(DBSpendUpdateWriter, instance=True)
        relayed_turn_session_ids = []

        def route_request(data, **kwargs):
            async def relay():
                relayed = prepare_request(generic_plan("_aresponses_websocket"), data, "gpt-4o-mini", {})
                relayed_turn_session_ids.append(
                    StandardLoggingPayloadSetup.get_standard_logging_payload_trace_id(
                        logging_obj=socket_logging_obj, litellm_params=get_litellm_params(**relayed)
                    )
                )
                guarded = await data["responses_ws_frame_guard"](json.dumps({"type": "response.create", "input": "hi"}))
                await guarded.bill_refusal(refusal)
                await drain_logging_tasks(timeout=1)
                return None

            return relay()

        proxy_logging_obj = MagicMock(during_call_hook=AsyncMock())
        proxy_logging_obj.pre_call_hook = AsyncMock(side_effect=lambda **kwargs: kwargs["data"])
        proxy_logging_obj.post_call_failure_hook = AsyncMock()
        proxy_logging_obj.arelease_responses_websocket_slot = AsyncMock(return_value=None)

        with (
            patch.object(litellm, "callbacks", [ProxyDBLogger(spend_writer=lambda: spend_writer)]),
            patch(  # test-quality-ok: first-frame model auth needs a live router and key table and has its own tests above
                "litellm.proxy.response_api_endpoints.endpoints._enforce_responses_ws_first_frame_model_auth",
                new_callable=AsyncMock,
            ),
            patch(  # test-quality-ok: the pre-call processor needs a live proxy; the socket's logging object is its output
                "litellm.proxy.response_api_endpoints.endpoints.ProxyBaseLLMRequestProcessing",
                return_value=processor,
            ),
            patch(  # test-quality-ok: routing is the seam where the router stamps the relayed turns' trace id
                "litellm.proxy.route_llm_request.route_request",
                new_callable=AsyncMock,
                side_effect=route_request,
            ),
            patch(  # test-quality-ok: the failure hook is the proxy's only path to a failed spend log row
                "litellm.proxy.proxy_server.proxy_logging_obj",
                proxy_logging_obj,
            ),
        ):
            await responses_websocket_endpoint(
                websocket=ws, model=None, user_api_key_dict=UserAPIKeyAuth(api_key="sk-socket")
            )

        spend_writer.update_database.assert_awaited_once()
        refused_row = _spend_log_row(spend_writer.update_database.await_args.kwargs)
        assert relayed_turn_session_ids == [refused_row["session_id"]]

    async def test_the_socket_sends_no_close_frame_when_its_relay_ends_with_the_client_still_connected(self):
        from starlette.websockets import WebSocketState

        from litellm.proxy.response_api_endpoints.endpoints import responses_websocket_endpoint

        ws: Final = MagicMock()
        ws.headers = {}
        ws.query_params = {}
        ws.scope = {"headers": []}
        ws.url = "ws://testserver/v1/responses"
        ws.client_state = WebSocketState.CONNECTED
        ws.application_state = WebSocketState.CONNECTED
        ws.accept = AsyncMock()
        ws.receive_text = AsyncMock(
            return_value=json.dumps({"type": "response.create", "model": "gpt-4o-mini", "input": []})
        )
        closes: Final[list[tuple[tuple[object, ...], dict[str, object]]]] = []
        ws.close = AsyncMock(side_effect=lambda *args, **kwargs: closes.append((args, kwargs)))
        processor: Final = MagicMock()
        processor.common_processing_pre_call_logic = AsyncMock(
            return_value=({"model": "gpt-4o-mini", "litellm_metadata": {}}, MagicMock())
        )

        async def upstream_ended() -> None:
            return None

        released_as: Final[list[str]] = []

        async def release(user_api_key_dict: object, close: str, turns_logged: object) -> None:
            released_as.append(close)

        proxy_logging_obj: Final = MagicMock(during_call_hook=AsyncMock())
        proxy_logging_obj.post_call_failure_hook = AsyncMock(return_value=None)
        proxy_logging_obj.arelease_responses_websocket_slot = release

        with (
            patch(  # test-quality-ok: first-frame model auth needs a live router and key table and has its own tests above
                "litellm.proxy.response_api_endpoints.endpoints._enforce_responses_ws_first_frame_model_auth",
                new_callable=AsyncMock,
            ),
            patch(  # test-quality-ok: the pre-call processor needs a live proxy; the client's frames are under test
                "litellm.proxy.response_api_endpoints.endpoints.ProxyBaseLLMRequestProcessing",
                return_value=processor,
            ),
            patch(  # test-quality-ok: routing is the seam that hands back a relay whose upstream ended
                "litellm.proxy.route_llm_request.route_request",
                new_callable=AsyncMock,
                return_value=upstream_ended(),
            ),
            patch(  # test-quality-ok: the release goes through the proxy's limiter hook
                "litellm.proxy.proxy_server.proxy_logging_obj",
                proxy_logging_obj,
            ),
        ):
            await responses_websocket_endpoint(websocket=ws, model=None, user_api_key_dict=MagicMock())

        assert (closes, released_as) == ([], ["turns_finished"])

    @pytest.mark.parametrize(
        ("ending", "sessions_after_close", "admitted_while_its_turn_logged"),
        [
            ("turns_finished", (True, False), ()),
            ("turn_still_logging", (True, False), (False,)),
            ("turn_cut", (False, False), ()),
            ("rate_limited_at_open", (True, False), ()),
            ("refused_by_a_later_hook", (True, False), ()),
        ],
    )
    async def test_the_socket_frees_its_tpm_reservation_unless_a_turn_was_cut(
        self, ending: str, sessions_after_close: tuple[bool, bool], admitted_while_its_turn_logged: tuple[bool, ...]
    ):
        import uuid

        from litellm.exceptions import RateLimitError
        from litellm.proxy._types import hash_token
        from litellm.proxy.response_api_endpoints.endpoints import responses_websocket_endpoint
        from litellm.proxy.utils import InternalUsageCache
        from litellm.responses.streaming_iterator import spawn_logging_task

        limiter_cache: Final = DualCache()
        limiter: Final = RustParallelRequestLimiter(internal_usage_cache=InternalUsageCache(limiter_cache))
        release_through: Final = ProxyLogging(user_api_key_cache=DualCache())
        release_through.proxy_hook_mapping["parallel_request_limiter"] = limiter
        key: Final = UserAPIKeyAuth(
            api_key=hash_token("sk-closing-socket"), tpm_limit=100, metadata={"default_estimated_output_tokens": 60}
        )

        async def admit() -> None:
            await limiter.async_pre_call_hook(
                user_api_key_dict=key,
                cache=limiter_cache,
                data={"litellm_call_id": str(uuid.uuid4())},
                call_type="aresponses_websocket",
            )

        async def opens_another_session() -> bool:
            try:
                await asyncio.create_task(admit(), context=contextvars.Context())
            except ProxyRateLimitError:
                return False
            return True

        refusals: Final[Mapping[str, Exception]] = {
            "rate_limited_at_open": RateLimitError(message="over the team budget", llm_provider="", model=""),
            "refused_by_a_later_hook": HTTPException(status_code=429, detail="Max iterations exceeded"),
        }

        async def admitted_then_maybe_refused(**kwargs: object):
            await admit()
            if ending in refusals:
                raise refusals[ending]
            return {"model": "gpt-4o-mini", "litellm_metadata": {}}, MagicMock()

        ws = MagicMock()
        ws.headers = {}
        ws.query_params = {}
        ws.scope = {"headers": []}
        ws.url = "ws://testserver/v1/responses"
        ws.accept = AsyncMock()
        ws.receive_text = AsyncMock(
            return_value=json.dumps({"type": "response.create", "model": "gpt-4o-mini", "input": []})
        )
        ws.send_text = AsyncMock()
        ws.close = AsyncMock()
        processor = MagicMock()
        processor.common_processing_pre_call_logic = AsyncMock(side_effect=admitted_then_maybe_refused)

        probes_while_turn_logged: Final[list[bool]] = []

        async def turn_logged_late() -> None:
            await asyncio.sleep(0.05)
            probes_while_turn_logged.append(await opens_another_session())

        def route_request(data, **kwargs):
            async def relay():
                if ending == "turn_cut":
                    data["responses_ws_on_unfinished_turn"]()
                if ending == "turn_still_logging":
                    spawn_logging_task(asyncio.get_running_loop(), turn_logged_late(), task_name="turn logging")

            return relay()

        proxy_logging_obj = MagicMock(during_call_hook=AsyncMock())
        proxy_logging_obj.post_call_failure_hook = AsyncMock(return_value=None)
        proxy_logging_obj.arelease_responses_websocket_slot = release_through.arelease_responses_websocket_slot
        proxy_logging_obj.leave_responses_websocket_reservation_to_close = (
            release_through.leave_responses_websocket_reservation_to_close
        )
        proxy_logging_obj.arelease_refused_responses_websocket_slot = (
            release_through.arelease_refused_responses_websocket_slot
        )

        with (
            patch(  # test-quality-ok: first-frame model auth needs a live router and key table and has its own tests above
                "litellm.proxy.response_api_endpoints.endpoints._enforce_responses_ws_first_frame_model_auth",
                new_callable=AsyncMock,
            ),
            patch(  # test-quality-ok: the pre-call processor needs a live proxy, so it admits through the real limiter only
                "litellm.proxy.response_api_endpoints.endpoints.ProxyBaseLLMRequestProcessing",
                return_value=processor,
            ),
            patch(  # test-quality-ok: routing is the seam that hands the relay its unfinished-turn signal
                "litellm.proxy.route_llm_request.route_request",
                new_callable=AsyncMock,
                side_effect=route_request,
            ),
            patch(  # test-quality-ok: the release goes through the proxy's limiter hook
                "litellm.proxy.proxy_server.proxy_logging_obj",
                proxy_logging_obj,
            ),
        ):
            before_the_socket: Final = asyncio.all_tasks()
            await asyncio.create_task(
                responses_websocket_endpoint(websocket=ws, model=None, user_api_key_dict=key),
                context=contextvars.Context(),
            )
            await asyncio.wait_for(asyncio.gather(*(asyncio.all_tasks() - before_the_socket)), timeout=5)

        assert tuple(probes_while_turn_logged) == admitted_while_its_turn_logged
        assert (await opens_another_session(), await opens_another_session()) == sessions_after_close

    async def test_a_closing_socket_gives_back_the_tpm_reservation_of_a_turn_that_never_logged(self):
        import uuid

        from litellm.proxy._types import hash_token
        from litellm.proxy.response_api_endpoints.endpoints import responses_websocket_endpoint
        from litellm.proxy.utils import InternalUsageCache
        from litellm.redis.stores.rate_limits import RateLimitScope
        from litellm.responses.streaming_iterator import ResponsesWsTokenLimits, with_token_limit_checks
        from litellm.types.responses.streaming_websocket import ResponsesWsTurnHistory

        limiter_cache: Final = DualCache()
        limiter: Final = RustParallelRequestLimiter(internal_usage_cache=InternalUsageCache(limiter_cache))
        release_through: Final = ProxyLogging(user_api_key_cache=DualCache())
        release_through.proxy_hook_mapping["parallel_request_limiter"] = limiter
        key: Final = UserAPIKeyAuth(
            api_key=hash_token("socket-with-an-unlogged-turn"),
            tpm_limit=100,
            metadata={"default_estimated_output_tokens": 30},
        )
        admit_turn: Final = with_token_limit_checks(
            None, ResponsesWsTokenLimits((limiter,), key, "gpt-4o-mini"), ResponsesWsTurnHistory()
        )
        assert admit_turn is not None

        async def admitted(**kwargs: object):
            await limiter.async_pre_call_hook(
                user_api_key_dict=key,
                cache=limiter_cache,
                data={"litellm_call_id": str(uuid.uuid4())},
                call_type="aresponses_websocket",
            )
            return {"model": "gpt-4o-mini", "litellm_metadata": {}}, MagicMock()

        def held() -> object:
            return limiter.rate_limits.local((RateLimitScope("api_key", key.api_key).counter("tokens"),))[0] or 0

        held_by_the_turn: Final[asyncio.Future[object]] = asyncio.get_running_loop().create_future()

        def route_request(data, **kwargs):
            async def relay_a_turn_that_never_logs():
                opened = held()
                _ = await admit_turn({"input": "x" * 160, "max_output_tokens": 10})
                held_by_the_turn.set_result(held() - opened)

            return relay_a_turn_that_never_logs()

        ws = MagicMock()
        ws.headers = {}
        ws.query_params = {}
        ws.scope = {"headers": []}
        ws.url = "ws://testserver/v1/responses"
        ws.accept = AsyncMock()
        ws.receive_text = AsyncMock(
            return_value=json.dumps({"type": "response.create", "model": "gpt-4o-mini", "input": []})
        )
        ws.send_text = AsyncMock()
        ws.close = AsyncMock()
        processor = MagicMock()
        processor.common_processing_pre_call_logic = AsyncMock(side_effect=admitted)
        proxy_logging_obj = MagicMock(during_call_hook=AsyncMock())
        proxy_logging_obj.post_call_failure_hook = AsyncMock(return_value=None)
        proxy_logging_obj.arelease_responses_websocket_slot = release_through.arelease_responses_websocket_slot
        proxy_logging_obj.leave_responses_websocket_reservation_to_close = (
            release_through.leave_responses_websocket_reservation_to_close
        )

        with (
            patch(  # test-quality-ok: first-frame model auth needs a live router and has its own tests above
                "litellm.proxy.response_api_endpoints.endpoints._enforce_responses_ws_first_frame_model_auth",
                new_callable=AsyncMock,
            ),
            patch(  # test-quality-ok: the pre-call processor needs a live proxy, so it admits through the real limiter
                "litellm.proxy.response_api_endpoints.endpoints.ProxyBaseLLMRequestProcessing",
                return_value=processor,
            ),
            patch(  # test-quality-ok: routing is the seam that hands back a relay whose turn never logs
                "litellm.proxy.route_llm_request.route_request",
                new_callable=AsyncMock,
                side_effect=route_request,
            ),
            patch(  # test-quality-ok: the release goes through the proxy's limiter hook
                "litellm.proxy.proxy_server.proxy_logging_obj",
                proxy_logging_obj,
            ),
        ):
            before_the_socket: Final = asyncio.all_tasks()
            await asyncio.create_task(
                responses_websocket_endpoint(websocket=ws, model=None, user_api_key_dict=key),
                context=contextvars.Context(),
            )
            await asyncio.wait_for(asyncio.gather(*(asyncio.all_tasks() - before_the_socket)), timeout=5)

        assert held_by_the_turn.result() > 0
        assert held() == 0

    @pytest.mark.parametrize("relay_ends", ["crashed", "failed"])
    async def test_a_socket_gives_back_its_team_ptu_estimate_whether_its_relay_crashed_or_failed(self, relay_ends: str):
        from litellm.litellm_core_utils.ptu_shares import PTUTeamCeiling
        from litellm.proxy._types import hash_token
        from litellm.proxy.response_api_endpoints.endpoints import responses_websocket_endpoint
        from litellm.proxy.utils import InternalUsageCache
        from litellm.redis.stores.rate_limits import RateLimitScope

        def team_ptu_share(team_id: str, model_group: str) -> PTUTeamCeiling:
            return PTUTeamCeiling(
                model_group=model_group, tpm_limit=2000, output_to_input_ratio=4.0, cached_input_ratio=0.0
            )

        limiter_cache: Final = DualCache()
        limiter: Final = RustParallelRequestLimiter(
            internal_usage_cache=InternalUsageCache(limiter_cache), ptu_team_ceiling_resolver=team_ptu_share
        )
        release_through: Final = ProxyLogging(user_api_key_cache=DualCache())
        release_through.proxy_hook_mapping["parallel_request_limiter"] = limiter
        key: Final = UserAPIKeyAuth(api_key=hash_token("sk-ptu-socket"), team_id="t", tpm_limit=10_000)
        request: Final = {
            "model": "test-model",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 300,
            "litellm_call_id": "ptu-socket",
        }

        async def admitted(**kwargs: object) -> tuple[dict[str, object], MagicMock]:
            await limiter.async_pre_call_hook(
                user_api_key_dict=key, cache=limiter_cache, data=dict(request), call_type="aresponses_websocket"
            )
            return {**request, "litellm_metadata": {}}, MagicMock()

        def token_counters() -> tuple[int, ...]:
            return tuple(
                int(value or 0)
                for value in limiter.rate_limits.local(
                    (
                        RateLimitScope("api_key", key.api_key or "").counter("tokens"),
                        RateLimitScope("model_per_team_ptu", "t:test-model").counter("tokens"),
                    )
                )
            )

        held_while_relaying: Final[list[tuple[int, ...]]] = []

        async def relay() -> object:
            held_while_relaying.append(token_counters())
            if relay_ends == "crashed":
                raise ConnectionError("upstream refused the connection")
            return litellm.BadRequestError(
                message="invalid_encrypted_content", model="test-model", llm_provider="openai"
            )

        ws: Final = MagicMock()
        ws.headers = {}
        ws.query_params = {}
        ws.scope = {"headers": []}
        ws.url = "ws://testserver/v1/responses"
        ws.accept = AsyncMock()
        ws.receive_text = AsyncMock(
            return_value=json.dumps({"type": "response.create", "model": "test-model", "input": []})
        )
        ws.send_text = AsyncMock()
        ws.close = AsyncMock()
        processor: Final = MagicMock()
        processor.common_processing_pre_call_logic = AsyncMock(side_effect=admitted)
        proxy_logging_obj: Final = MagicMock(during_call_hook=AsyncMock())
        proxy_logging_obj.post_call_failure_hook = AsyncMock(side_effect=limiter.async_post_call_failure_hook)
        proxy_logging_obj.arelease_responses_websocket_slot = release_through.arelease_responses_websocket_slot
        proxy_logging_obj.leave_responses_websocket_reservation_to_close = (
            release_through.leave_responses_websocket_reservation_to_close
        )
        proxy_logging_obj.arelease_refused_responses_websocket_slot = (
            release_through.arelease_refused_responses_websocket_slot
        )

        with (
            patch(  # test-quality-ok: first-frame model auth needs a live router and key table and has its own tests above
                "litellm.proxy.response_api_endpoints.endpoints._enforce_responses_ws_first_frame_model_auth",
                new_callable=AsyncMock,
            ),
            patch(  # test-quality-ok: the pre-call processor needs a live proxy, so it admits through the real limiter only
                "litellm.proxy.response_api_endpoints.endpoints.ProxyBaseLLMRequestProcessing",
                return_value=processor,
            ),
            patch(  # test-quality-ok: routing is the seam that hands back a relay that crashed or failed
                "litellm.proxy.route_llm_request.route_request",
                new_callable=AsyncMock,
                side_effect=lambda **kwargs: relay(),
            ),
            patch(  # test-quality-ok: the failure row and the release go through the proxy's limiter hook
                "litellm.proxy.proxy_server.proxy_logging_obj",
                proxy_logging_obj,
            ),
        ):
            before_the_socket: Final = asyncio.all_tasks()
            await asyncio.create_task(
                responses_websocket_endpoint(websocket=ws, model=None, user_api_key_dict=key),
                context=contextvars.Context(),
            )
            await asyncio.wait_for(asyncio.gather(*(asyncio.all_tasks() - before_the_socket)), timeout=5)

        proxy_logging_obj.post_call_failure_hook.assert_awaited_once()
        assert [all(held) for held in held_while_relaying] == [True]
        assert token_counters() == (0, 0)

    async def test_a_socket_whose_relay_failed_frees_its_legacy_parallel_slot(self):
        from litellm.exceptions import EndpointNotSupportedByModelError
        from litellm.proxy._types import hash_token
        from litellm.proxy.hooks.parallel_request_limiter import PROXY_MaxParallelRequestsHandler
        from litellm.proxy.response_api_endpoints.endpoints import responses_websocket_endpoint
        from litellm.proxy.utils import InternalUsageCache

        limiter: Final = PROXY_MaxParallelRequestsHandler(
            internal_usage_cache=InternalUsageCache(DualCache()),
            clock=lambda: datetime.datetime(2026, 1, 31, 12, 0, 30),
        )
        release_through: Final = ProxyLogging(user_api_key_cache=DualCache())
        release_through.proxy_hook_mapping["parallel_request_limiter"] = limiter
        key: Final = UserAPIKeyAuth(api_key=hash_token("sk-legacy-socket-relay-failed"), max_parallel_requests=1)

        async def admit() -> None:
            running_before: Final = asyncio.all_tasks()
            await limiter.async_pre_call_hook(
                user_api_key_dict=key, cache=DualCache(), data={}, call_type="aresponses_websocket"
            )
            await asyncio.gather(*(asyncio.all_tasks() - running_before))

        async def admitted(**kwargs: object) -> tuple[dict[str, object], MagicMock]:
            await admit()
            return {"model": "embed-only", "litellm_metadata": {}}, MagicMock()

        async def opens_another_session() -> bool:
            try:
                await admit()
            except ProxyRateLimitError:
                return False
            return True

        ws: Final = MagicMock()
        ws.headers = {}
        ws.query_params = {}
        ws.scope = {"headers": []}
        ws.url = "ws://testserver/v1/responses"
        ws.accept = AsyncMock()
        ws.receive_text = AsyncMock(
            return_value=json.dumps({"type": "response.create", "model": "embed-only", "input": []})
        )
        ws.send_text = AsyncMock()
        ws.close = AsyncMock()
        processor: Final = MagicMock()
        processor.common_processing_pre_call_logic = AsyncMock(side_effect=admitted)
        proxy_logging_obj: Final = MagicMock(during_call_hook=AsyncMock())
        proxy_logging_obj.post_call_failure_hook = AsyncMock(return_value=None)
        proxy_logging_obj.arelease_responses_websocket_slot = release_through.arelease_responses_websocket_slot
        proxy_logging_obj.leave_responses_websocket_reservation_to_close = (
            release_through.leave_responses_websocket_reservation_to_close
        )
        proxy_logging_obj.arelease_refused_responses_websocket_slot = (
            release_through.arelease_refused_responses_websocket_slot
        )

        with (
            patch(  # test-quality-ok: first-frame model auth needs a live router and key table and has its own tests above
                "litellm.proxy.response_api_endpoints.endpoints._enforce_responses_ws_first_frame_model_auth",
                new_callable=AsyncMock,
            ),
            patch(  # test-quality-ok: the pre-call processor needs a live proxy, so it admits through the real limiter only
                "litellm.proxy.response_api_endpoints.endpoints.ProxyBaseLLMRequestProcessing",
                return_value=processor,
            ),
            patch(  # test-quality-ok: routing is the seam that refuses a model without /v1/responses support
                "litellm.proxy.route_llm_request.route_request",
                new_callable=AsyncMock,
                side_effect=EndpointNotSupportedByModelError(
                    message="/v1/responses is not supported by model=embed-only", model="embed-only"
                ),
            ),
            patch(  # test-quality-ok: the failure row and the release go through the proxy's limiter hook
                "litellm.proxy.proxy_server.proxy_logging_obj",
                proxy_logging_obj,
            ),
        ):
            await responses_websocket_endpoint(websocket=ws, model=None, user_api_key_dict=key)

        assert (await opens_another_session(), await opens_another_session()) == (True, False)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("ending", ["client_closed", "crash"])
    async def test_a_closed_socket_frees_its_slot_before_its_failure_row_and_waits_for_the_row(self, ending: str):
        from litellm.exceptions import RateLimitError
        from litellm.proxy.response_api_endpoints.endpoints import responses_websocket_endpoint

        ws = MagicMock()
        ws.headers = {}
        ws.query_params = {}
        ws.scope = {"headers": []}
        ws.url = "ws://testserver/v1/responses"
        ws.accept = AsyncMock()
        ws.receive_text = AsyncMock(
            return_value=json.dumps({"type": "response.create", "model": "gpt-4o-mini", "input": []})
        )
        ws.close = AsyncMock()
        processor = MagicMock()
        processor.common_processing_pre_call_logic = AsyncMock(
            return_value=({"model": "gpt-4o-mini", "litellm_metadata": {}}, MagicMock())
        )
        refusal = RateLimitError(message="crossed budget", llm_provider="", model="")
        crash = RuntimeError("relay crashed")
        row_started = asyncio.Event()
        row_may_finish = asyncio.Event()
        row_written = asyncio.Event()

        async def slow_failure_hook(**kwargs):
            row_started.set()
            await row_may_finish.wait()
            row_written.set()

        def route_request(data, **kwargs):
            async def relay():
                guarded = await data["responses_ws_frame_guard"](
                    json.dumps({"type": "response.create", "input": "two"})
                )
                await guarded.bill_refusal(refusal)
                if ending == "crash":
                    raise crash
                return refusal

            return relay()

        proxy_logging_obj = MagicMock(during_call_hook=AsyncMock())
        proxy_logging_obj.pre_call_hook = AsyncMock(
            side_effect=lambda user_api_key_dict, data, call_type, guardrails_only: data
        )
        proxy_logging_obj.post_call_failure_hook = AsyncMock(side_effect=slow_failure_hook)
        proxy_logging_obj.arelease_responses_websocket_slot = AsyncMock(return_value=None)

        with (
            patch(  # test-quality-ok: first-frame model auth needs a live router and key table and has its own tests above
                "litellm.proxy.response_api_endpoints.endpoints._enforce_responses_ws_first_frame_model_auth",
                new_callable=AsyncMock,
            ),
            patch(  # test-quality-ok: the pre-call processor needs a live proxy; what the endpoint does with the relay's outcome is under test
                "litellm.proxy.response_api_endpoints.endpoints.ProxyBaseLLMRequestProcessing",
                return_value=processor,
            ),
            patch(  # test-quality-ok: routing is the seam that hands the relay its frame guard and returns its outcome
                "litellm.proxy.route_llm_request.route_request",
                new_callable=AsyncMock,
                side_effect=route_request,
            ),
            patch(  # test-quality-ok: the failure hook is the proxy's only path to a failed spend log row
                "litellm.proxy.proxy_server.proxy_logging_obj",
                proxy_logging_obj,
            ),
        ):
            endpoint = asyncio.ensure_future(
                responses_websocket_endpoint(websocket=ws, model=None, user_api_key_dict=MagicMock())
            )
            await row_started.wait()
            proxy_logging_obj.arelease_responses_websocket_slot.assert_awaited_once()
            finished_early, _ = await asyncio.wait({endpoint}, timeout=0.05)
            assert endpoint not in finished_early
            row_may_finish.set()
            finished, _ = await asyncio.wait({endpoint})
            assert endpoint in finished
            assert row_written.is_set()

        booked = proxy_logging_obj.post_call_failure_hook.await_args.kwargs
        assert booked["original_exception"] is (crash if ending == "crash" else refusal)
        closed_as: Final = proxy_logging_obj.arelease_responses_websocket_slot.await_args.args[1]
        assert closed_as == ("relay_failed" if ending == "crash" else "turns_finished")

    @pytest.mark.asyncio
    async def test_a_crashed_socket_whose_failure_hooks_fail_still_gets_its_error_frame_and_close(self):
        from litellm.exceptions import RateLimitError
        from litellm.proxy.response_api_endpoints.endpoints import responses_websocket_endpoint

        ws = MagicMock()
        ws.headers = {}
        ws.query_params = {}
        ws.scope = {"headers": []}
        ws.url = "ws://testserver/v1/responses"
        ws.accept = AsyncMock()
        ws.receive_text = AsyncMock(
            return_value=json.dumps({"type": "response.create", "model": "gpt-4o-mini", "input": []})
        )
        sent = []
        closes = []
        ws.send_text = AsyncMock(side_effect=sent.append)
        ws.close = AsyncMock(side_effect=lambda code, reason: closes.append((code, reason)))
        processor = MagicMock()
        processor.common_processing_pre_call_logic = AsyncMock(
            return_value=({"model": "gpt-4o-mini", "litellm_metadata": {}}, MagicMock())
        )
        refusal = RateLimitError(message="crossed budget", llm_provider="", model="")

        def route_request(data, **kwargs):
            async def relay():
                guarded = await data["responses_ws_frame_guard"](
                    json.dumps({"type": "response.create", "input": "two"})
                )
                await guarded.bill_refusal(refusal)
                raise RuntimeError("relay crashed")

            return relay()

        proxy_logging_obj = MagicMock(during_call_hook=AsyncMock())
        proxy_logging_obj.pre_call_hook = AsyncMock(
            side_effect=lambda user_api_key_dict, data, call_type, guardrails_only: data
        )
        proxy_logging_obj.post_call_failure_hook = AsyncMock(side_effect=RuntimeError("spend log db down"))
        proxy_logging_obj.arelease_responses_websocket_slot = AsyncMock(return_value=None)

        with (
            patch(  # test-quality-ok: first-frame model auth needs a live router and key table and has its own tests above
                "litellm.proxy.response_api_endpoints.endpoints._enforce_responses_ws_first_frame_model_auth",
                new_callable=AsyncMock,
            ),
            patch(  # test-quality-ok: the pre-call processor needs a live proxy; what the endpoint does with the relay's outcome is under test
                "litellm.proxy.response_api_endpoints.endpoints.ProxyBaseLLMRequestProcessing",
                return_value=processor,
            ),
            patch(  # test-quality-ok: routing is the seam that hands the relay its frame guard and returns its outcome
                "litellm.proxy.route_llm_request.route_request",
                new_callable=AsyncMock,
                side_effect=route_request,
            ),
            patch(  # test-quality-ok: the failure hook is the proxy's only path to a failed spend log row
                "litellm.proxy.proxy_server.proxy_logging_obj",
                proxy_logging_obj,
            ),
        ):
            await responses_websocket_endpoint(websocket=ws, model=None, user_api_key_dict=MagicMock())

        proxy_logging_obj.post_call_failure_hook.assert_awaited_once()
        assert [json.loads(frame)["error"]["message"] for frame in sent] == ["relay crashed"]
        assert closes == [(1011, "Internal server error")]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "rejection,status,error_type,message,close",
        [
            (
                litellm.RateLimitError(
                    message="origin deployment is cooling down", model="gpt-4o-mini", llm_provider="openai"
                ),
                429,
                "rate_limit_exceeded",
                "cooling down",
                (1011, "Internal server error"),
            ),
            (
                litellm.BadRequestError(
                    message="Invalid model name passed in model=gpt-4o-mini", model="gpt-4o-mini", llm_provider="openai"
                ),
                400,
                "invalid_request_error",
                "Invalid model name",
                (1008, "Pre-call error"),
            ),
        ],
        ids=["rate-limited-deployment", "bad-request"],
    )
    async def test_endpoint_sends_an_error_frame_when_routing_rejects_the_connection(
        self,
        rejection: Exception,
        status: int,
        error_type: str,
        message: str,
        close: tuple[int, str],
    ):
        import logging

        from litellm._logging import verbose_proxy_logger
        from litellm.proxy.response_api_endpoints.endpoints import (
            responses_websocket_endpoint,
        )

        class _Recorder(logging.Handler):
            records: tuple[logging.LogRecord, ...] = ()

            def emit(self, record: logging.LogRecord) -> None:
                self.records = (*self.records, record)

        ws = MagicMock()
        ws.headers = {}
        ws.query_params = {}
        ws.scope = {"headers": []}
        ws.url = "ws://testserver/v1/responses"
        ws.accept = AsyncMock()
        ws.receive_text = AsyncMock(
            return_value=json.dumps({"type": "response.create", "model": "gpt-4o-mini", "input": []})
        )
        ws.send_text = AsyncMock()
        ws.close = AsyncMock()

        processor = MagicMock()
        processor.common_processing_pre_call_logic = AsyncMock(
            return_value=({"model": "gpt-4o-mini", "litellm_metadata": {}}, MagicMock())
        )
        proxy_logging_obj = MagicMock(during_call_hook=AsyncMock())
        proxy_logging_obj.post_call_failure_hook = AsyncMock(return_value=None)
        proxy_logging_obj.arelease_responses_websocket_slot = AsyncMock(return_value=None)
        user_api_key_dict = MagicMock()

        recorder: Final = _Recorder(level=logging.ERROR)
        verbose_proxy_logger.addHandler(recorder)
        try:
            with (
                patch(  # test-quality-ok: first-frame model auth needs a live router and key table and has its own tests above
                    "litellm.proxy.response_api_endpoints.endpoints._enforce_responses_ws_first_frame_model_auth",
                    new_callable=AsyncMock,
                ),
                patch(  # test-quality-ok: the pre-call processor needs a live proxy; what the endpoint tells the client is under test
                    "litellm.proxy.response_api_endpoints.endpoints.ProxyBaseLLMRequestProcessing",
                    return_value=processor,
                ),
                patch(  # test-quality-ok: routing is the seam that raises the affinity rejection
                    "litellm.proxy.route_llm_request.route_request",
                    new_callable=AsyncMock,
                    side_effect=rejection,
                ),
                patch(  # test-quality-ok: the failure hook is the proxy's only path to a failed spend log row
                    "litellm.proxy.proxy_server.proxy_logging_obj",
                    proxy_logging_obj,
                ),
            ):
                await responses_websocket_endpoint(
                    websocket=ws,
                    model=None,
                    user_api_key_dict=user_api_key_dict,
                )
        finally:
            verbose_proxy_logger.removeHandler(recorder)

        frame = json.loads(ws.send_text.await_args.args[0])
        assert frame["type"] == "error"
        assert frame["status"] == status
        assert frame["error"]["type"] == error_type
        assert message in frame["error"]["message"]
        ws.close.assert_awaited_once_with(code=close[0], reason=close[1])
        booked = proxy_logging_obj.post_call_failure_hook.await_args.kwargs
        assert booked["original_exception"] is rejection
        assert booked["user_api_key_dict"] is user_api_key_dict
        assert booked["request_data"]["model"] == "gpt-4o-mini"
        assert [record.exc_info[1] for record in recorder.records if record.exc_info] == [rejection]

    @pytest.mark.asyncio
    async def test_reruns_model_auth_for_first_frame_model(self):
        from starlette.requests import Request

        from litellm.proxy.response_api_endpoints.endpoints import (
            _enforce_responses_ws_first_frame_model_auth,
        )

        request = Request({"type": "http", "method": "POST", "path": "/v1/responses", "headers": []})
        user_api_key_dict = UserAPIKeyAuth()
        llm_router = MagicMock()
        empty_settings: Final[dict[str, object]] = {}

        with (
            patch(
                "litellm.proxy.auth.user_api_key_auth.enforce_key_and_fallback_model_access",
                new_callable=AsyncMock,
            ) as mock_key_check,
            patch(
                "litellm.proxy.auth.user_api_key_auth.run_centralized_common_checks",
                new_callable=AsyncMock,
            ) as mock_common_checks,
            patch(
                "litellm.proxy.proxy_server.llm_model_list",
                [],
            ),
            patch("litellm.proxy.proxy_server.master_key", "sk-test"),
            patch("litellm.proxy.proxy_server.user_custom_auth", None),
            patch("litellm.proxy.proxy_server.general_settings", empty_settings),
        ):
            await _enforce_responses_ws_first_frame_model_auth(
                request=request,
                model="gpt-4o-mini",
                user_api_key_dict=user_api_key_dict,
                llm_router=llm_router,
            )

        mock_key_check.assert_awaited_once_with(
            valid_token=user_api_key_dict,
            request_data={"model": "gpt-4o-mini"},
            route="/v1/responses",
            request=request,
            llm_model_list=[],
            llm_router=llm_router,
        )
        mock_common_checks.assert_awaited_once_with(
            user_api_key_auth_obj=user_api_key_dict,
            request=request,
            request_data={"model": "gpt-4o-mini"},
            route="/v1/responses",
            sub_call=False,
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("client_host", "expect_allowed"),
        [("192.0.2.10", True), ("198.51.100.7", False)],
        ids=["allowed-ip", "disallowed-ip"],
    )
    async def test_first_frame_auth_preserves_websocket_client_for_key_ip_allowlist(
        self, client_host: str, expect_allowed: bool
    ):
        from litellm.proxy.response_api_endpoints.endpoints import responses_websocket_endpoint

        ws = MagicMock()
        ws.headers = {}
        ws.query_params = {}
        ws.scope = {"headers": [], "client": (client_host, 54321)}
        ws.url = "ws://testserver/v1/responses"
        ws.accept = AsyncMock()
        ws.receive_text = AsyncMock(
            return_value=json.dumps({"type": "response.create", "model": "gpt-4o-mini", "input": []})
        )
        ws.send_text = AsyncMock()
        ws.close = AsyncMock()

        processor = MagicMock()
        processor.common_processing_pre_call_logic = AsyncMock(return_value=({"model": "gpt-4o-mini"}, MagicMock()))

        async def fake_llm_call():
            return None

        async def route_stub(**_kwargs: object):
            return fake_llm_call()

        routed: Final = AsyncMock(side_effect=route_stub)
        user_api_key_dict: Final = UserAPIKeyAuth(
            token="key-hash",
            allowed_ips=["192.0.2.0/24"],
            models=["gpt-4o-mini"],
        )
        empty_settings: Final[dict[str, object]] = {}

        with (
            patch("litellm.proxy.proxy_server.master_key", "master-key-for-test"),
            patch("litellm.proxy.proxy_server.user_custom_auth", None),
            patch("litellm.proxy.proxy_server.general_settings", empty_settings),
            patch("litellm.proxy.proxy_server.llm_model_list", []),
            patch("litellm.proxy.proxy_server.llm_router", None),
            patch("litellm.proxy.proxy_server.prisma_client", None),
            patch(
                "litellm.proxy.response_api_endpoints.endpoints.ProxyBaseLLMRequestProcessing",
                return_value=processor,
            ),
            patch("litellm.proxy.route_llm_request.route_request", routed),
        ):
            await responses_websocket_endpoint(
                websocket=ws,
                model=None,
                user_api_key_dict=user_api_key_dict,
            )

        if expect_allowed:
            routed.assert_awaited_once()
            ws.close.assert_not_awaited()
        else:
            routed.assert_not_awaited()
            ws.close.assert_awaited_once()
            error_frame: Final = json.loads(ws.send_text.await_args.args[0])
            assert error_frame["status"] == 403
            assert "Client IP is not allowed" in error_frame["error"]["message"]

    @staticmethod
    async def _open_socket_on_router_settings_alias(
        *,
        opening: Literal["query", "first_frame"],
        model: object,
        key_models: list[str],
        pre_call_model: str | None = None,
        pre_call_error: Exception | None = None,
        model_group_alias: Mapping[str, str] = MappingProxyType({"ws-named": "ws-target", "ws-ghost": "ws-target"}),
        key_fields: Mapping[str, object] = MappingProxyType({}),
        router_fallbacks: Sequence[Mapping[str, list[str]]] = (),
        user_api_key_cache: UserApiKeyCache | None = None,
        custom_auth: bool = False,
        general_settings: Mapping[str, object] = MappingProxyType({}),
        real_pre_call: bool = False,
        zero_cost_models: frozenset[str] = frozenset(),
    ) -> tuple[MagicMock, AsyncMock]:
        from litellm.proxy import proxy_server
        from litellm.proxy.response_api_endpoints.endpoints import responses_websocket_endpoint

        ws: Final = MagicMock()
        ws.headers = {}
        ws.query_params = {"model": model} if opening == "query" else {}
        ws.scope = {"headers": [], "client": ("192.0.2.10", 54321)}
        ws.url = URL("ws://testserver/v1/responses")
        ws.accept = AsyncMock()
        ws.receive_text = AsyncMock(return_value=json.dumps({"type": "response.create", "model": model, "input": []}))
        ws.send_text = AsyncMock()
        ws.close = AsyncMock()

        def pre_call_processor(data: dict[str, object]) -> MagicMock:
            processor: Final = MagicMock()
            admitted: Final = data if pre_call_model is None else {**data, "model": pre_call_model}
            processor.common_processing_pre_call_logic = (
                AsyncMock(side_effect=pre_call_error)
                if pre_call_error is not None
                else AsyncMock(return_value=(admitted, MagicMock()))
            )
            return processor

        async def keep_request_data(*_args: object, **kwargs: object) -> object:
            return kwargs["data"]

        async def no_turns() -> None:
            return None

        async def route_stub(**_kwargs: object) -> Awaitable[None]:
            return no_turns()

        routed: Final = AsyncMock(side_effect=route_stub)
        free: Final = {"input_cost_per_token": 0.0, "output_cost_per_token": 0.0}
        router: Final = litellm.Router(
            model_list=[
                {
                    "model_name": name,
                    "litellm_params": {
                        "model": "anthropic/claude-haiku-5-5",
                        "api_key": "<API_KEY>",
                        **(free if name in zero_cost_models else {}),
                    },
                }
                for name in ("ws-named", "ws-target", "ws-fb")
            ],
            fallbacks=[dict(fallback) for fallback in router_fallbacks],
        )
        user_api_key_dict: Final = UserAPIKeyAuth(
            token="key-hash",
            models=key_models,
            router_settings={"model_group_alias": dict(model_group_alias)},
            **key_fields,
        )
        user_api_key_dict.authenticated_by_custom_auth = custom_auth
        proxy_general_settings: Final[dict[str, object]] = dict(general_settings)

        with (
            patch("litellm.proxy.proxy_server.master_key", "master-key-for-test"),
            patch("litellm.proxy.proxy_server.user_custom_auth", AsyncMock() if custom_auth else None),
            patch("litellm.proxy.proxy_server.general_settings", proxy_general_settings),
            patch("litellm.proxy.proxy_server.llm_model_list", []),
            patch("litellm.proxy.proxy_server.llm_router", router),
            patch("litellm.proxy.proxy_server.prisma_client", None),
            patch("litellm.proxy.proxy_server.user_api_key_cache", user_api_key_cache or UserApiKeyCache()),
            (
                patch.object(
                    proxy_server.proxy_logging_obj,
                    "pre_call_hook",
                    AsyncMock(side_effect=lambda **kwargs: kwargs["data"]),
                )
                if real_pre_call
                else patch(  # test-quality-ok: the pre-call processor needs a live proxy; the routed model is under test
                    "litellm.proxy.response_api_endpoints.endpoints.ProxyBaseLLMRequestProcessing",
                    side_effect=pre_call_processor,
                )
            ),
            (
                patch("litellm.proxy.common_request_processing.add_litellm_data_to_request", keep_request_data)
                if real_pre_call
                else contextlib.nullcontext()
            ),
            patch("litellm.proxy.route_llm_request.route_request", routed),
        ):
            await responses_websocket_endpoint(
                websocket=ws,
                model=model if opening == "query" else None,
                user_api_key_dict=user_api_key_dict,
            )
        return ws, routed

    @pytest.mark.asyncio
    @pytest.mark.parametrize("opening", ["query", "first_frame"])
    @pytest.mark.parametrize("model", ["ws-named", "ws-ghost"], ids=["alias-names-a-group", "alias-names-no-group"])
    async def test_socket_opened_on_a_router_settings_alias_routes_its_target(
        self, opening: Literal["query", "first_frame"], model: str
    ):
        ws, routed = await self._open_socket_on_router_settings_alias(
            opening=opening, model=model, key_models=["ws-target"]
        )

        ws.close.assert_not_awaited()
        assert routed.await_args.kwargs["data"]["model"] == "ws-target"

    @pytest.mark.asyncio
    async def test_frames_repeating_the_alias_reach_the_alias_targets_deployment(self, monkeypatch):
        from fastapi import WebSocketDisconnect

        from litellm.litellm_core_utils.litellm_logging import Logging
        from litellm.proxy.response_api_endpoints.endpoints import responses_websocket_endpoint
        from litellm.types.utils import CallTypes

        def frame(text: str) -> str:
            return json.dumps({"type": "response.create", "model": "ws-named", "input": text})

        ws: Final = MagicMock()
        ws.headers = {}
        ws.query_params = {}
        ws.scope = {"headers": [], "client": ("192.0.2.10", 54321)}
        ws.url = "ws://testserver/v1/responses"
        ws.accept = AsyncMock()
        ws.receive_text = AsyncMock(side_effect=[frame("turn 1"), frame("turn 2"), WebSocketDisconnect(code=1000)])
        ws.send_text = AsyncMock()
        ws.close = AsyncMock()

        socket_logging: Final = Logging(
            model="ws-target",
            messages=[],
            stream=False,
            call_type=CallTypes.aresponses_websocket.value,
            start_time=0,
            litellm_call_id="socket",
            function_id="socket",
        )

        def pre_call_processor(data: dict[str, object]) -> MagicMock:
            processor: Final = MagicMock()
            processor.common_processing_pre_call_logic = AsyncMock(
                return_value=({**data, "litellm_logging_obj": socket_logging}, socket_logging)
            )
            return processor

        def route_to_target_deployment(*, data: Mapping[str, object], **_kwargs: object) -> Awaitable[object]:
            return litellm._aresponses_websocket(
                **{
                    **data,
                    "model": "anthropic/claude-haiku-5-5",
                    "api_key": "<API_KEY>",
                    "litellm_metadata": {"model_group": data["model"]},
                }
            )

        async def no_events():
            return
            yield {}

        aresponses: Final = AsyncMock(side_effect=lambda **kwargs: no_events())
        monkeypatch.setattr(litellm, "aresponses", aresponses)
        router: Final = litellm.Router(
            model_list=[
                {"model_name": name, "litellm_params": {"model": "anthropic/claude-haiku-5-5", "api_key": "<API_KEY>"}}
                for name in ("ws-named", "ws-target")
            ]
        )
        empty_settings: Final[dict[str, object]] = {}

        with (
            patch("litellm.proxy.proxy_server.master_key", "master-key-for-test"),
            patch("litellm.proxy.proxy_server.user_custom_auth", None),
            patch("litellm.proxy.proxy_server.general_settings", empty_settings),
            patch("litellm.proxy.proxy_server.llm_model_list", []),
            patch("litellm.proxy.proxy_server.llm_router", router),
            patch("litellm.proxy.proxy_server.prisma_client", None),
            patch(  # test-quality-ok: the pre-call processor needs a live proxy; the turns the socket serves are under test
                "litellm.proxy.response_api_endpoints.endpoints.ProxyBaseLLMRequestProcessing",
                side_effect=pre_call_processor,
            ),
            patch(  # test-quality-ok: the router's deployment pick needs live providers; it hands over the target group
                "litellm.proxy.route_llm_request.route_request",
                AsyncMock(side_effect=route_to_target_deployment),
            ),
        ):
            await responses_websocket_endpoint(
                websocket=ws,
                model=None,
                user_api_key_dict=UserAPIKeyAuth(
                    token="key-hash",
                    models=["ws-target"],
                    router_settings={"model_group_alias": {"ws-named": "ws-target"}},
                ),
            )

        served_models: Final = [call.kwargs["model"] for call in aresponses.await_args_list]
        assert served_models == ["claude-haiku-5-5", "claude-haiku-5-5"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("opening", ["query", "first_frame"])
    async def test_the_model_the_pre_call_step_settles_on_is_routed_unchanged_when_no_alias_names_it(
        self, opening: Literal["query", "first_frame"]
    ):
        ws, routed = await self._open_socket_on_router_settings_alias(
            opening=opening, model="ws-ghost", key_models=[], pre_call_model="ws-named-pinned"
        )

        ws.close.assert_not_awaited()
        assert routed.await_args.kwargs["data"]["model"] == "ws-named-pinned"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("model", [["ws-named"], {"name": "ws-named"}], ids=["list", "dict"])
    async def test_a_first_frame_model_that_is_not_a_string_gets_the_pre_call_refusal(self, model: object):
        from litellm.proxy._types import ProxyException

        ws, routed = await self._open_socket_on_router_settings_alias(
            opening="first_frame",
            model=model,
            key_models=[],
            pre_call_error=ProxyException(
                message="'model' must be a string.", type="bad_request_error", param="model", code=400
            ),
        )

        routed.assert_not_awaited()
        ws.close.assert_awaited_once_with(code=1008, reason="Pre-call error")
        error_frame: Final = json.loads(ws.send_text.await_args.args[0])
        assert error_frame["status"] == 400

    @pytest.mark.asyncio
    @pytest.mark.parametrize("opening", ["query", "first_frame"])
    async def test_socket_on_an_alias_is_refused_when_the_key_cannot_call_its_target(
        self, opening: Literal["query", "first_frame"]
    ):
        ws, routed = await self._open_socket_on_router_settings_alias(
            opening=opening, model="ws-named", key_models=["ws-named"]
        )

        routed.assert_not_awaited()
        ws.close.assert_awaited_once_with(code=1008, reason="Pre-call error")
        error_frame: Final = json.loads(ws.send_text.await_args.args[0])
        assert error_frame["status"] == 403
        assert "ws-target" in error_frame["error"]["message"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("opening", ["query", "first_frame"])
    async def test_socket_on_an_alias_whose_target_spent_its_key_budget_is_served_by_the_keys_budget_fallback(
        self, opening: Literal["query", "first_frame"]
    ):
        ws, routed = await self._open_socket_on_router_settings_alias(
            opening=opening,
            model="ws-named",
            key_models=["ws-target", "ws-fb"],
            key_fields={
                "model_max_budget": {"ws-target": {"max_budget": 0.0, "budget_duration": "1d"}},
                "budget_fallbacks": {"ws-target": ["ws-fb"]},
            },
        )

        ws.close.assert_not_awaited()
        assert routed.await_args.kwargs["data"]["model"] == "ws-fb"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("opening", ["query", "first_frame"])
    async def test_socket_on_an_alias_whose_target_spent_a_team_member_budget_is_served_by_the_router_fallback(
        self, opening: Literal["query", "first_frame"]
    ):
        cache: Final = UserApiKeyCache()
        await cache.async_set_cache(
            key=AuthObject.team_membership_reservation(user_id="member-1", team_id="team-a"),
            value=LiteLLM_TeamMembership(user_id="member-1", team_id="team-a"),
            model_type=LiteLLM_TeamMembership,
        )
        await cache.async_set_cache(
            key=AuthObject.team("team-a"),
            value=LiteLLM_TeamTableCachedObj(team_id="team-a", models=["ws-target", "ws-fb"]),
            model_type=LiteLLM_TeamTableCachedObj,
        )

        ws, routed = await self._open_socket_on_router_settings_alias(
            opening=opening,
            model="ws-named",
            key_models=["ws-target", "ws-fb"],
            key_fields={
                "user_id": "member-1",
                "team_id": "team-a",
                "team_member_model_max_budget": {"ws-target": {"max_budget": 0.0, "budget_duration": "1d"}},
            },
            router_fallbacks=[{"ws-target": ["ws-fb"]}],
            user_api_key_cache=cache,
        )

        ws.close.assert_not_awaited()
        assert routed.await_args.kwargs["data"]["model"] == "ws-fb"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("opening", ["query", "first_frame"])
    @pytest.mark.parametrize(
        "key_fields",
        [
            {"model_max_budget": {"ws-target": {"max_budget": 0.0, "budget_duration": "1d"}}},
            {
                "team_id": "team-a",
                "team_model_max_budget": {"ws-target": {"max_budget": 0.0, "budget_duration": "1d"}},
                "budget_fallbacks": {"ws-target": ["ws-fb"]},
            },
            {
                "user_id": "member-1",
                "team_id": "team-a",
                "team_member_model_max_budget": {"ws-target": {"max_budget": 0.0, "budget_duration": "1d"}},
            },
        ],
        ids=[
            "key-budget-without-a-fallback",
            "team-budget-a-key-fallback-does-not-cover",
            "team-member-budget-without-a-router-fallback",
        ],
    )
    async def test_socket_on_an_alias_whose_target_spent_its_budget_is_refused_like_http(
        self, opening: Literal["query", "first_frame"], key_fields: Mapping[str, object]
    ):
        ws, routed = await self._open_socket_on_router_settings_alias(
            opening=opening, model="ws-named", key_models=["ws-target", "ws-fb"], key_fields=key_fields
        )

        routed.assert_not_awaited()
        ws.close.assert_awaited_once_with(code=1008, reason="Pre-call error")
        error_frame: Final = json.loads(ws.send_text.await_args.args[0])
        assert error_frame["status"] == litellm.budget_exceeded_status_code
        assert "ws-target" in error_frame["error"]["message"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("opening", ["query", "first_frame"])
    async def test_custom_auth_socket_on_an_alias_checks_its_target_budget_only_under_post_custom_auth_checks(
        self, opening: Literal["query", "first_frame"]
    ):
        spent_target: Final = {"model_max_budget": {"ws-target": {"max_budget": 0.0, "budget_duration": "1d"}}}
        with patch.object(litellm, "enable_post_custom_auth_checks", False, create=True):
            served_ws, served_routed = await self._open_socket_on_router_settings_alias(
                opening=opening, model="ws-named", key_models=["ws-target"], key_fields=spent_target, custom_auth=True
            )
        with patch.object(litellm, "enable_post_custom_auth_checks", True, create=True):
            refused_ws, refused_routed = await self._open_socket_on_router_settings_alias(
                opening=opening, model="ws-named", key_models=["ws-target"], key_fields=spent_target, custom_auth=True
            )

        served_ws.close.assert_not_awaited()
        assert served_routed.await_args.kwargs["data"]["model"] == "ws-target"
        refused_routed.assert_not_awaited()
        refused_ws.close.assert_awaited_once_with(code=1008, reason="Pre-call error")
        error_frame: Final = json.loads(refused_ws.send_text.await_args.args[0])
        assert error_frame["status"] == litellm.budget_exceeded_status_code
        assert "ws-target" in error_frame["error"]["message"]


    @pytest.mark.asyncio
    @pytest.mark.parametrize("opening", ["query", "first_frame"])
    async def test_socket_on_a_key_alias_whose_target_the_router_settings_alias_again_is_served_like_http(
        self, opening: Literal["query", "first_frame"]
    ):
        ws, routed = await self._open_socket_on_router_settings_alias(
            opening=opening,
            model="k-alias",
            key_models=["k-alias", "ws-named", "ws-target"],
            key_fields={"aliases": {"k-alias": "ws-named"}},
            real_pre_call=True,
        )

        ws.close.assert_not_awaited()
        assert routed.await_args.kwargs["data"]["model"] == "ws-target"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("opening", ["query", "first_frame"])
    async def test_socket_whose_alias_target_a_key_alias_serves_from_a_free_group_skips_the_spent_budget_like_http(
        self, opening: Literal["query", "first_frame"]
    ):
        ws, routed = await self._open_socket_on_router_settings_alias(
            opening=opening,
            model="ws-named",
            key_models=["ws-target", "ws-fb"],
            key_fields={
                "aliases": {"ws-target": "ws-fb"},
                "model_max_budget": {"ws-target": {"max_budget": 0.0, "budget_duration": "1d"}},
            },
            zero_cost_models=frozenset({"ws-fb"}),
        )

        ws.close.assert_not_awaited()
        assert routed.await_args.kwargs["data"]["model"] == "ws-target"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("opening", ["query", "first_frame"])
    async def test_custom_auth_socket_on_a_chained_alias_is_refused_the_last_target_its_team_leaves_out_like_http(
        self, opening: Literal["query", "first_frame"]
    ):
        ws, routed = await self._open_socket_on_router_settings_alias(
            opening=opening,
            model="ws-named",
            key_models=[],
            model_group_alias=MappingProxyType({"ws-named": "ws-target", "ws-target": "ws-fb"}),
            key_fields={"team_id": "team-ws", "team_models": ["ws-named", "ws-target"]},
            custom_auth=True,
            general_settings={"custom_auth_run_common_checks": True, "custom_auth_enforce_key_models": False},
            real_pre_call=True,
        )

        routed.assert_not_awaited()
        ws.close.assert_awaited_once_with(code=1008, reason="Pre-call error")
        error_frame: Final = json.loads(ws.send_text.await_args.args[0])
        assert error_frame["status"] == 403
        assert "ws-fb" in error_frame["error"]["message"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("opening", ["query", "first_frame"])
    @pytest.mark.parametrize(
        "general_settings,zero_cost_models,refused",
        [
            ({}, frozenset(), False),
            ({"custom_auth_run_common_checks": True, "custom_auth_enforce_key_models": False}, frozenset(), False),
            ({"custom_auth_run_common_checks": True}, frozenset(), True),
            ({"custom_auth_run_common_checks": True}, frozenset({"ws-target"}), True),
        ],
        ids=[
            "default-custom-auth",
            "common-checks-without-key-models",
            "common-checks-with-key-models",
            "common-checks-with-key-models-free-target",
        ],
    )
    async def test_custom_auth_socket_on_an_alias_its_models_leave_out_follows_http_key_model_enforcement(
        self,
        opening: Literal["query", "first_frame"],
        general_settings: dict[str, object],
        zero_cost_models: frozenset[str],
        refused: bool,
    ):
        ws, routed = await self._open_socket_on_router_settings_alias(
            opening=opening,
            model="ws-named",
            key_models=["ws-named"],
            custom_auth=True,
            general_settings=general_settings,
            zero_cost_models=zero_cost_models,
        )

        if refused:
            routed.assert_not_awaited()
            ws.close.assert_awaited_once_with(code=1008, reason="Pre-call error")
            error_frame: Final = json.loads(ws.send_text.await_args.args[0])
            assert error_frame["status"] == 403
            assert "ws-target" in error_frame["error"]["message"]
            return
        ws.close.assert_not_awaited()
        assert routed.await_args.kwargs["data"]["model"] == "ws-target"


class TestReadWSModelFromFirstFrameErrors:
    @pytest.mark.asyncio
    async def test_transport_error_first_frame_closes_with_internal_error(self):
        import asyncio

        from litellm.proxy.response_api_endpoints.endpoints import (
            _read_ws_model_from_first_frame,
        )

        ws = MagicMock()
        ws.receive_text = AsyncMock(side_effect=asyncio.TimeoutError())
        ws.send_text = AsyncMock()
        ws.close = AsyncMock()

        result = await _read_ws_model_from_first_frame(ws)

        assert result is None
        ws.send_text.assert_not_awaited()
        ws.close.assert_awaited_once_with(code=1011, reason="Internal server error")

    @pytest.mark.asyncio
    async def test_invalid_json_sends_error_and_closes(self):
        from litellm.proxy.response_api_endpoints.endpoints import (
            _read_ws_model_from_first_frame,
        )

        ws = MagicMock()
        ws.receive_text = AsyncMock(return_value="this is not json")
        ws.send_text = AsyncMock()
        ws.close = AsyncMock()

        result = await _read_ws_model_from_first_frame(ws)

        assert result is None
        payload = json.loads(ws.send_text.await_args.args[0])
        assert payload["error"]["message"] == "First message is not valid JSON."
        ws.close.assert_awaited_once_with(code=1008, reason="Invalid JSON in first message")

    @pytest.mark.asyncio
    async def test_missing_model_sends_error_and_closes(self):
        from litellm.proxy.response_api_endpoints.endpoints import (
            _read_ws_model_from_first_frame,
        )

        ws = MagicMock()
        ws.receive_text = AsyncMock(return_value=json.dumps({"type": "response.create", "input": []}))
        ws.send_text = AsyncMock()
        ws.close = AsyncMock()

        result = await _read_ws_model_from_first_frame(ws)

        assert result is None
        payload = json.loads(ws.send_text.await_args.args[0])
        assert "No model provided" in payload["error"]["message"]
        ws.close.assert_awaited_once_with(code=1008, reason="No model provided")

    @pytest.mark.asyncio
    async def test_valid_first_frame_returns_model_and_raw(self):
        from litellm.proxy.response_api_endpoints.endpoints import (
            _read_ws_model_from_first_frame,
        )

        raw = json.dumps({"type": "response.create", "model": "gpt-4o", "input": []})
        ws = MagicMock()
        ws.receive_text = AsyncMock(return_value=raw)
        ws.send_text = AsyncMock()
        ws.close = AsyncMock()

        result = await _read_ws_model_from_first_frame(ws)

        assert result == ("gpt-4o", raw)
        ws.send_text.assert_not_awaited()
        ws.close.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_query_model_wins_over_first_frame_model(self):
        from litellm.proxy.response_api_endpoints.endpoints import (
            _read_ws_model_from_first_frame,
        )

        raw = json.dumps({"type": "response.create", "model": "gpt-4o", "input": []})
        ws = MagicMock()
        ws.receive_text = AsyncMock(return_value=raw)
        ws.send_text = AsyncMock()
        ws.close = AsyncMock()

        result = await _read_ws_model_from_first_frame(ws, query_model="reasoning-group")

        assert result == ("reasoning-group", raw)
        ws.close.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_query_model_satisfies_a_first_frame_without_model(self):
        from litellm.proxy.response_api_endpoints.endpoints import (
            _read_ws_model_from_first_frame,
        )

        raw = json.dumps({"type": "response.create", "input": []})
        ws = MagicMock()
        ws.receive_text = AsyncMock(return_value=raw)
        ws.send_text = AsyncMock()
        ws.close = AsyncMock()

        result = await _read_ws_model_from_first_frame(ws, query_model="reasoning-group")

        assert result == ("reasoning-group", raw)
        ws.send_text.assert_not_awaited()
        ws.close.assert_not_awaited()


@pytest.mark.parametrize(
    "configured,expected",
    [
        (None, 3600.0),
        (60, 60.0),
        (1200, 1200.0),
        (7200, 7200.0),
        (59, 3600.0),
        (0, 3600.0),
        (9000, 3600.0),
        ("not-a-number", 3600.0),
    ],
)
def test_responses_ws_session_limit_resolution(monkeypatch, configured, expected):
    from litellm.proxy.proxy_server import general_settings
    from litellm.proxy.response_api_endpoints.endpoints import (
        _resolve_responses_ws_session_limit_seconds,
    )

    if configured is None:
        monkeypatch.delitem(general_settings, "responses_websocket_session_limit_seconds", raising=False)
    else:
        monkeypatch.setitem(general_settings, "responses_websocket_session_limit_seconds", configured)

    assert _resolve_responses_ws_session_limit_seconds() == expected


class TestManagedResponsesSameProvider:
    def _handler(self, model, custom_llm_provider=None):
        from litellm.responses.streaming_iterator import (
            ManagedResponsesWebSocketHandler,
        )

        return ManagedResponsesWebSocketHandler(
            websocket=MagicMock(),
            model=model,
            logging_obj=MagicMock(),
            custom_llm_provider=custom_llm_provider,
        )

    def test_none_model_treated_as_same_provider(self):
        assert self._handler("openai/gpt-4o")._same_provider(None) is True

    def test_identical_model_is_same_provider(self):
        assert self._handler("openai/gpt-4o")._same_provider("openai/gpt-4o") is True

    def test_same_provider_different_model(self):
        assert self._handler("gpt-4o")._same_provider("gpt-4o-mini") is True

    def test_different_provider_is_not_same(self):
        assert self._handler("gpt-4o")._same_provider("vertex_ai/gemini-2.0-flash") is False

    def test_inject_credentials_keeps_provider_for_same_provider_model(self):
        handler = self._handler("gpt-4o", custom_llm_provider="openai")
        call_kwargs: dict = {}
        handler._inject_credentials(call_kwargs, model="gpt-4o-mini")
        assert call_kwargs["custom_llm_provider"] == "openai"

    def test_inject_credentials_drops_provider_for_cross_provider_model(self):
        handler = self._handler("gpt-4o", custom_llm_provider="openai")
        call_kwargs: dict = {}
        handler._inject_credentials(call_kwargs, model="vertex_ai/gemini-2.0-flash")
        assert "custom_llm_provider" not in call_kwargs

    def test_unresolvable_connection_model_falls_back_to_custom_provider(self):
        handler = self._handler("my-custom-deployment", custom_llm_provider="openai")
        assert handler._same_provider("gpt-4o-mini") is True
        call_kwargs: dict = {}
        handler._inject_credentials(call_kwargs, model="gpt-4o-mini")
        assert call_kwargs["custom_llm_provider"] == "openai"

    def test_unresolvable_connection_model_still_drops_cross_provider(self):
        handler = self._handler("my-custom-deployment", custom_llm_provider="openai")
        call_kwargs: dict = {}
        handler._inject_credentials(call_kwargs, model="vertex_ai/gemini-2.0-flash")
        assert "custom_llm_provider" not in call_kwargs


def _auth_override():
    from litellm.proxy._types import UserAPIKeyAuth

    return UserAPIKeyAuth(api_key="sk-test-cursor", user_id="cursor-user")


def test_cursor_chat_completions_messages_body_uses_chat_pipeline():
    """A genuine chat-completions body (``messages`` present; what Cursor sends for
    models whose BYOK it already fixed) must run through the standard chat pipeline
    untouched: multi-turn tool history (assistant tool_calls + role="tool" results)
    and nested chat-format tool defs are valid there, while blindly renaming
    ``messages`` to ``input`` (the pre-fix behavior) produced items the Responses API
    rejects. Asserts acompletion is called with the exact messages and aresponses is
    never touched."""
    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth

    import litellm.proxy.proxy_server as ps

    messages = [
        {"role": "user", "content": "read a file"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_hist1",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": '{"path": "a.py"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_hist1", "content": "file contents"},
        {"role": "user", "content": "now summarize"},
    ]

    mock_router = MagicMock()
    mock_router.acompletion = AsyncMock(
        return_value=litellm.ModelResponse(
            id="chatcmpl-cursor-1",
            choices=[
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "summary"},
                    "finish_reason": "stop",
                }
            ],
            model="gpt-4o",
        )
    )
    mock_router.aresponses = AsyncMock()
    mock_router.get_available_deployment = MagicMock(return_value=None)

    app.dependency_overrides[user_api_key_auth] = _auth_override
    try:
        with patch.object(ps, "llm_router", mock_router):
            client = TestClient(app)
            response = client.post(
                "/cursor/chat/completions",
                json={
                    "model": "gpt-4o",
                    "messages": messages,
                    "tools": [
                        {
                            "type": "function",
                            "function": {"name": "read_file", "parameters": {"type": "object"}},
                        }
                    ],
                },
                headers={"Authorization": "Bearer sk-test-cursor"},
            )
    finally:
        app.dependency_overrides.pop(user_api_key_auth, None)

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["choices"][0]["message"]["content"] == "summary"
    assert "output" not in body

    mock_router.acompletion.assert_called_once()
    called_kwargs = mock_router.acompletion.call_args.kwargs
    assert called_kwargs["messages"] == messages
    assert "input" not in called_kwargs
    mock_router.aresponses.assert_not_called()


def test_cursor_chat_completions_input_body_uses_responses_pipeline_and_strips_stream_options():
    """A Responses-shaped body (``input``, no ``messages``; what Cursor agent mode
    sends) must run through the Responses pipeline with chat-completions output, and
    ``stream_options`` (chat-completions-only; Cursor sends include_usage) must be
    stripped before the Responses call since OpenAI's Responses API rejects it.
    Stripping must not mutate the dict _read_request_body returned: that can be the
    request-scope cached parsed body itself, and removing a key from it corrupts the
    cache's key snapshot so any later _read_request_body caller (spend tracking,
    logging hooks) silently gets an empty body; a follow-up read must still see the
    full original body."""
    import asyncio

    from openai.types.responses import ResponseOutputMessage, ResponseOutputText

    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
    from litellm.proxy.common_utils.http_parsing_utils import (
        read_request_body as real_read_request_body,
    )
    from litellm.types.llms.openai import ResponsesAPIResponse

    import litellm.proxy.proxy_server as ps

    captured_requests = []

    async def capturing_read_request_body(request):
        captured_requests.append(request)
        return await real_read_request_body(request=request)

    mock_router = MagicMock()
    mock_router.aresponses = AsyncMock(
        return_value=ResponsesAPIResponse(
            id="resp_cursor_agent1",
            created_at=1234567890,
            model="gpt-4o",
            object="response",
            output=[
                ResponseOutputMessage(
                    id="msg_agent1",
                    type="message",
                    role="assistant",
                    status="completed",
                    content=[ResponseOutputText(type="output_text", text="agent reply", annotations=[])],
                )
            ],
        )
    )
    mock_router.acompletion = AsyncMock()

    app.dependency_overrides[user_api_key_auth] = _auth_override
    try:
        with (
            patch.object(ps, "llm_router", mock_router),
            patch(
                "litellm.proxy.response_api_endpoints.endpoints.read_request_body",
                side_effect=capturing_read_request_body,
            ),
        ):
            client = TestClient(app)
            response = client.post(
                "/cursor/chat/completions",
                json={
                    "model": "gpt-4o",
                    "input": [{"role": "user", "content": "hello"}],
                    "stream_options": {"include_usage": True},
                },
                headers={"Authorization": "Bearer sk-test-cursor"},
            )
    finally:
        app.dependency_overrides.pop(user_api_key_auth, None)

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["choices"][0]["message"]["content"] == "agent reply"
    assert "output" not in body

    mock_router.aresponses.assert_called_once()
    called_kwargs = mock_router.aresponses.call_args.kwargs
    assert "stream_options" not in called_kwargs
    mock_router.acompletion.assert_not_called()

    assert captured_requests
    followup_body = asyncio.run(real_read_request_body(request=captured_requests[0]))
    assert followup_body.get("stream_options") == {"include_usage": True}
    assert followup_body.get("input") == [{"role": "user", "content": "hello"}]


@pytest.mark.parametrize("upstream_cost", [None, 0.5])
def test_cursor_chat_completions_input_body_answers_with_the_upstream_usage_cost_not_the_litellm_bill(
    upstream_cost: float | None,
):
    from openai.types.responses import ResponseOutputMessage, ResponseOutputText

    from litellm.litellm_core_utils.core_helpers import stamp_litellm_bill_on_usage
    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
    from litellm.types.llms.openai import ResponsesAPIResponse

    import litellm.proxy.proxy_server as ps

    billed: Final = ResponsesAPIResponse(
        id="resp_cursor_billed",
        created_at=1234567890,
        model="gpt-4o",
        object="response",
        output=[
            ResponseOutputMessage(
                id="msg_billed",
                type="message",
                role="assistant",
                status="completed",
                content=[ResponseOutputText(type="output_text", text="agent reply", annotations=[])],
            )
        ],
        usage={"input_tokens": 4, "output_tokens": 3, "total_tokens": 7, "cost": upstream_cost},
    )
    stamp_litellm_bill_on_usage(billed, billed.usage, 0.25)
    mock_router: Final = MagicMock()
    mock_router.aresponses = AsyncMock(return_value=billed)

    app.dependency_overrides[user_api_key_auth] = _auth_override
    try:
        with patch.object(ps, "llm_router", mock_router):
            response = TestClient(app).post(
                "/cursor/chat/completions",
                json={"model": "gpt-4o", "input": [{"role": "user", "content": "hello"}]},
                headers={"Authorization": "Bearer sk-test-cursor"},
            )
    finally:
        app.dependency_overrides.pop(user_api_key_auth, None)

    assert response.status_code == 200, response.text
    assert response.json()["usage"].get("cost") == upstream_cost, response.text
    assert billed.usage.cost == 0.25


_CURSOR_UPSTREAM: Final = "https://openrouter.example/api/v1"


class _ProviderStreamThatGeneratesUntilClosed(httpx.AsyncByteStream):
    def __init__(self) -> None:
        self.closed: Final = asyncio.Event()

    async def __aiter__(self) -> AsyncIterator[bytes]:
        created: Final = {
            "type": "response.created",
            "sequence_number": 0,
            "response": {
                "id": "gen-cursor-cut",
                "object": "response",
                "created_at": 1700000000,
                "model": "deepseek/deepseek-r1-0528",
                "status": "in_progress",
                "output": [],
                "parallel_tool_calls": True,
                "tool_choice": "auto",
                "tools": [],
            },
        }
        delta: Final = {
            "type": "response.output_text.delta",
            "sequence_number": 1,
            "item_id": "msg_cursor_cut",
            "output_index": 0,
            "content_index": 0,
            "delta": "Once upon a time",
        }
        for event in (created, delta):
            yield f"event: {event['type']}\ndata: {json.dumps(event)}\n\n".encode()
        await self.closed.wait()

    async def aclose(self) -> None:
        self.closed.set()


async def _hang_up_after_the_first_chunk(path: str, body: Mapping[str, object]) -> None:
    hung_up: Final = asyncio.Event()
    request_messages: Final = iter([{"type": "http.request", "body": json.dumps(body).encode(), "more_body": False}])

    async def receive() -> Mapping[str, object]:
        next_message: Final = next(request_messages, None)
        if next_message is not None:
            return next_message
        await hung_up.wait()
        return {"type": "http.disconnect"}

    async def send(message: Mapping[str, object]) -> None:
        if message["type"] == "http.response.body" and b"data:" in cast(bytes, message.get("body", b"")):
            hung_up.set()

    await app(
        {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": path,
            "raw_path": path.encode(),
            "query_string": b"",
            "root_path": "",
            "headers": [(b"content-type", b"application/json"), (b"authorization", b"Bearer <API_KEY>")],
            "client": ("127.0.0.1", 50000),
            "server": ("testserver", 80),
        },
        receive,
        send,
    )


@pytest.mark.asyncio
async def test_a_cursor_stream_the_client_hangs_up_on_closes_the_provider_stream_at_the_hang_up(
    monkeypatch: pytest.MonkeyPatch,
):
    import litellm.proxy.proxy_server as ps
    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth

    monkeypatch.setattr(
        ps,
        "llm_router",
        litellm.Router(
            model_list=[
                {
                    "model_name": "r1-0528-openrouter",
                    "litellm_params": {
                        "model": "openrouter/deepseek/deepseek-r1-0528",
                        "api_base": _CURSOR_UPSTREAM,
                        "api_key": "fixture-key",
                    },
                }
            ],
            num_retries=0,
        ),
    )
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setitem(app.dependency_overrides, user_api_key_auth, _auth_override)
    provider_stream: Final = _ProviderStreamThatGeneratesUntilClosed()
    with respx.mock(assert_all_called=True) as transport:
        transport.post(_CURSOR_UPSTREAM + "/responses").mock(
            return_value=httpx.Response(200, stream=provider_stream, headers={"content-type": "text/event-stream"})
        )
        await _hang_up_after_the_first_chunk(
            "/cursor/chat/completions",
            {"model": "r1-0528-openrouter", "input": [{"role": "user", "content": "tell me a story"}], "stream": True},
        )

        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(provider_stream.closed.wait(), timeout=5)

    assert provider_stream.closed.is_set(), "the provider keeps generating while its stream stays open"


def test_cursor_models_route_delegates_to_model_list():
    """Clients pointed at <proxy>/cursor as an OpenAI-compatible base URL resolve and
    verify keys via GET {base}/models (the OpenAI SDK contract). Without a dedicated
    route those requests fall through to the Cursor Cloud Agents passthrough and 401
    for lack of a Cursor API key, so BYOK verification fails before any chat request
    is sent. Both /cursor/models and /cursor/v1/models must serve the standard model
    list instead."""
    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth

    import litellm.proxy.proxy_server as ps

    model_payload = {"data": [{"id": "gpt-5.6", "object": "model"}], "object": "list"}

    app.dependency_overrides[user_api_key_auth] = _auth_override
    try:
        with patch.object(ps, "model_list", AsyncMock(return_value=model_payload)) as mock_model_list:
            client = TestClient(app)
            for path in ("/cursor/models", "/cursor/v1/models"):
                response = client.get(path, headers={"Authorization": "Bearer sk-test-cursor"})
                assert response.status_code == 200, f"{path}: {response.text}"
                assert response.json() == model_payload
            assert mock_model_list.call_count == 2
    finally:
        app.dependency_overrides.pop(user_api_key_auth, None)


class TestNestFlatChatTools:
    def test_flat_custom_tool_is_nested(self):
        from litellm.proxy.response_api_endpoints.endpoints import _convert_tool_envelope

        result = _convert_tool_envelope(
            {"type": "custom", "name": "ApplyPatch", "description": "V4A patch", "format": {"type": "text"}},
            to_chat=True,
        )
        assert result == {
            "type": "custom",
            "custom": {"name": "ApplyPatch", "description": "V4A patch", "format": {"type": "text"}},
        }

    def test_flat_function_tool_is_nested(self):
        from litellm.proxy.response_api_endpoints.endpoints import _convert_tool_envelope

        result = _convert_tool_envelope(
            {"type": "function", "name": "read_file", "description": "d", "parameters": {"type": "object"}},
            to_chat=True,
        )
        assert result == {
            "type": "function",
            "function": {"name": "read_file", "description": "d", "parameters": {"type": "object"}},
        }

    def test_already_nested_and_unrecognized_tools_pass_through_unchanged(self):
        from litellm.proxy.response_api_endpoints.endpoints import _convert_tool_envelope

        tools = [
            {"type": "custom", "custom": {"name": "already_nested"}},
            {"type": "function", "function": {"name": "f", "parameters": {}}},
            {"type": "web_search"},
            {"type": "custom"},
            {"name": "typeless"},
            {},
            "junk",
            None,
            42,
        ]
        assert [_convert_tool_envelope(tool, to_chat=True) for tool in tools] == tools


class TestCursorMessagesArmToolNormalization:
    @pytest.mark.asyncio
    async def test_flat_custom_tool_nested_before_chat_completion_delegation(self):
        from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
        from litellm.proxy._types import UserAPIKeyAuth

        seen = {}

        async def fake_chat_completion(request, fastapi_response, model, user_api_key_dict):
            from litellm.proxy.common_utils.http_parsing_utils import read_request_body

            seen["body"] = await read_request_body(request=request)
            return {"id": "chatcmpl-fake", "object": "chat.completion", "choices": []}

        app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(api_key=MASTER_KEY)
        try:
            with patch("litellm.proxy.proxy_server.chat_completion", new=fake_chat_completion):
                client = TestClient(app)
                response = client.post(
                    "/cursor/chat/completions",
                    json={
                        "model": "gpt-5.6",
                        "messages": [{"role": "user", "content": "use ApplyPatch"}],
                        "tools": [
                            {
                                "type": "function",
                                "function": {"name": "read_file", "parameters": {"type": "object"}},
                            },
                            {
                                "type": "custom",
                                "name": "ApplyPatch",
                                "description": "V4A patch",
                                "format": {
                                    "type": "grammar",
                                    "definition": "start: patch",
                                    "syntax": "lark",
                                },
                            },
                        ],
                        "tool_choice": {"type": "custom", "name": "ApplyPatch"},
                    },
                    headers={"Authorization": "Bearer sk-9876"},
                )
        finally:
            app.dependency_overrides.pop(user_api_key_auth, None)

        assert response.status_code == 200
        assert seen["body"]["tools"] == [
            {"type": "function", "function": {"name": "read_file", "parameters": {"type": "object"}}},
            {
                "type": "custom",
                "custom": {
                    "name": "ApplyPatch",
                    "description": "V4A patch",
                    "format": {
                        "type": "grammar",
                        "grammar": {"definition": "start: patch", "syntax": "lark"},
                    },
                },
            },
        ]
        assert seen["body"]["tool_choice"] == {"type": "custom", "custom": {"name": "ApplyPatch"}}
        assert seen["body"]["messages"] == [{"role": "user", "content": "use ApplyPatch"}]

    @pytest.mark.asyncio
    async def test_messages_body_without_flat_tools_leaves_parsed_body_cache_untouched(self):
        from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
        from litellm.proxy._types import UserAPIKeyAuth

        seen = {}

        async def fake_chat_completion(request, fastapi_response, model, user_api_key_dict):
            from litellm.proxy.common_utils.http_parsing_utils import read_request_body

            seen["body"] = await read_request_body(request=request)
            return {"id": "chatcmpl-fake", "object": "chat.completion", "choices": []}

        body = {
            "model": "gpt-5.6",
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [{"type": "function", "function": {"name": "f", "parameters": {}}}],
        }
        app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(api_key=MASTER_KEY)
        try:
            with patch("litellm.proxy.proxy_server.chat_completion", new=fake_chat_completion):
                client = TestClient(app)
                response = client.post(
                    "/cursor/chat/completions",
                    json=body,
                    headers={"Authorization": "Bearer sk-9876"},
                )
        finally:
            app.dependency_overrides.pop(user_api_key_auth, None)

        assert response.status_code == 200
        assert seen["body"]["tools"] == body["tools"]
        assert seen["body"]["messages"] == body["messages"]


class TestToolEnvelopeConversionMatrix:
    """
    Cursor mixes Responses API shapes into chat bodies PER LEVEL, independently
    (live-captured: a pre-nested custom envelope carrying a flat grammar format).
    Tool definitions and tool_choice share one envelope rule, so every cell of
    direction x envelope x format must land on that direction's canonical shape.
    """

    FLAT_GRAMMAR = {"type": "grammar", "definition": "start: patch", "syntax": "lark"}
    NESTED_GRAMMAR = {"type": "grammar", "grammar": {"definition": "start: patch", "syntax": "lark"}}
    TEXT = {"type": "text"}

    @pytest.mark.parametrize("to_chat", [True, False])
    @pytest.mark.parametrize("envelope", ["flat", "nested"])
    @pytest.mark.parametrize("format_shape", ["absent", "text", "flat_grammar", "nested_grammar"])
    def test_every_direction_envelope_and_format_lands_canonical(self, to_chat, envelope, format_shape):
        from litellm.proxy.response_api_endpoints.endpoints import _convert_tool_envelope

        format_value = {
            "absent": None,
            "text": self.TEXT,
            "flat_grammar": self.FLAT_GRAMMAR,
            "nested_grammar": self.NESTED_GRAMMAR,
        }[format_shape]
        payload = {"name": "ApplyPatch", "description": "V4A patch"}
        if format_value is not None:
            payload["format"] = format_value
        tool = {"type": "custom", "custom": payload} if envelope == "nested" else {"type": "custom", **payload}

        canonical_payload = {"name": "ApplyPatch", "description": "V4A patch"}
        if format_shape in ("flat_grammar", "nested_grammar"):
            canonical_payload["format"] = self.NESTED_GRAMMAR if to_chat else self.FLAT_GRAMMAR
        elif format_shape == "text":
            canonical_payload["format"] = self.TEXT
        expected = (
            {"type": "custom", "custom": canonical_payload} if to_chat else {"type": "custom", **canonical_payload}
        )

        assert _convert_tool_envelope(tool, to_chat=to_chat) == expected

    def test_nested_envelope_with_flat_grammar_matches_live_cursor_capture(self):
        from litellm.proxy.response_api_endpoints.endpoints import _convert_tool_envelope

        cursor_tool = {"type": "custom", "custom": {"name": "ApplyPatch", "format": self.FLAT_GRAMMAR}}
        assert _convert_tool_envelope(cursor_tool, to_chat=True) == {
            "type": "custom",
            "custom": {"name": "ApplyPatch", "format": self.NESTED_GRAMMAR},
        }

    @pytest.mark.parametrize("to_chat", [True, False])
    def test_conversion_is_idempotent(self, to_chat):
        from litellm.proxy.response_api_endpoints.endpoints import _convert_tool_envelope

        once = _convert_tool_envelope({"type": "custom", "name": "A", "format": self.FLAT_GRAMMAR}, to_chat=to_chat)
        assert _convert_tool_envelope(once, to_chat=to_chat) == once

    def test_nested_function_tool_flattens_and_flat_passes_through(self):
        from litellm.proxy.response_api_endpoints.endpoints import _convert_tool_envelope

        nested = {"type": "function", "function": {"name": "read_file", "parameters": {"type": "object"}}}
        flat = {"type": "function", "name": "read_file", "parameters": {"type": "object"}}
        assert _convert_tool_envelope(nested, to_chat=False) == flat
        assert _convert_tool_envelope(flat, to_chat=False) == flat

    @pytest.mark.parametrize("to_chat", [True, False])
    def test_unrecognized_entries_pass_through(self, to_chat):
        from litellm.proxy.response_api_endpoints.endpoints import _convert_tool_envelope

        entries = [{"type": "web_search"}, {"type": "custom"}, "junk", None, {}, 42, {"type": "auto"}]
        assert [_convert_tool_envelope(entry, to_chat=to_chat) for entry in entries] == entries

    @pytest.mark.parametrize("to_chat", [True, False])
    def test_empty_nested_envelope_falls_back_to_top_level_payload(self, to_chat):
        """An empty nested envelope must not shadow payload fields that sit at the top
        level; treating the empty dict as the sole payload source dropped the name."""
        from litellm.proxy.response_api_endpoints.endpoints import _convert_tool_envelope

        hybrid = {"type": "custom", "custom": {}, "name": "ApplyPatch", "format": self.TEXT}
        expected_payload = {"name": "ApplyPatch", "format": self.TEXT}
        expected = {"type": "custom", "custom": expected_payload} if to_chat else {"type": "custom", **expected_payload}
        assert _convert_tool_envelope(hybrid, to_chat=to_chat) == expected

    def test_nested_payload_wins_over_stray_top_level_fields(self):
        from litellm.proxy.response_api_endpoints.endpoints import _convert_tool_envelope

        tool = {"type": "custom", "custom": {"name": "NestedName"}, "name": "TopName"}
        assert _convert_tool_envelope(tool, to_chat=False) == {"type": "custom", "name": "NestedName"}

    @pytest.mark.parametrize("to_chat", [True, False])
    def test_nameless_envelope_passes_through_unchanged(self, to_chat):
        from litellm.proxy.response_api_endpoints.endpoints import _convert_tool_envelope

        nameless = {"type": "custom", "custom": {}, "description": "no name anywhere"}
        assert _convert_tool_envelope(nameless, to_chat=to_chat) == nameless


class TestToolChoiceSharesTheToolEnvelopeRule:
    """
    tool_choice carries the same {"type": T, T: {...}} chat envelope as a tool
    definition, so it converts through the same function in both directions.
    OpenAI requires the nested key on chat (SDK ChatCompletionNamedToolChoiceParam
    and ChatCompletionNamedToolChoiceCustomParam both mark it Required).
    """

    @pytest.mark.parametrize("choice_type", ["custom", "function"])
    def test_flat_tool_choice_is_nested_for_chat(self, choice_type):
        from litellm.proxy.response_api_endpoints.endpoints import _convert_tool_envelope

        assert _convert_tool_envelope({"type": choice_type, "name": "ApplyPatch"}, to_chat=True) == {
            "type": choice_type,
            choice_type: {"name": "ApplyPatch"},
        }

    @pytest.mark.parametrize("choice_type", ["custom", "function"])
    def test_nested_tool_choice_is_flattened_for_responses(self, choice_type):
        from litellm.proxy.response_api_endpoints.endpoints import _convert_tool_envelope

        assert _convert_tool_envelope({"type": choice_type, choice_type: {"name": "ApplyPatch"}}, to_chat=False) == {
            "type": choice_type,
            "name": "ApplyPatch",
        }

    @pytest.mark.parametrize("to_chat", [True, False])
    def test_sentinel_and_malformed_tool_choice_pass_through(self, to_chat):
        from litellm.proxy.response_api_endpoints.endpoints import _convert_tool_envelope

        for unchanged in ("auto", "required", "none", None, {"type": "auto"}, 42):
            assert _convert_tool_envelope(unchanged, to_chat=to_chat) == unchanged


class TestNormalizeToolDialectCoversBothFields:
    """
    The regression that motivated one normalizer: tools were converted while
    tool_choice was left flat, so OpenAI rejected the request. Both fields move
    together in a single call, on both arms.
    """

    @pytest.mark.parametrize("to_chat", [True, False])
    def test_tools_and_tool_choice_convert_together(self, to_chat):
        from litellm.proxy.response_api_endpoints.endpoints import _normalize_tool_dialect

        flat = {"type": "custom", "name": "ApplyPatch"}
        nested = {"type": "custom", "custom": {"name": "ApplyPatch"}}
        source = flat if to_chat else nested
        expected = nested if to_chat else flat

        out = _normalize_tool_dialect({"messages": [], "tools": [source], "tool_choice": source}, to_chat=to_chat)
        assert out["tools"] == [expected]
        assert out["tool_choice"] == expected

    def test_body_needing_no_conversion_is_returned_by_identity(self):
        from litellm.proxy.response_api_endpoints.endpoints import _normalize_tool_dialect

        data = {"messages": [], "tools": [{"type": "function", "function": {"name": "f"}}], "tool_choice": "auto"}
        assert _normalize_tool_dialect(data, to_chat=True) is data

    def test_absent_tool_fields_are_not_invented(self):
        from litellm.proxy.response_api_endpoints.endpoints import _normalize_tool_dialect

        data = {"messages": [{"role": "user", "content": "hi"}]}
        result = _normalize_tool_dialect(data, to_chat=True)
        assert result == data
        assert "tools" not in result and "tool_choice" not in result


class TestCursorInputArmFlattening:
    @pytest.mark.asyncio
    async def test_nested_chat_shapes_in_input_body_reach_aresponses_flattened(self):
        from litellm.proxy._types import UserAPIKeyAuth
        from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
        from openai.types.responses import ResponseOutputMessage, ResponseOutputText

        from litellm.types.llms.openai import ResponsesAPIResponse

        mock_response = ResponsesAPIResponse(
            id="resp_flat123",
            created_at=1234567890,
            model="gpt-5.6",
            object="response",
            output=[
                ResponseOutputMessage(
                    id="msg_flat123",
                    type="message",
                    role="assistant",
                    status="completed",
                    content=[ResponseOutputText(type="output_text", text="ok", annotations=[])],
                )
            ],
        )

        app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(api_key=MASTER_KEY)
        try:
            with patch("litellm.proxy.proxy_server.llm_router") as mock_router:
                mock_router.aresponses = AsyncMock(return_value=mock_response)
                client = TestClient(app)
                response = client.post(
                    "/cursor/chat/completions",
                    json={
                        "model": "gpt-5.6",
                        "input": [{"role": "user", "content": "use ApplyPatch"}],
                        "tools": [
                            {
                                "type": "custom",
                                "custom": {
                                    "name": "ApplyPatch",
                                    "format": {
                                        "type": "grammar",
                                        "grammar": {"definition": "start: patch", "syntax": "lark"},
                                    },
                                },
                            },
                            {"type": "function", "name": "read_file", "parameters": {"type": "object"}},
                        ],
                        "tool_choice": {"type": "custom", "custom": {"name": "ApplyPatch"}},
                    },
                    headers={"Authorization": "Bearer sk-9876"},
                )
        finally:
            app.dependency_overrides.pop(user_api_key_auth, None)

        assert response.status_code == 200
        call_kwargs = mock_router.aresponses.call_args.kwargs
        assert call_kwargs["tools"] == [
            {
                "type": "custom",
                "name": "ApplyPatch",
                "format": {"type": "grammar", "definition": "start: patch", "syntax": "lark"},
            },
            {"type": "function", "name": "read_file", "parameters": {"type": "object"}},
        ]
        assert call_kwargs["tool_choice"] == {"type": "custom", "name": "ApplyPatch"}


class TestChatCompletionsBodyDetection:
    def test_routing_matrix(self):
        from litellm.proxy.litellm_pre_call_utils import is_chat_completions_body as _is_chat_completions_body

        assert _is_chat_completions_body({"messages": [{"role": "user", "content": "hi"}]}) is True
        assert _is_chat_completions_body({"messages": [{"role": "user", "content": "hi"}], "input": []}) is True
        assert _is_chat_completions_body({"messages": None, "input": [{"role": "user", "content": "hi"}]}) is False
        assert _is_chat_completions_body({"messages": [], "input": [{"role": "user", "content": "hi"}]}) is False
        assert _is_chat_completions_body({"messages": None}) is True
        assert _is_chat_completions_body({"messages": []}) is True
        assert _is_chat_completions_body({"input": [{"role": "user", "content": "hi"}]}) is False
        assert _is_chat_completions_body({}) is False

    @pytest.mark.asyncio
    async def test_null_messages_stub_with_input_reaches_responses_arm(self):
        from openai.types.responses import ResponseOutputMessage, ResponseOutputText

        from litellm.proxy._types import UserAPIKeyAuth
        from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
        from litellm.types.llms.openai import ResponsesAPIResponse

        mock_response = ResponsesAPIResponse(
            id="resp_stub1",
            created_at=1234567890,
            model="gpt-5.6",
            object="response",
            output=[
                ResponseOutputMessage(
                    id="msg_stub1",
                    type="message",
                    role="assistant",
                    status="completed",
                    content=[ResponseOutputText(type="output_text", text="ok", annotations=[])],
                )
            ],
        )

        app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(api_key=MASTER_KEY)
        try:
            with patch("litellm.proxy.proxy_server.llm_router") as mock_router:
                mock_router.aresponses = AsyncMock(return_value=mock_response)
                client = TestClient(app)
                response = client.post(
                    "/cursor/chat/completions",
                    json={
                        "model": "gpt-5.6",
                        "messages": None,
                        "input": [{"role": "user", "content": "hello"}],
                    },
                    headers={"Authorization": "Bearer sk-9876"},
                )
        finally:
            app.dependency_overrides.pop(user_api_key_auth, None)

        assert response.status_code == 200
        assert mock_router.aresponses.call_args is not None
        assert mock_router.aresponses.call_args.kwargs["input"] == [{"role": "user", "content": "hello"}]


class TestParseCursorModelVariant:
    @pytest.mark.parametrize(
        "model,expected_base,expected_effort",
        [
            ("claude-opus-5-thinking-high", "claude-opus-5", "high"),
            ("claude-opus-5-thinking-xhigh-fast", "claude-opus-5", "xhigh"),
            ("gemini-3.0-pro-thinking-low", "gemini-3.0-pro", "low"),
            ("claude-opus-5-fast", "claude-opus-5", None),
            ("gpt-5.6-sol", "gpt-5.6-sol", None),
            ("foo-thinking-ultra-fast", "foo-thinking-ultra", None),
            ("gpt-5.6-thinking-max", "gpt-5.6", "max"),
            ("foo-thinking-mega-fast", "foo-thinking-mega", None),
            ("-thinking-high", "-thinking-high", None),
        ],
    )
    def test_parse_matrix(self, model, expected_base, expected_effort):
        from litellm.proxy.response_api_endpoints.endpoints import _parse_cursor_model_variant

        variant = _parse_cursor_model_variant(model)
        assert variant.base_model == expected_base
        assert variant.reasoning_effort == expected_effort


class TestResolveCursorModelVariant:
    @pytest.fixture(scope="class")
    def wildcard_router(self):
        from litellm import Router

        return Router(
            model_list=[
                {"model_name": "anthropic/*", "litellm_params": {"model": "anthropic/*", "api_key": "fake"}},
                {"model_name": "openai/*", "litellm_params": {"model": "openai/*", "api_key": "fake"}},
                {
                    "model_name": "explicit-alias-thinking-high",
                    "litellm_params": {"model": "anthropic/claude-opus-5", "api_key": "fake"},
                },
            ]
        )

    def test_chat_body_suffix_stripped_into_reasoning_effort(self, wildcard_router):
        from litellm.proxy.response_api_endpoints.endpoints import _resolve_cursor_model_variant

        body = {
            "model": "claude-opus-5-thinking-xhigh-fast",
            "messages": [{"role": "user", "content": "hi"}],
        }
        resolved = _resolve_cursor_model_variant(body, wildcard_router)
        assert resolved["model"] == "claude-opus-5"
        assert resolved["reasoning_effort"] == "xhigh"
        assert resolved["messages"] == body["messages"]
        assert body["model"] == "claude-opus-5-thinking-xhigh-fast"

    def test_responses_body_suffix_stripped_into_reasoning_dict(self, wildcard_router):
        from litellm.proxy.response_api_endpoints.endpoints import _resolve_cursor_model_variant

        body = {"model": "claude-opus-5-thinking-high", "input": [{"role": "user", "content": "hi"}]}
        resolved = _resolve_cursor_model_variant(body, wildcard_router)
        assert resolved["model"] == "claude-opus-5"
        assert resolved["reasoning"] == {"effort": "high"}

    def test_responses_body_merges_effort_into_existing_reasoning(self, wildcard_router):
        from litellm.proxy.response_api_endpoints.endpoints import _resolve_cursor_model_variant

        body = {
            "model": "claude-opus-5-thinking-high",
            "input": [{"role": "user", "content": "hi"}],
            "reasoning": {"summary": "auto"},
        }
        resolved = _resolve_cursor_model_variant(body, wildcard_router)
        assert resolved["model"] == "claude-opus-5"
        assert resolved["reasoning"] == {"summary": "auto", "effort": "high"}

    def test_existing_reasoning_effort_wins_but_model_still_rewritten(self, wildcard_router):
        from litellm.proxy.response_api_endpoints.endpoints import _resolve_cursor_model_variant

        chat_body = {
            "model": "claude-opus-5-thinking-high",
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning_effort": "low",
        }
        resolved_chat = _resolve_cursor_model_variant(chat_body, wildcard_router)
        assert resolved_chat["model"] == "claude-opus-5"
        assert resolved_chat["reasoning_effort"] == "low"

        responses_body = {
            "model": "claude-opus-5-thinking-high",
            "input": [{"role": "user", "content": "hi"}],
            "reasoning": {"effort": "low"},
        }
        resolved_responses = _resolve_cursor_model_variant(responses_body, wildcard_router)
        assert resolved_responses["model"] == "claude-opus-5"
        assert resolved_responses["reasoning"] == {"effort": "low"}

    def test_fast_only_suffix_strips_without_reasoning(self, wildcard_router):
        from litellm.proxy.response_api_endpoints.endpoints import _resolve_cursor_model_variant

        body = {"model": "claude-opus-5-fast", "messages": [{"role": "user", "content": "hi"}]}
        resolved = _resolve_cursor_model_variant(body, wildcard_router)
        assert resolved["model"] == "claude-opus-5"
        assert "reasoning_effort" not in resolved

    def test_explicitly_configured_suffixed_name_untouched(self, wildcard_router):
        from litellm.proxy.response_api_endpoints.endpoints import _resolve_cursor_model_variant

        body = {"model": "explicit-alias-thinking-high", "messages": [{"role": "user", "content": "hi"}]}
        assert _resolve_cursor_model_variant(body, wildcard_router) is body

    def test_provider_inferable_bare_name_untouched(self, wildcard_router):
        from litellm.proxy.response_api_endpoints.endpoints import _resolve_cursor_model_variant

        body = {"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "hi"}]}
        assert _resolve_cursor_model_variant(body, wildcard_router) is body

    def test_unservable_base_untouched(self, wildcard_router):
        from litellm.proxy.response_api_endpoints.endpoints import _resolve_cursor_model_variant

        body = {"model": "totally-unknown-thinking-high", "messages": [{"role": "user", "content": "hi"}]}
        assert _resolve_cursor_model_variant(body, wildcard_router) is body

    def test_no_router_untouched(self):
        from litellm.proxy.response_api_endpoints.endpoints import _resolve_cursor_model_variant

        body = {"model": "claude-opus-5-thinking-high", "messages": [{"role": "user", "content": "hi"}]}
        assert _resolve_cursor_model_variant(body, None) is body

    def test_missing_or_non_string_model_untouched(self, wildcard_router):
        from litellm.proxy.response_api_endpoints.endpoints import _resolve_cursor_model_variant

        no_model = {"messages": [{"role": "user", "content": "hi"}]}
        assert _resolve_cursor_model_variant(no_model, wildcard_router) is no_model
        null_model = {"model": None, "messages": [{"role": "user", "content": "hi"}]}
        assert _resolve_cursor_model_variant(null_model, wildcard_router) is null_model


def _router_serving_only(base_model: str) -> MagicMock:
    mock_router = route_entry_points_to_stubs(MagicMock())
    mock_router.model_names = set()
    mock_router.model_group_alias = {}
    mock_router.team_public_model_names = frozenset()
    mock_router.is_recognized_model.side_effect = lambda model: (
        model in mock_router.model_names or model in mock_router.model_group_alias
    )
    mock_router.router_general_settings.pass_through_all_models = False
    mock_router.default_deployment = None
    mock_router.pattern_router.patterns = {base_model: ["anthropic/*"]}
    mock_router.pattern_router.get_pattern.side_effect = lambda model: (
        [{"model_name": "anthropic/*"}] if model == base_model else None
    )
    return mock_router


class TestCursorModelSuffixResolutionEndToEnd:
    @pytest.mark.asyncio
    async def test_chat_arm_rewrites_suffixed_model_before_delegation(self):
        from litellm.proxy._types import UserAPIKeyAuth
        from litellm.proxy.auth.user_api_key_auth import user_api_key_auth

        seen = {}

        async def fake_chat_completion(request, fastapi_response, model, user_api_key_dict):
            from litellm.proxy.common_utils.http_parsing_utils import read_request_body

            seen["body"] = await read_request_body(request=request)
            return {"id": "chatcmpl-fake", "object": "chat.completion", "choices": []}

        app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(api_key=MASTER_KEY)
        try:
            with (
                patch("litellm.proxy.proxy_server.llm_router", new=_router_serving_only("claude-opus-5")),
                patch("litellm.proxy.proxy_server.chat_completion", new=fake_chat_completion),
            ):
                client = TestClient(app)
                response = client.post(
                    "/cursor/chat/completions",
                    json={
                        "model": "claude-opus-5-thinking-xhigh-fast",
                        "messages": [{"role": "user", "content": "hi"}],
                    },
                    headers={"Authorization": "Bearer sk-9876"},
                )
        finally:
            app.dependency_overrides.pop(user_api_key_auth, None)

        assert response.status_code == 200
        assert seen["body"]["model"] == "claude-opus-5"
        assert seen["body"]["reasoning_effort"] == "xhigh"
        assert seen["body"]["messages"] == [{"role": "user", "content": "hi"}]

    @pytest.mark.asyncio
    async def test_responses_arm_rewrites_suffixed_model_before_routing(self):
        from openai.types.responses import ResponseOutputMessage, ResponseOutputText

        from litellm.proxy._types import UserAPIKeyAuth
        from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
        from litellm.types.llms.openai import ResponsesAPIResponse

        mock_response = ResponsesAPIResponse(
            id="resp_suffix1",
            created_at=1234567890,
            model="claude-opus-5",
            object="response",
            output=[
                ResponseOutputMessage(
                    id="msg_suffix1",
                    type="message",
                    role="assistant",
                    status="completed",
                    content=[ResponseOutputText(type="output_text", text="ok", annotations=[])],
                )
            ],
        )

        mock_router = _router_serving_only("claude-opus-5")
        mock_router.aresponses = AsyncMock(return_value=mock_response)

        app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(api_key=MASTER_KEY)
        try:
            with patch("litellm.proxy.proxy_server.llm_router", new=mock_router):
                client = TestClient(app)
                response = client.post(
                    "/cursor/chat/completions",
                    json={
                        "model": "claude-opus-5-thinking-high",
                        "input": [{"role": "user", "content": "hello"}],
                    },
                    headers={"Authorization": "Bearer sk-9876"},
                )
        finally:
            app.dependency_overrides.pop(user_api_key_auth, None)

        assert response.status_code == 200
        assert mock_router.aresponses.call_args is not None
        assert mock_router.aresponses.call_args.kwargs["model"] == "claude-opus-5"
        assert mock_router.aresponses.call_args.kwargs["reasoning"] == {"effort": "high"}


def _cursor_budget_auth_env(base_model: str, spend: float):
    from litellm import Router
    from litellm.caching.dual_cache import DualCache
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.hooks.model_max_budget_limiter import (
        VIRTUAL_KEY_SPEND_CACHE_KEY_PREFIX,
        PROXY_VirtualKeyModelMaxBudgetLimiter,
    )

    valid_token = UserAPIKeyAuth(
        api_key="sk-cursor-budget-test",
        token="hashed-cursor-budget-token",
        model_max_budget={base_model: {"budget_limit": 0.00001, "time_period": "1d"}},
    )
    limiter = PROXY_VirtualKeyModelMaxBudgetLimiter(dual_cache=DualCache())
    limiter.dual_cache.in_memory_cache.set_cache(
        key=f"{VIRTUAL_KEY_SPEND_CACHE_KEY_PREFIX}:{valid_token.token}:{base_model}:1d",
        value=spend,
    )
    router = Router(
        model_list=[{"model_name": "anthropic/*", "litellm_params": {"model": "anthropic/*", "api_key": "fake"}}]
    )

    mock_proxy_logging_obj = MagicMock()
    mock_proxy_logging_obj.post_call_failure_hook = AsyncMock(return_value=None)

    proxy_server_attrs = {
        "prisma_client": MagicMock(),
        "user_api_key_cache": DualCache(),
        "proxy_logging_obj": mock_proxy_logging_obj,
        "master_key": "sk-master-key",
        "general_settings": {},
        "llm_model_list": [],
        "llm_router": router,
        "open_telemetry_logger": None,
        "model_max_budget_limiter": limiter,
        "user_custom_auth": None,
        "litellm_proxy_admin_name": "admin",
    }
    return valid_token, proxy_server_attrs


def _post_cursor_with_real_auth(valid_token, proxy_server_attrs, request_model: str):
    with (
        patch.multiple("litellm.proxy.proxy_server", **proxy_server_attrs),
        patch(
            "litellm.proxy.auth.resolvers.store.IdentityStore._resolve_key",
            new_callable=AsyncMock,
            return_value=valid_token,
        ),
    ):
        client = TestClient(app)
        return client.post(
            "/cursor/chat/completions",
            json={"model": request_model, "input": [{"role": "user", "content": "hi"}]},
            headers={"Authorization": "Bearer sk-cursor-budget-test"},
        )


class TestCursorVariantPerModelBudgetEnforcement:
    """Regression tests for the per-model budget bypass on /cursor/chat/completions.

    user_api_key_auth enforced key model_max_budget against the raw request model,
    but _resolve_cursor_model_variant only rewrote minted aliases like
    <base>-thinking-<level> to <base> inside the handler, after auth had already
    run. A key whose budget for <base> was exhausted could keep calling <base>
    through any unconfigured alias. The variant must now be resolved in a
    route-level dependency that runs before user_api_key_auth, so these tests
    exercise the real dependency chain (real auth, real budget limiter) through
    TestClient and fail if that ordering ever breaks."""

    def test_minted_alias_rejected_when_base_model_budget_exhausted(self):
        valid_token, attrs = _cursor_budget_auth_env(base_model="claude-opus-5", spend=1.0)

        response = _post_cursor_with_real_auth(valid_token, attrs, request_model="claude-opus-5-thinking-high")

        assert response.status_code == 422, response.text
        error = response.json()["error"]
        assert error["type"] == "budget_exceeded"
        assert "exceeded budget for model=claude-opus-5" in error["message"]

    def test_alias_rejection_matches_base_model_rejection(self):
        valid_token, attrs = _cursor_budget_auth_env(base_model="claude-opus-5", spend=1.0)

        base_response = _post_cursor_with_real_auth(valid_token, attrs, request_model="claude-opus-5")
        alias_response = _post_cursor_with_real_auth(valid_token, attrs, request_model="claude-opus-5-fast")

        assert base_response.status_code == 422, base_response.text
        assert alias_response.status_code == 422, alias_response.text
        assert alias_response.json() == base_response.json()


class TestCursorVariantResolvedBeforeAuth:
    """The route-level resolver dependency must rewrite the parsed body before
    user_api_key_auth reads it, so every auth check (model access, key and
    end-user model budgets, rate limits) sees the base model, and names the
    router already serves must reach auth untouched."""

    def _run_with_recording_auth(self, mock_router, request_model: str):
        from litellm.proxy._types import UserAPIKeyAuth
        from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
        from litellm.proxy.common_utils.http_parsing_utils import read_request_body

        from fastapi import Request

        bodies_seen_by_auth = []

        async def recording_auth(request: Request) -> UserAPIKeyAuth:
            bodies_seen_by_auth.append(await read_request_body(request=request))
            return UserAPIKeyAuth(api_key="sk-test-cursor")

        async def fake_chat_completion(request, fastapi_response, model, user_api_key_dict):
            return {"id": "chatcmpl-fake", "object": "chat.completion", "choices": []}

        app.dependency_overrides[user_api_key_auth] = recording_auth
        try:
            with (
                patch("litellm.proxy.proxy_server.llm_router", new=mock_router),
                patch("litellm.proxy.proxy_server.chat_completion", new=fake_chat_completion),
            ):
                client = TestClient(app)
                response = client.post(
                    "/cursor/chat/completions",
                    json={"model": request_model, "messages": [{"role": "user", "content": "hi"}]},
                    headers={"Authorization": "Bearer sk-test-cursor"},
                )
        finally:
            app.dependency_overrides.pop(user_api_key_auth, None)

        assert response.status_code == 200, response.text
        assert len(bodies_seen_by_auth) == 1
        return bodies_seen_by_auth[0]

    def test_auth_sees_base_model_for_minted_alias(self):
        auth_body = self._run_with_recording_auth(
            mock_router=_router_serving_only("claude-opus-5"),
            request_model="claude-opus-5-thinking-xhigh-fast",
        )
        assert auth_body["model"] == "claude-opus-5"
        assert auth_body["reasoning_effort"] == "xhigh"

    def test_auth_sees_servable_model_name_untouched(self):
        mock_router = _router_serving_only("claude-opus-5")
        mock_router.model_names = {"claude-opus-5-thinking-high"}

        auth_body = self._run_with_recording_auth(
            mock_router=mock_router,
            request_model="claude-opus-5-thinking-high",
        )
        assert auth_body["model"] == "claude-opus-5-thinking-high"
        assert "reasoning_effort" not in auth_body


class TestCursorGateRecognizesRoutingGroups:
    def test_group_name_variant_is_not_mangled(self):
        from litellm import Router
        from litellm.proxy.response_api_endpoints.endpoints import _resolve_cursor_model_variant

        router = Router(
            model_list=[{"model_name": "member-fast", "litellm_params": {"model": "openai/gpt-4o", "api_key": "fake"}}],
            routing_groups=[
                {"group_name": "grouped-thinking-high", "models": ["member-fast"], "routing_strategy": "simple-shuffle"}
            ],
        )
        body = {"model": "grouped-thinking-high", "messages": [{"role": "user", "content": "hi"}]}
        resolved = _resolve_cursor_model_variant(body, router)
        assert resolved["model"] == "grouped-thinking-high"
        assert "reasoning_effort" not in resolved


BLOCK_MESSAGE = "Content flagged by policy, response withheld"


def _post_blocked_responses(
    original_response: ResponsesAPIResponse | litellm.ModelResponse | None,
    payload: Mapping[str, object] | None = None,
) -> httpx.Response:
    from litellm.integrations.custom_guardrail import ModifyResponseException
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth

    exc = ModifyResponseException(
        message=BLOCK_MESSAGE,
        model="gpt-4o-mini",
        request_data={"model": "gpt-4o-mini", "input": "hi"},
        guardrail_name="zero-usage-regression",
        original_response=original_response,
    )
    mock_proxy_logging = MagicMock()
    mock_proxy_logging.post_call_failure_hook = AsyncMock()
    app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(
        api_key="sk-test", request_route="/v1/responses"
    )
    body = {"model": "gpt-4o-mini", "input": "Write a haiku about token accounting"}
    if payload:
        body.update(payload)
    try:
        with (
            patch(
                "litellm.proxy.response_api_endpoints.endpoints.ProxyBaseLLMRequestProcessing.base_process_llm_request",
                new=AsyncMock(side_effect=exc),
            ),
            patch("litellm.proxy.proxy_server.proxy_logging_obj", mock_proxy_logging),
        ):
            client = TestClient(app)
            return client.post("/v1/responses", json=body, headers={"Authorization": "Bearer sk-9876"})
    finally:
        app.dependency_overrides.pop(user_api_key_auth, None)


def _assert_blocked_output_item(item: Mapping[str, object], text: str) -> None:
    assert item["type"] == "message"
    assert item["id"].startswith("msg_")
    assert item["role"] == "assistant"
    assert item["status"] == "completed"
    assert item["content"][0]["type"] == "output_text"
    assert item["content"][0]["text"] == text


def _sse_data_frames(text: str) -> list[str]:
    return [line.removeprefix("data: ").strip() for line in text.splitlines() if line.startswith("data: ")]


class TestGuardrailBlockedResponsesUsage:
    """Regression tests for https://github.com/BerriAI/litellm/issues/36880.

    The ModifyResponseException handler in responses_api hardcoded the synthetic
    blocked reply's usage to zeros, discarding the real token counts the blocked
    upstream call consumed. The blocked reply must carry the usage from
    e.original_response, exactly like /v1/chat/completions already does."""

    def _post_blocked_responses(self, original_response):
        return _post_blocked_responses(original_response)

    def test_post_call_block_reports_real_upstream_usage(self):
        from litellm.types.llms.openai import ResponseAPIUsage, ResponsesAPIResponse

        original = ResponsesAPIResponse(
            id="resp_upstream",
            created_at=1,
            model="gpt-4o-mini",
            object="response",
            output=[],
            status="completed",
            usage=ResponseAPIUsage(input_tokens=14, output_tokens=20, total_tokens=34),
        )

        response = self._post_blocked_responses(original)

        assert response.status_code == 200, response.text
        body = response.json()
        assert body["output"][0]["content"][0]["text"] == "Content flagged by policy, response withheld"
        assert body["usage"]["input_tokens"] == 14
        assert body["usage"]["output_tokens"] == 20
        assert body["usage"]["total_tokens"] == 34

    def test_post_call_block_maps_bridged_chat_usage(self):
        original = litellm.ModelResponse()
        original.usage = litellm.Usage(prompt_tokens=14, completion_tokens=18, total_tokens=32)

        response = self._post_blocked_responses(original)

        assert response.status_code == 200, response.text
        usage = response.json()["usage"]
        assert usage["input_tokens"] == 14
        assert usage["output_tokens"] == 18
        assert usage["total_tokens"] == 32

    def test_pre_call_block_reports_zero_usage(self):
        response = self._post_blocked_responses(None)

        assert response.status_code == 200, response.text
        usage = response.json()["usage"]
        assert usage["input_tokens"] == 0
        assert usage["output_tokens"] == 0
        assert usage["total_tokens"] == 0


class TestResponsesInputTokens:
    """Regression tests for POST /v1/responses/input_tokens.

    The docs promise OpenAI-format token counting on the proxy, but the route was
    never registered, so the POST fell through to the GET/DELETE-only
    /v1/responses/{response_id} route and returned 405."""

    def _post_input_tokens(
        self,
        body: dict[str, Any],
        path: str = "/v1/responses/input_tokens",
        counter: AsyncMock | None = None,
        llm_router: litellm.Router | None = None,
        response_id_security: object | None = None,
        managed_files: object | None = None,
        headers: Mapping[str, str] = EMPTY_MAPPING,
        key_metadata: Mapping[str, object] = EMPTY_MAPPING,
        general_settings: Mapping[str, object] | None = None,
        raise_server_exceptions: bool = False,
    ) -> tuple[Response, AsyncMock]:
        from litellm.proxy._types import UserAPIKeyAuth
        from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
        from litellm.proxy.response_api_endpoints.endpoints import (
            _proxy_general_settings,
            _proxy_llm_router,
            _proxy_managed_files_hook,
            _proxy_response_id_security,
            _proxy_token_counter,
        )
        from litellm.types.utils import TokenCountResponse

        token_counter_mock = (
            counter
            if counter is not None
            else AsyncMock(
                return_value=TokenCountResponse(
                    total_tokens=13,
                    request_model=body.get("model", ""),
                    model_used=body.get("model", ""),
                    tokenizer_type="openai_api",
                )
            )
        )
        app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(
            api_key="sk-test", request_route=path, metadata=dict(key_metadata)
        )
        app.dependency_overrides[_proxy_token_counter] = lambda: token_counter_mock
        app.dependency_overrides[_proxy_llm_router] = lambda: llm_router
        if response_id_security is not None:
            app.dependency_overrides[_proxy_response_id_security] = lambda: response_id_security
        if managed_files is not None:
            app.dependency_overrides[_proxy_managed_files_hook] = lambda: managed_files
        if general_settings is not None:
            app.dependency_overrides[_proxy_general_settings] = lambda: general_settings
        try:
            client = TestClient(app, raise_server_exceptions=raise_server_exceptions)
            response = client.post(path, json=body, headers={"Authorization": "Bearer sk-9876", **headers})
            return response, token_counter_mock
        finally:
            app.dependency_overrides.pop(user_api_key_auth, None)
            app.dependency_overrides.pop(_proxy_token_counter, None)
            app.dependency_overrides.pop(_proxy_llm_router, None)
            app.dependency_overrides.pop(_proxy_response_id_security, None)
            app.dependency_overrides.pop(_proxy_managed_files_hook, None)
            app.dependency_overrides.pop(_proxy_general_settings, None)

    def test_string_input_returns_openai_input_tokens_shape(self):
        response, counter = self._post_input_tokens({"model": "gpt-4o", "input": "Hello, how are you?"})

        assert response.status_code == 200, response.text
        assert response.json() == {"object": "response.input_tokens", "input_tokens": 13}
        counter.assert_awaited_once()
        assert counter.call_args.kwargs["call_endpoint"] is True
        token_request = counter.call_args.kwargs["request"]
        assert token_request.model == "gpt-4o"
        assert token_request.messages == [{"role": "user", "content": "Hello, how are you?"}]

    def test_every_route_alias_is_registered(self):
        for path in ("/v1/responses/input_tokens", "/responses/input_tokens", "/openai/v1/responses/input_tokens"):
            response, _ = self._post_input_tokens({"model": "gpt-4o", "input": "hi"}, path=path)
            assert response.status_code == 200, f"{path}: {response.status_code} {response.text}"

    def test_input_items_instructions_and_tools_are_forwarded(self):
        tools = [
            {
                "type": "function",
                "name": "get_weather",
                "description": "Get weather for a city",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
            }
        ]
        response, counter = self._post_input_tokens(
            {
                "model": "gpt-4o",
                "input": [{"role": "user", "content": "What is the weather in Paris?"}],
                "instructions": "You are terse.",
                "tools": tools,
            }
        )

        assert response.status_code == 200, response.text
        token_request = counter.call_args.kwargs["request"]
        assert token_request.messages == [
            {"role": "system", "content": "You are terse."},
            {"role": "user", "content": "What is the weather in Paris?"},
        ]
        assert token_request.tools == tools

    def test_item_cache_control_is_left_out_of_the_counted_messages(self):
        response, counter = self._post_input_tokens(
            {
                "model": "anthropic/claude-sonnet-4-6",
                "input": [
                    {"role": "system", "content": "Long handbook", "cache_control": {"type": "ephemeral"}},
                    {
                        "role": "user",
                        "content": "What does a reviewer do first?",
                        "cache_control": {"type": "ephemeral"},
                    },
                ],
            }
        )

        assert response.status_code == 200, response.text
        assert counter.call_args.kwargs["request"].messages == [
            {"role": "system", "content": "Long handbook"},
            {"role": "user", "content": "What does a reviewer do first?"},
        ]

    def test_resent_reasoning_notes_are_not_counted_as_user_turns(self) -> None:
        from litellm.litellm_core_utils.token_counter import TurnFraming

        def note(text: str) -> dict[str, object]:
            return {"type": "reasoning", "id": "rs_1", "summary": [{"type": "summary_text", "text": text}]}

        def reply(text: str) -> dict[str, object]:
            return {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": text}]}

        response, counter = self._post_input_tokens(
            {
                "model": "perplexity/xai/grok-4.3",
                "input": [
                    {"role": "user", "content": "What is the capital of France?"},
                    note("That is Paris."),
                    reply("Paris."),
                    {"role": "user", "content": "And of Spain?"},
                    note("That is Madrid."),
                    reply("Madrid."),
                    {"role": "user", "content": "And of Italy?"},
                ],
            }
        )

        assert response.status_code == 200, response.text
        counted: Final = counter.call_args.kwargs["request"].messages
        assert [(message["role"], message["content"]) for message in counted if message["role"] == "user"] == [
            ("user", "What is the capital of France?"),
            ("user", "And of Spain?"),
            ("user", "And of Italy?"),
        ]
        assert ("assistant", "That is Paris.") in [(message["role"], message["content"]) for message in counted]
        assert TurnFraming(user_turn=19).tokens(counted) == 2 * 19

    def test_a_single_message_object_as_input_is_still_counted(self) -> None:
        response, counter = self._post_input_tokens(
            {"model": "perplexity/xai/grok-4.3", "input": {"role": "user", "content": "hi"}}
        )

        assert response.status_code == 200, response.text
        assert counter.call_args.kwargs["request"].messages == [{"role": "user", "content": "hi"}]

    def test_resent_gemini_web_searches_are_left_out_of_the_counted_messages(self) -> None:
        question: Final = {"role": "user", "content": "Find a fruit tree"}
        follow_up: Final = {"role": "user", "content": "Which one fruits first?"}
        searches: Final = [search.model_dump() for search in gemini_web_search_calls("resp_1", ["persimmon", "fig"])]

        response, counter = self._post_input_tokens({"model": "gpt-4o", "input": [question, *searches, follow_up]})

        assert response.status_code == 200, response.text
        assert counter.call_args.kwargs["request"].messages == [question, follow_up]

    def test_missing_model_returns_openai_400(self):
        response, counter = self._post_input_tokens({"input": "Hello"})

        assert response.status_code == 400, response.text
        assert response.json() == {
            "error": {
                "message": "Missing required parameter: 'model'.",
                "type": "invalid_request_error",
                "param": "model",
                "code": "missing_required_parameter",
            }
        }
        counter.assert_not_awaited()

    def test_missing_input_returns_openai_400(self):
        response, counter = self._post_input_tokens({"model": "gpt-4o"})

        assert response.status_code == 400, response.text
        assert response.json() == {
            "error": {
                "message": "Missing required parameter: 'input'.",
                "type": "invalid_request_error",
                "param": "input",
                "code": "missing_required_parameter",
            }
        }
        counter.assert_not_awaited()

    @pytest.mark.parametrize("empty_input", ["", []])
    def test_empty_input_returns_openai_400(self, empty_input):
        response, counter = self._post_input_tokens({"model": "gpt-4o", "input": empty_input})

        assert response.status_code == 400, response.text
        assert response.json() == {
            "error": {
                "message": """One of "input" or "previous_response_id" or 'prompt' or 'conversation' must be provided.""",
                "type": "invalid_request_error",
                "param": None,
                "code": "missing_required_parameter",
            }
        }
        counter.assert_not_awaited()

    def test_web_search_call_without_id_returns_400_naming_id(self):
        response, counter = self._post_input_tokens(
            {
                "model": "gpt-4o",
                "input": [
                    {
                        "type": "web_search_call",
                        "status": "completed",
                        "action": {"type": "open_page", "url": "https://example.com/"},
                    }
                ],
            }
        )

        assert response.status_code == 400, response.text
        error: Final = response.json()["error"]
        assert (error["type"], error["param"]) == ("invalid_request_error", "input[0].id")
        assert "input[0].id: Field required" in error["message"]
        counter.assert_not_awaited()

    def test_invalid_tools_returns_openai_400(self):
        response, counter = self._post_input_tokens({"model": "gpt-4o", "input": "hi", "tools": "not-a-list"})

        assert response.status_code == 400, response.text
        error = response.json()["error"]
        assert error["type"] == "invalid_request_error"
        assert error["param"] == "tools"
        assert error["message"].startswith("tools: ")
        counter.assert_not_awaited()

    @pytest.mark.parametrize("flag", ("drop_params", "best_effort"))
    def test_invalid_tools_are_dropped_under_drop_params(self, flag: str) -> None:
        response, counter = self._post_input_tokens(
            {"model": "gpt-4o", "input": "hi", "tools": [5, {"type": "web_search"}], flag: True}
        )

        assert response.status_code == 200, response.text
        assert counter.await_args.kwargs["request"].tools == [{"type": "web_search"}]
        assert counter.await_args.kwargs["responses_request"]["tools"] == [{"type": "web_search"}]

    @pytest.mark.parametrize(
        ("tools", "expected"),
        [
            ([5], {}),
            (
                [5, {"type": "web_search"}],
                {"tools": [{"type": "web_search"}], "tool_choice": "required", "parallel_tool_calls": False},
            ),
        ],
    )
    def test_tool_choice_leaves_the_count_with_the_tools_drop_params_drops(
        self, tools: list[object], expected: dict[str, object]
    ) -> None:
        response, counter = self._post_input_tokens(
            {
                "model": "gpt-4o",
                "input": "hi",
                "tools": tools,
                "tool_choice": "required",
                "parallel_tool_calls": False,
                "drop_params": True,
            }
        )

        assert response.status_code == 200, response.text
        sent = counter.await_args.kwargs["responses_request"]
        assert {
            name: sent[name] for name in ("tools", "tool_choice", "parallel_tool_calls") if name in sent
        } == expected

    @pytest.mark.parametrize(
        "key_metadata, kept",
        [({}, False), ({"allow_client_pricing_override": True}, True)],
        ids=["plain_key", "pricing_override_key"],
    )
    def test_client_pricing_fields_reach_the_counter_only_when_inference_keeps_them(
        self, key_metadata: dict[str, object], kept: bool
    ) -> None:
        response, counter = self._post_input_tokens(
            {"model": "gpt-4o", "input": "hi", "base_model": "anthropic.claude-haiku-5-5", "input_cost_per_token": 1.0},
            key_metadata=key_metadata,
        )

        assert response.status_code == 200, response.text
        sent: Final = counter.await_args.kwargs["responses_request"]
        assert ("base_model" in sent, "input_cost_per_token" in sent, sent["input"]) == (kept, kept, "hi")

    def test_previous_response_id_reaches_the_counter_authorized_next_to_the_id_the_client_held(self) -> None:
        from litellm.types.utils import ADDRESSED_RESPONSE_ID_FIELD

        class DecodingSecurity:
            def authorize_response_id(self, response_id: str, user_api_key_dict: object) -> str:
                return {"resp_client_form": "resp_raw"}[response_id]

        response, counter = self._post_input_tokens(
            {"model": "gpt-4o", "input": "hi", "previous_response_id": "resp_client_form"},
            response_id_security=DecodingSecurity(),
        )

        assert response.status_code == 200, response.text
        responses_request: Final = counter.await_args.kwargs["responses_request"]
        assert (responses_request["previous_response_id"], responses_request[ADDRESSED_RESPONSE_ID_FIELD]) == (
            "resp_raw",
            "resp_client_form",
        )

    def test_managed_file_ids_reach_the_counter_with_the_mapping_inference_uses(self) -> None:
        from litellm.integrations.custom_logger import CustomLogger

        mapping: Final = {"litellm-managed-file": {"deployment-a": "file-on-a"}}

        class ManagedFiles(CustomLogger):
            async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
                if call_type == "aresponses":
                    data["model_file_id_mapping"] = mapping
                return None

        response, counter = self._post_input_tokens(
            {
                "model": "gpt-4o",
                "input": [{"role": "user", "content": [{"type": "input_file", "file_id": "litellm-managed-file"}]}],
            },
            managed_files=ManagedFiles(),
        )

        assert response.status_code == 200, response.text
        assert counter.await_args.kwargs["responses_request"]["model_file_id_mapping"] == mapping

    @pytest.mark.parametrize("caller_mapping", [5, "lots", [1], {"file-x": {"deployment-a": 7}}])
    def test_a_caller_sent_model_file_id_mapping_does_not_break_the_count(
        self, monkeypatch: pytest.MonkeyPatch, caller_mapping: object
    ) -> None:
        from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
        from litellm.llms.openai.responses.count_tokens import handler as openai_count_tokens_http
        from litellm.proxy.proxy_server import count_request_tokens

        router: Final = litellm.Router(
            model_list=[
                {
                    "model_name": "gpt-files",
                    "litellm_params": {
                        "model": "openai/gpt-4o-mini",
                        "api_key": "test-key",
                        "api_base": "https://count.test/v1",
                    },
                    "model_info": {"id": "deployment-a"},
                }
            ]
        )
        monkeypatch.setattr(litellm.proxy.proxy_server, "llm_router", router)
        sent: Final[list[object]] = []  # mutable-ok: collects what the mock peer receives

        def count_peer(request: httpx.Request) -> httpx.Response:
            sent.append(json.loads(request.content))
            return httpx.Response(200, json={"object": "response.input_tokens", "input_tokens": 7}, request=request)

        with patch.object(
            openai_count_tokens_http,
            "get_async_httpx_client",
            return_value=AsyncHTTPHandler(transport=httpx.MockTransport(count_peer)),
        ):
            response, _ = self._post_input_tokens(
                {"model": "gpt-files", "input": "hi", "model_file_id_mapping": caller_mapping},
                counter=AsyncMock(side_effect=count_request_tokens),
                llm_router=router,
            )

        assert (response.status_code, response.json().get("input_tokens")) == (200, 7), response.text
        assert sent == [{"model": "gpt-4o-mini", "input": "hi"}]

    @pytest.mark.parametrize(
        "path", ["/v1/responses/input_tokens", "/responses/input_tokens", "/openai/v1/responses/input_tokens"]
    )
    def test_count_logs_one_line_with_the_callers_call_id_model_and_count(
        self,
        monkeypatch: pytest.MonkeyPatch,
        token_count_log_lines: Callable[[], tuple[dict[str, object], ...]],
        path: str,
    ) -> None:
        from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
        from litellm.llms.openai.responses.count_tokens import handler as openai_count_tokens_http
        from litellm.proxy.proxy_server import count_request_tokens

        gpt: Final = {"model": "openai/gpt-4o-mini", "api_key": "test-key", "api_base": "https://count.test/v1"}
        router: Final = litellm.Router(
            model_list=[
                {
                    "model_name": "count-log-gpt",
                    "litellm_params": gpt,
                    "model_info": {"id": "count-log-responses-deployment"},
                }
            ]
        )
        monkeypatch.setattr(litellm.proxy.proxy_server, "llm_router", router)
        monkeypatch.setattr(
            openai_count_tokens_http,
            "get_async_httpx_client",
            lambda *args, **kwargs: AsyncHTTPHandler(
                transport=httpx.MockTransport(
                    lambda request: httpx.Response(
                        200, json={"object": "response.input_tokens", "input_tokens": 7}, request=request
                    )
                )
            ),
        )

        response, _ = self._post_input_tokens(
            {"model": "count-log-gpt", "input": "hi"},
            path=path,
            counter=AsyncMock(side_effect=count_request_tokens),
            llm_router=router,
            headers={"x-litellm-call-id": "count-log-responses"},
        )

        assert (response.status_code, response.json().get("input_tokens")) == (200, 7), response.text
        assert response.headers.get("x-litellm-call-id") == "count-log-responses"
        assert token_count_log_lines() == (
            {
                "litellm_call_id": "count-log-responses",
                "request_model": "count-log-gpt",
                "model_id": "count-log-responses-deployment",
                "model_used": "gpt-4o-mini",
                "input_tokens": 7,
                "count_source": "provider",
                "status_code": 200,
            },
        )

    def test_count_rejected_before_counting_logs_the_400_it_answers(
        self, token_count_log_lines: Callable[[], tuple[dict[str, object], ...]]
    ) -> None:
        response, counter = self._post_input_tokens(
            {"model": "count-log-gpt"}, headers={"x-litellm-call-id": "count-log-no-input"}
        )

        assert response.status_code == 400, response.text
        counter.assert_not_awaited()
        assert token_count_log_lines() == (
            {
                "litellm_call_id": "count-log-no-input",
                "request_model": "count-log-gpt",
                "model_id": None,
                "model_used": None,
                "input_tokens": None,
                "count_source": None,
                "status_code": 400,
            },
        )

    def test_count_rejected_before_counting_answers_the_call_id_its_count_line_names(
        self, token_count_log_lines: Callable[[], tuple[dict[str, object], ...]]
    ) -> None:
        response, _ = self._post_input_tokens({"model": "count-log-gpt"})

        (line,) = token_count_log_lines()
        assert (response.status_code, response.headers.get("x-litellm-call-id")) == (400, line["litellm_call_id"])

    @pytest.mark.parametrize(
        ("raised", "status_code"),
        [
            (
                ProxyException(
                    message="Token counting is disabled", type="token_counting_disabled", param="model", code=503
                ),
                503,
            ),
            (
                ProxyException(
                    message="LiteLLM does not support counting tokens for this model.",
                    type="token_counting_error",
                    param="model",
                    code=400,
                ),
                400,
            ),
        ],
        ids=["proxy-error", "provider-count-error"],
    )
    def test_a_failed_count_answers_the_callers_call_id(self, raised: Exception, status_code: int) -> None:
        response, _ = self._post_input_tokens(
            {"model": "gpt-4o", "input": "hi"},
            counter=AsyncMock(side_effect=raised),
            headers={"x-litellm-call-id": "count-echo-failed"},
        )

        assert (response.status_code, response.headers.get("x-litellm-call-id")) == (
            status_code,
            "count-echo-failed",
        ), response.text

    def test_a_crashed_count_answers_the_gateways_internal_error_with_the_callers_call_id(self) -> None:
        response, _ = self._post_input_tokens(
            {"model": "gpt-4o", "input": "hi"},
            counter=AsyncMock(side_effect=RuntimeError("tokenizer crashed reading /etc/litellm/config.yaml")),
            headers={"x-litellm-call-id": "count-echo-crashed"},
        )

        assert (response.status_code, response.headers.get("x-litellm-call-id")) == (500, "count-echo-crashed")
        assert response.json() == {"error": {"message": "Internal server error", "type": "internal_server_error"}}

    def test_a_crashed_count_reaches_error_tracking_as_the_error_it_raised(self) -> None:
        crash: Final = RuntimeError("tokenizer crashed")

        with pytest.raises(RuntimeError) as raised:
            self._post_input_tokens(
                {"model": "gpt-4o", "input": "hi"},
                counter=AsyncMock(side_effect=crash),
                raise_server_exceptions=True,
            )

        assert raised.value is crash

    def test_a_count_during_a_database_outage_answers_503_with_the_callers_call_id(self) -> None:
        from prisma.errors import ClientNotConnectedError

        response, _ = self._post_input_tokens(
            {"model": "gpt-4o", "input": "hi"},
            counter=AsyncMock(side_effect=ClientNotConnectedError()),
            headers={"x-litellm-call-id": "count-echo-db-down"},
        )

        assert (response.status_code, response.headers.get("x-litellm-call-id")) == (503, "count-echo-db-down")
        assert response.json()["error"]["type"] == "no_db_connection"

    def test_a_managed_file_the_key_cannot_read_answers_403_without_a_count(self) -> None:
        from litellm.integrations.custom_logger import CustomLogger

        denied: Final = "User u1 does not have access to the file litellm-managed-file"

        class ManagedFiles(CustomLogger):
            async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
                raise HTTPException(status_code=403, detail=denied)

        response, counter = self._post_input_tokens(
            {
                "model": "gpt-4o",
                "input": [{"role": "user", "content": [{"type": "input_file", "file_id": "litellm-managed-file"}]}],
            },
            managed_files=ManagedFiles(),
        )

        assert response.status_code == 403, response.text
        assert response.json()["error"]["message"] == denied
        counter.assert_not_awaited()

    def test_a_managed_file_lookup_crash_answers_the_call_id_its_count_line_names(
        self, token_count_log_lines: Callable[[], tuple[dict[str, object], ...]]
    ) -> None:
        from litellm.integrations.custom_logger import CustomLogger

        class ManagedFiles(CustomLogger):
            async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
                raise RuntimeError("managed file table unreadable")

        response, counter = self._post_input_tokens(
            {
                "model": "count-log-gpt",
                "input": [{"role": "user", "content": [{"type": "input_file", "file_id": "litellm-managed-file"}]}],
            },
            managed_files=ManagedFiles(),
        )

        (line,) = token_count_log_lines()
        assert (response.status_code, response.headers.get("x-litellm-call-id")) == (500, line["litellm_call_id"])
        assert line["status_code"] == 500
        counter.assert_not_awaited()

    def test_malformed_tools_follow_the_counted_deployment_even_when_fallbacks_are_configured(self) -> None:
        router: Final = litellm.Router(
            model_list=[
                {
                    "model_name": "gpt-5.2",
                    "litellm_params": {
                        "model": "openai/gpt-5.2",
                        "api_key": "sk-test",
                        "additional_drop_params": ["tools"],
                    },
                },
                {"model_name": "backup", "litellm_params": {"model": "openai/gpt-5.4-mini", "api_key": "sk-test"}},
            ],
            fallbacks=[{"gpt-5.2": ["backup"]}],
        )

        response, counter = self._post_input_tokens({"model": "gpt-5.2", "input": "hi", "tools": 5}, llm_router=router)

        assert response.status_code == 200, response.text
        assert counter.await_args.kwargs["request"].tools is None
        assert "tools" not in counter.await_args.kwargs["responses_request"]

    def test_malformed_tools_for_a_model_outside_the_router_get_a_clean_400(self) -> None:
        router: Final = litellm.Router(
            model_list=[{"model_name": "gpt-5.2", "litellm_params": {"model": "openai/gpt-5.2", "api_key": "sk-test"}}]
        )

        response, counter = self._post_input_tokens(
            {"model": "openai/gpt-5.4-mini", "input": "hi", "tools": 5}, llm_router=router
        )

        assert response.status_code == 400, response.text
        assert response.json()["error"]["param"] == "tools"
        counter.assert_not_awaited()

    def test_provider_error_maps_status_code(self):
        from litellm.proxy._types import ProxyException

        failing_counter = AsyncMock(
            side_effect=ProxyException(
                message="rate limited",
                type="token_counting_error",
                param="model",
                code="429",
            )
        )
        response, _ = self._post_input_tokens({"model": "gpt-4o", "input": "hi"}, counter=failing_counter)

        assert response.status_code == 429, response.text
        assert response.json()["error"]["message"] == "rate limited"

    @pytest.mark.parametrize(
        "provider_body, status_code, expected_error",
        [
            pytest.param(
                {
                    "error": {
                        "message": "Missing required parameter: 'tools[0].name'.",
                        "type": "invalid_request_error",
                        "param": "tools[0].name",
                        "code": "missing_required_parameter",
                    }
                },
                400,
                {
                    "message": "Missing required parameter: 'tools[0].name'.",
                    "type": "invalid_request_error",
                    "param": "tools[0].name",
                    "code": "missing_required_parameter",
                },
                id="openai_error_passes_through",
            ),
            pytest.param(
                {
                    "error": {
                        "message": "Missing required parameter: 'tools[0].name'.",
                        "type": "invalid_request_error",
                        "param": "tools[0].name",
                    }
                },
                400,
                {
                    "message": "Missing required parameter: 'tools[0].name'.",
                    "type": "invalid_request_error",
                    "param": "tools[0].name",
                    "code": None,
                },
                id="openai_error_without_code_keeps_type_and_param",
            ),
            pytest.param(
                {
                    "type": "error",
                    "error": {"type": "invalid_request_error", "message": "tools.0: Input tag 'function' is invalid"},
                    "request_id": "req_vrtx_1",
                },
                400,
                {
                    "message": "tools.0: Input tag 'function' is invalid",
                    "type": "invalid_request_error",
                    "param": None,
                    "code": None,
                },
                id="anthropic_error_message_unwrapped",
            ),
            pytest.param(
                {
                    "type": "error",
                    "error": {"type": "not_found_error", "message": "model: claude-typo"},
                    "request_id": "req_vrtx_2",
                },
                404,
                {"message": "model: claude-typo", "type": "invalid_request_error", "param": None, "code": None},
                id="anthropic_error_type_follows_the_status",
            ),
            pytest.param(
                {"error": {"code": 404, "message": "Publisher model not found.", "status": "NOT_FOUND"}},
                404,
                {"message": "Publisher model not found.", "type": "invalid_request_error", "param": None, "code": None},
                id="google_error_message_unwrapped",
            ),
            pytest.param(
                "litellm.APIError: Google Gen AI Studio API error: 404 - "
                + json.dumps(
                    {"error": {"code": 404, "message": "models/gemini-typo is not found.", "status": "NOT_FOUND"}}
                ),
                404,
                {
                    "message": "models/gemini-typo is not found.",
                    "type": "invalid_request_error",
                    "param": None,
                    "code": None,
                },
                id="prefixed_gemini_error_message_unwrapped",
            ),
            pytest.param(
                "litellm.BadRequestError: AzureException - "
                + json.dumps(
                    {
                        "error": {
                            "message": "Unrecognized request argument supplied: foo",
                            "type": "invalid_request_error",
                            "param": "foo",
                            "code": "unknown_parameter",
                        }
                    }
                ),
                400,
                {
                    "message": "Unrecognized request argument supplied: foo",
                    "type": "invalid_request_error",
                    "param": "foo",
                    "code": "unknown_parameter",
                },
                id="prefixed_openai_error_passes_through",
            ),
            pytest.param(
                {"message": "The provided model doesn't support counting tokens."},
                400,
                {
                    "message": "The provided model doesn't support counting tokens.",
                    "type": "invalid_request_error",
                    "param": None,
                    "code": None,
                },
                id="bedrock_error_message_unwrapped",
            ),
            pytest.param(
                "BedrockException - " + json.dumps({"message": "The provided model doesn't support counting tokens."}),
                400,
                {
                    "message": "The provided model doesn't support counting tokens.",
                    "type": "invalid_request_error",
                    "param": None,
                    "code": None,
                },
                id="prefixed_bedrock_error_message_unwrapped",
            ),
            pytest.param(
                "tool schema {unclosed is invalid",
                400,
                {
                    "message": "tool schema {unclosed is invalid",
                    "type": "invalid_request_error",
                    "param": None,
                    "code": None,
                },
                id="plain_text_with_a_brace_kept_whole",
            ),
            pytest.param(
                "upstream count service unavailable",
                503,
                {
                    "message": "upstream count service unavailable",
                    "type": "internal_server_error",
                    "param": None,
                    "code": None,
                },
                id="plain_text_error",
            ),
        ],
    )
    def test_provider_count_error_answers_in_openai_error_shape(
        self,
        provider_body: str | Mapping[str, object],
        status_code: int,
        expected_error: Mapping[str, str | None],
    ) -> None:
        from litellm.proxy._types import ProxyException

        failing_counter: Final = AsyncMock(
            side_effect=ProxyException(
                message=provider_body if isinstance(provider_body, str) else json.dumps(provider_body),
                type="token_counting_error",
                param="model",
                code=str(status_code),
            )
        )
        response, _ = self._post_input_tokens({"model": "gpt-4o", "input": "hi"}, counter=failing_counter)

        assert response.status_code == status_code, response.text
        assert response.json() == {"error": expected_error}

    def test_non_provider_count_error_keeps_its_own_type(self) -> None:
        from litellm.proxy._types import ProxyException

        failing_counter: Final = AsyncMock(
            side_effect=ProxyException(
                message="Token counting is disabled and no provider API result available",
                type="token_counting_disabled",
                param="model",
                code=503,
            )
        )
        response, _ = self._post_input_tokens({"model": "gpt-4o", "input": "hi"}, counter=failing_counter)

        assert response.status_code == 503, response.text
        assert response.json()["error"]["type"] == "token_counting_disabled"

    def test_provider_count_error_names_the_call_id_when_opted_in(self) -> None:
        from litellm.proxy._types import ProxyException

        failing_counter: Final = AsyncMock(
            side_effect=ProxyException(
                message="LiteLLM does not support counting tokens for Vertex AI model zai-org/glm-5.2-maas.",
                type="token_counting_error",
                param="model",
                code="400",
                headers={"x-litellm-call-id": "call-9564"},
            )
        )
        with patch("litellm.proxy.proxy_server.general_settings", {"include_call_id_in_error_body": True}):
            response, _ = self._post_input_tokens({"model": "gpt-4o", "input": "hi"}, counter=failing_counter)

        assert response.status_code == 400, response.text
        assert response.json() == {
            "error": {
                "message": "LiteLLM does not support counting tokens for Vertex AI model zai-org/glm-5.2-maas.",
                "type": "invalid_request_error",
                "param": None,
                "code": None,
                "litellm_call_id": "call-9564",
            }
        }

    def test_provider_count_error_body_names_the_call_id_its_header_carries_when_opted_in(self) -> None:
        failing_counter: Final = AsyncMock(
            side_effect=ProxyException(
                message="LiteLLM does not support counting tokens for this model.",
                type="token_counting_error",
                param="model",
                code="400",
            )
        )
        with patch("litellm.proxy.proxy_server.general_settings", {"include_call_id_in_error_body": True}):
            response, _ = self._post_input_tokens({"model": "gpt-4o", "input": "hi"}, counter=failing_counter)

        assert response.json()["error"]["litellm_call_id"] == response.headers.get("x-litellm-call-id")

    @pytest.mark.parametrize(
        "body",
        [{"input": "hi"}, {"model": "gpt-4o"}, {"model": "gpt-4o", "input": ""}],
    )
    def test_count_rejection_body_names_the_call_id_its_header_carries_when_opted_in(
        self, body: Mapping[str, object]
    ) -> None:
        response, counter = self._post_input_tokens(
            dict(body), general_settings={"include_call_id_in_error_body": True}
        )

        counter.assert_not_awaited()
        assert response.status_code == 400, response.text
        assert response.json()["error"]["litellm_call_id"] == response.headers.get("x-litellm-call-id")


class TestGuardrailBlockedResponsesShape:
    """A pre_call block raises ModifyResponseException before any provider call.

    The reply must satisfy the Responses API contract the request selected:
    stream=true answers SSE ending in one response.completed whose output[0] is
    a completed assistant message item with output_text content, and a plain
    POST answers JSON with the same item, both with the usage the blocked call
    consumed (zero for pre_call)."""

    def test_non_stream_block_is_a_completed_assistant_message(self):
        response = _post_blocked_responses(None)

        assert response.status_code == 200, response.text
        assert response.headers["content-type"].startswith("application/json")
        body = response.json()
        _assert_blocked_output_item(body["output"][0], BLOCK_MESSAGE)
        assert body["usage"]["total_tokens"] == 0

    def test_stream_block_answers_sse_with_completed_event(self):
        response = _post_blocked_responses(None, payload={"stream": True})

        assert response.status_code == 200, response.text
        assert response.headers["content-type"].startswith("text/event-stream")
        frames = _sse_data_frames(response.text)
        assert "[DONE]" not in frames
        events = [json.loads(frame) for frame in frames]
        types = [event["type"] for event in events]
        assert types[-1] == "response.completed"
        assert [line[7:] for line in response.text.splitlines() if line.startswith("event: ")] == types
        assert "response.created" in types
        completed = [event for event in events if event["type"] == "response.completed"]
        assert len(completed) == 1
        completed_response = completed[0]["response"]
        _assert_blocked_output_item(completed_response["output"][0], BLOCK_MESSAGE)
        assert completed_response["usage"]["total_tokens"] == 0
        delta_text = "".join(event["delta"] for event in events if event["type"] == "response.output_text.delta")
        assert delta_text == BLOCK_MESSAGE

    def test_stream_block_keeps_upstream_usage(self):
        from litellm.types.llms.openai import ResponseAPIUsage, ResponsesAPIResponse

        original = ResponsesAPIResponse(
            id="resp_upstream",
            created_at=1,
            model="gpt-4o-mini",
            object="response",
            output=[],
            status="completed",
            usage=ResponseAPIUsage(input_tokens=14, output_tokens=20, total_tokens=34),
        )

        response = _post_blocked_responses(original, payload={"stream": True})

        assert response.status_code == 200, response.text
        frames = _sse_data_frames(response.text)
        assert "[DONE]" not in frames
        completed = [json.loads(frame) for frame in frames if json.loads(frame)["type"] == "response.completed"]
        usage = completed[0]["response"]["usage"]
        assert usage["input_tokens"] == 14
        assert usage["output_tokens"] == 20
        assert usage["total_tokens"] == 34


def test_responses_routes_document_response_models_in_openapi_schema():
    from typing import cast

    from fastapi import FastAPI

    from litellm.proxy.response_api_endpoints.endpoints import router

    def as_object(value: object) -> dict[str, object]:
        assert isinstance(value, dict)
        return cast(dict[str, object], value)

    openapi_app = FastAPI()
    openapi_app.include_router(router)
    openapi: Final = cast(dict[str, object], openapi_app.openapi())

    def ok_200_properties(path: str, method: str) -> dict[str, object]:
        operation: Final = as_object(as_object(as_object(openapi)["paths"])[path])[method]
        schema: Final = as_object(
            as_object(
                as_object(as_object(as_object(as_object(operation)["responses"])["200"])["content"])["application/json"]
            )["schema"]
        )
        ref: Final = schema["$ref"]
        assert isinstance(ref, str)
        component: Final = ref.rsplit("/", 1)[-1]
        return as_object(
            as_object(as_object(as_object(as_object(openapi)["components"])["schemas"])[component])["properties"]
        )

    assert "output" in ok_200_properties("/v1/responses", "post")
    assert "output" in ok_200_properties("/v1/responses/{response_id}", "get")
    assert "deleted" in ok_200_properties("/v1/responses/{response_id}", "delete")
    assert "data" in ok_200_properties("/v1/responses/{response_id}/input_items", "get")


_COMPACTION_SUMMARY: Final = "The user planned a Tokyo trip."
_NEXT_TURN: Final = {"type": "message", "role": "user", "content": "And Osaka?"}
_COMPACTED_INPUT: Final = [
    {"type": "message", "role": "user", "content": "Plan a Tokyo trip. " * 200},
    {"type": "message", "role": "assistant", "content": "Day one, Asakusa. " * 200},
    {
        "type": "compaction",
        "id": "cmp_1",
        "encrypted_content": json.dumps({"type": "compaction", "content": _COMPACTION_SUMMARY}),
    },
    _NEXT_TURN,
]
_SUMMARY_INPUT: Final = [{"type": "message", "role": "user", "content": _COMPACTION_SUMMARY}, _NEXT_TURN]


def test_input_token_count_reads_a_compaction_item_as_its_summary():
    from litellm.proxy.response_api_endpoints.endpoints import _responses_input_as_token_count_messages

    assert _responses_input_as_token_count_messages(_COMPACTED_INPUT, {}) == (
        _responses_input_as_token_count_messages(_SUMMARY_INPUT, {})
    )


def test_input_token_count_keeps_the_joined_name_of_a_self_named_namespace_member():
    from litellm.proxy.response_api_endpoints.endpoints import _responses_input_as_token_count_messages

    echo: Final = [
        {"role": "user", "content": "Search for the release notes."},
        {"type": "function_call", "name": "search", "namespace": "search", "call_id": "call_1", "arguments": "{}"},
        {"type": "function_call_output", "call_id": "call_1", "output": "found"},
    ]
    namespace_tools: Final = [
        {"type": "namespace", "name": "search", "tools": [{"type": "function", "name": "search"}]}
    ]

    def called_names(tools: object) -> list[str]:
        messages = _responses_input_as_token_count_messages(cast(Any, echo), {"tools": tools})
        return [call["function"]["name"] for message in messages for call in message.get("tool_calls") or []]

    assert called_names(namespace_tools) == ["search__search"]
    assert called_names([{"type": "function", "name": "search", "defer_loading": True}]) == ["search"]


@pytest.mark.parametrize(
    ("fields", "hints"),
    [
        ({"input": "hi", "previous_response_id": 123}, {"input": "hi"}),
        ({"input": "hi", "response": "x"}, {"input": "hi"}),
        ({"input": 5, "previous_response_id": "resp_1"}, {"previous_response_id": "resp_1"}),
    ],
)
def test_a_malformed_routing_hint_keeps_the_first_frame_s_other_hints(
    fields: Mapping[str, object], hints: Mapping[str, object]
) -> None:
    from litellm.proxy.response_api_endpoints.endpoints import _routing_hints_from_first_ws_frame

    frame: Final = json.dumps({"type": "response.create", **fields})

    assert _routing_hints_from_first_ws_frame(frame) == hints


@pytest.mark.parametrize(
    ("fields", "hints"),
    [
        ({"input": "hi", "generate": False}, {"input": "hi", "generate": False}),
        ({"response": {"input": "hi", "generate": False}}, {"input": "hi", "generate": False}),
        ({"input": "hi", "generate": True}, {"input": "hi"}),
        ({"generate": False, "response": {"input": "hi"}}, {"input": "hi"}),
    ],
)
def test_only_a_warmup_first_frame_carries_the_generate_hint(
    fields: Mapping[str, object], hints: Mapping[str, object]
) -> None:
    from litellm.proxy.response_api_endpoints.endpoints import _routing_hints_from_first_ws_frame

    frame: Final = json.dumps({"type": "response.create", **fields})

    assert _routing_hints_from_first_ws_frame(frame) == hints


async def _admits(proxy_logging: ProxyLogging, key: UserAPIKeyAuth, call_type: CallTypesLiteral) -> bool:
    async def admit() -> bool:
        try:
            await proxy_logging.pre_call_hook(user_api_key_dict=key, data={"model": "gpt-4o-mini"}, call_type=call_type)
        except ProxyRateLimitError:
            return False
        return True

    return await asyncio.create_task(admit(), context=contextvars.Context())


class _RefusesWebSocketOpens(CustomLogger):
    def __init__(self, refusal: Exception) -> None:
        super().__init__()
        self.refusal: Final = refusal

    async def async_pre_call_hook(
        self, user_api_key_dict: UserAPIKeyAuth, cache: DualCache, data: dict, call_type: CallTypesLiteral
    ) -> None:
        if call_type == "_aresponses_websocket":
            raise self.refusal


def _legacy_limiter(internal_usage_cache: InternalUsageCache) -> PROXY_MaxParallelRequestsHandler:
    return PROXY_MaxParallelRequestsHandler(
        internal_usage_cache, clock=lambda: datetime.datetime(2026, 1, 31, 12, 0, 30)
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("limiter", [ParallelRequestLimiterHook, _legacy_limiter], ids=["default", "legacy"])
@pytest.mark.parametrize(
    "open_failure",
    [
        litellm.RateLimitError(message="session is over its limit", model="gpt-4o-mini", llm_provider="openai"),
        RuntimeError("a pre-call step after the limiter failed"),
    ],
    ids=["rate_limit", "error"],
)
async def test_a_responses_websocket_refused_after_admission_gives_its_parallel_slot_back(
    monkeypatch: pytest.MonkeyPatch, limiter: Callable[..., CustomLogger], open_failure: Exception
) -> None:
    from litellm.proxy.response_api_endpoints.endpoints import responses_websocket_endpoint

    monkeypatch.setattr(litellm, "callbacks", [])
    monkeypatch.setitem(PROXY_HOOKS, "parallel_request_limiter", limiter)
    monkeypatch.setitem(PROXY_HOOKS, "refuses_after_the_limiter", lambda: _RefusesWebSocketOpens(open_failure))
    proxy_logging: Final = ProxyLogging(user_api_key_cache=DualCache())
    with patch("litellm.proxy.proxy_server.prisma_client", None):
        proxy_logging._add_proxy_hooks(llm_router=None)
    ProxyLogging._callback_capabilities_cache.clear()
    key: Final = UserAPIKeyAuth(api_key="hashed-single-slot-key", max_parallel_requests=1)

    ws: Final = MagicMock()
    ws.headers = {}
    ws.query_params = {}
    ws.scope = {"headers": []}
    ws.url = URL("ws://testserver/v1/responses")
    ws.accept = AsyncMock()
    ws.receive_text = AsyncMock(
        return_value=json.dumps({"type": "response.create", "model": "gpt-4o-mini", "input": []})
    )
    ws.send_text = AsyncMock()
    ws.close = AsyncMock()

    with patch("litellm.proxy.proxy_server.proxy_logging_obj", proxy_logging):
        await asyncio.create_task(
            responses_websocket_endpoint(websocket=ws, model="gpt-4o-mini", user_api_key_dict=key),
            context=contextvars.Context(),
        )

    ws.close.assert_awaited_once()
    assert await _admits(proxy_logging, key, "acompletion"), "the refused socket still holds the key's only slot"
    assert not await _admits(proxy_logging, key, "acompletion"), "the limiter under test must enforce the single slot"
