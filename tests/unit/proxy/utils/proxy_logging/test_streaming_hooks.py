"""Pin ProxyLogging streaming + response-headers helpers.

Covers ``_wrap_streaming_iterator_with_enrichment``,
``async_post_call_streaming_hook``,
``async_post_call_streaming_iterator_hook``, ``_fire_deferred_stream_logging``,
``is_a2a_streaming_response``, ``_init_response_taking_too_long_task``,
``post_call_response_headers_hook``, ``_build_litellm_call_info``.
"""

from __future__ import annotations

import asyncio
import json
import threading
from collections.abc import AsyncGenerator, AsyncIterator, Mapping
from datetime import datetime
from typing import Any, Dict, Final, List
from unittest.mock import AsyncMock, MagicMock

import openai
import pytest
import respx
from fastapi import HTTPException
from httpx import Response

import litellm
from litellm.exceptions import BlockedPiiEntityError, GuardrailRaisedException
from litellm.integrations.custom_guardrail import CustomGuardrail
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.litellm_core_utils.llm_response_utils.convert_dict_to_response import (
    convert_to_streaming_response_async,
)
from litellm.litellm_core_utils.streaming_handler import CustomStreamWrapper
from litellm.llms.anthropic.pass_through.messages.streaming_iterator import (
    BaseAnthropicMessagesStreamingIterator,
)
from litellm.proxy._types import StreamingCallbackError, UserAPIKeyAuth
from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing
from litellm.proxy.hooks.proxy_track_cost_callback import ProxyDBLogger
from litellm.proxy.utils import PrismaClient, ProxyLogging, _failure_fields_to_lift
from litellm.router_utils.add_retry_fallback_headers import prepare_response_for_header_attachment
from litellm.types.guardrails import GuardrailEventHooks
from litellm.types.utils import ModelResponseStream, Usage
from litellm.utils import TextCompletionStreamWrapper


@pytest.fixture(autouse=True)
def _clear_caps_cache():
    ProxyLogging._callback_capabilities_cache.clear()
    yield
    ProxyLogging._callback_capabilities_cache.clear()


# ---------------------------------------------------------------------------
# is_a2a_streaming_response
# ---------------------------------------------------------------------------


def test_is_a2a_streaming_response_truth_matrix(proxy_logging):
    snapshot = {
        "all_three_keys_present": proxy_logging.is_a2a_streaming_response(
            {"jsonrpc": "2.0", "id": "1", "result": {"x": 1}, "extra": "y"}
        ),
        "missing_result": proxy_logging.is_a2a_streaming_response(
            {"jsonrpc": "2.0", "id": "1"}
        ),
        "missing_jsonrpc": proxy_logging.is_a2a_streaming_response(
            {"id": "1", "result": {}}
        ),
        "empty_dict": proxy_logging.is_a2a_streaming_response({}),
    }
    assert snapshot == {
        "all_three_keys_present": True,
        "missing_result": False,
        "missing_jsonrpc": False,
        "empty_dict": False,
    }


def test_is_a2a_streaming_response_invalid_input_raises(proxy_logging):
    with pytest.raises(TypeError):
        proxy_logging.is_a2a_streaming_response(None)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# _build_litellm_call_info
# ---------------------------------------------------------------------------


def test_build_litellm_call_info_pulls_from_hidden_params_and_metadata(proxy_logging):
    response = MagicMock()
    response._hidden_params = {
        "custom_llm_provider": "openai",
        "api_base": "https://api.openai.com",
        "model_id": "model-1",
    }
    info = proxy_logging._build_litellm_call_info(
        data={"metadata": {"model_info": {"name": "gpt-4o-mini"}}},
        response=response,
    )
    assert info == {
        "custom_llm_provider": "openai",
        "model_info": {"name": "gpt-4o-mini"},
        "api_base": "https://api.openai.com",
        "model_id": "model-1",
    }


def test_build_litellm_call_info_fallbacks_to_litellm_metadata(proxy_logging):
    response = MagicMock()
    response._hidden_params = {"custom_llm_provider": "azure"}
    info = proxy_logging._build_litellm_call_info(
        data={"litellm_metadata": {"model_info": {"alias": "azure-gpt"}}},
        response=response,
    )
    snapshot = {
        "custom_llm_provider": info["custom_llm_provider"],
        "model_info": info["model_info"],
        "api_base": info["api_base"],
        "model_id": info["model_id"],
    }
    assert snapshot == {
        "custom_llm_provider": "azure",
        "model_info": {"alias": "azure-gpt"},
        "api_base": None,
        "model_id": None,
    }


def test_build_litellm_call_info_invalid_data_raises(proxy_logging):
    with pytest.raises(AttributeError):
        proxy_logging._build_litellm_call_info(data=None, response=MagicMock())  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# _init_response_taking_too_long_task
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_init_response_taking_too_long_task_runs_when_alerting(proxy_logging):
    proxy_logging.slack_alerting_instance = MagicMock()
    proxy_logging.slack_alerting_instance.alerting = ["slack"]
    captured: Dict[str, Any] = {}

    async def fake_resp_too_long(request_data):
        captured["request_data"] = request_data

    proxy_logging.slack_alerting_instance.response_taking_too_long = fake_resp_too_long
    payload = {"req": "y", "litellm_call_id": "c1", "model": "m"}
    proxy_logging._init_response_taking_too_long_task(data=payload)
    await asyncio.sleep(0)
    snapshot = {
        "received_payload": captured["request_data"],
        "fired_once": len(captured) == 1,
        "alerting_was_truthy": bool(proxy_logging.slack_alerting_instance.alerting),
    }
    assert snapshot == {
        "received_payload": payload,
        "fired_once": True,
        "alerting_was_truthy": True,
    }


@pytest.mark.asyncio
async def test_init_response_taking_too_long_task_no_op_when_alerting_off(proxy_logging):
    proxy_logging.slack_alerting_instance = MagicMock()
    proxy_logging.slack_alerting_instance.alerting = None
    proxy_logging.slack_alerting_instance.response_taking_too_long = AsyncMock()
    proxy_logging._init_response_taking_too_long_task(data=None)
    await asyncio.sleep(0)
    proxy_logging.slack_alerting_instance.response_taking_too_long.assert_not_called()


def test_init_response_taking_too_long_task_no_slack_instance_no_error_raises(proxy_logging):
    proxy_logging.slack_alerting_instance = None
    proxy_logging._init_response_taking_too_long_task(data=None)


# ---------------------------------------------------------------------------
# _wrap_streaming_iterator_with_enrichment
# ---------------------------------------------------------------------------


async def _passthrough_hook(*, response: AsyncIterator[object]) -> AsyncGenerator[object, None]:
    async for chunk in response:
        yield chunk


async def _one_chunk() -> AsyncGenerator[object, None]:
    yield "chunk"


class _AttributeStream:
    _hidden_params = {"model_id": "m-1"}
    model = "gpt-x"

    def __init__(self) -> None:
        self._chunks = ("chunk-1", "chunk-2")
        self._index = 0
        self.closed = False

    def __aiter__(self) -> "_AttributeStream":
        return self

    async def __anext__(self) -> str:
        if self._index >= len(self._chunks):
            raise StopAsyncIteration
        chunk = self._chunks[self._index]
        self._index += 1
        return chunk

    async def aclose(self) -> None:
        self.closed = True


@pytest.mark.asyncio
async def test_wrap_streaming_iterator_with_enrichment_passes_through_chunks(proxy_logging):
    async def gen():
        for ch in ("a", "b", "c"):
            yield ch

    cb = MagicMock(guardrail_name="g", event_hook="pre_call")
    wrapped = proxy_logging._wrap_streaming_iterator_with_enrichment(
        callback=cb, response=gen(), hook=_passthrough_hook, request_data={}
    )
    out = [ch async for ch in wrapped]
    snapshot = {
        "chunks": out,
        "count": len(out),
        "first": out[0],
        "last": out[-1],
    }
    assert snapshot == {
        "chunks": ["a", "b", "c"],
        "count": 3,
        "first": "a",
        "last": "c",
    }


@pytest.mark.asyncio
async def test_wrap_streaming_iterator_with_enrichment_enriches_http_exception_raises(proxy_logging):
    detail = {"error": "blocked"}

    async def boom_hook(*, response: AsyncIterator[object]) -> AsyncGenerator[object, None]:
        if False:
            yield  # pragma: no cover
        raise HTTPException(status_code=400, detail=detail)

    cb = MagicMock(guardrail_name="presidio", event_hook="post_call")
    request_data: dict[str, object] = {}
    wrapped = proxy_logging._wrap_streaming_iterator_with_enrichment(
        callback=cb, response=_one_chunk(), hook=boom_hook, request_data=request_data
    )
    with pytest.raises(HTTPException):
        async for _ in wrapped:
            pass
    assert detail["guardrail_name"] == "presidio"
    assert detail["guardrail_mode"] == "post_call"
    assert request_data["metadata"]["applied_guardrails"] == ["presidio"]


@pytest.mark.asyncio
async def test_wrap_streaming_iterator_leaves_upstream_http_exception_unattributed(proxy_logging):
    detail = {"error": "upstream rejected the stream"}

    async def failing_upstream() -> AsyncGenerator[object, None]:
        if False:
            yield  # pragma: no cover
        raise HTTPException(status_code=502, detail=detail)

    cb = MagicMock(guardrail_name="presidio", event_hook="post_call")
    request_data: dict[str, object] = {}
    wrapped = proxy_logging._wrap_streaming_iterator_with_enrichment(
        callback=cb, response=failing_upstream(), hook=_passthrough_hook, request_data=request_data
    )
    with pytest.raises(HTTPException):
        async for _ in wrapped:
            pass
    assert detail == {"error": "upstream rejected the stream"}
    assert request_data == {}


@pytest.mark.asyncio
async def test_wrap_streaming_iterator_forwards_response_attributes_to_hook(proxy_logging):
    async def prefix_hook(*, response: AsyncIterator[object]) -> AsyncGenerator[object, None]:
        async for chunk in response:
            yield f"{response._hidden_params['model_id']}:{response.model}:{chunk}"

    source = _AttributeStream()
    wrapped = proxy_logging._wrap_streaming_iterator_with_enrichment(
        callback=MagicMock(guardrail_name="g", event_hook="post_call"),
        response=source,
        hook=prefix_hook,
        request_data={},
    )

    assert [chunk async for chunk in wrapped] == [
        "m-1:gpt-x:chunk-1",
        "m-1:gpt-x:chunk-2",
    ]


@pytest.mark.asyncio
async def test_wrap_streaming_iterator_forwards_aclose_to_upstream(proxy_logging):
    async def close_hook(*, response: AsyncIterator[object]) -> AsyncGenerator[object, None]:
        first: Final = await response.__anext__()
        yield first
        await response.aclose()

    source = _AttributeStream()
    request_data: dict[str, object] = {}
    wrapped = proxy_logging._wrap_streaming_iterator_with_enrichment(
        callback=MagicMock(guardrail_name="g", event_hook="post_call"),
        response=source,
        hook=close_hook,
        request_data=request_data,
    )

    assert [chunk async for chunk in wrapped] == ["chunk-1"]
    assert source.closed is True
    assert request_data == {}


@pytest.mark.asyncio
async def test_wrap_streaming_iterator_missing_attribute_still_raises(proxy_logging):
    async def missing_attribute_hook(*, response: AsyncIterator[object]) -> AsyncGenerator[object, None]:
        _missing: Final = response.not_there
        if False:
            yield

    request_data: dict[str, object] = {}
    wrapped = proxy_logging._wrap_streaming_iterator_with_enrichment(
        callback=MagicMock(guardrail_name="hook-bug", event_hook="post_call"),
        response=_one_chunk(),
        hook=missing_attribute_hook,
        request_data=request_data,
    )

    with pytest.raises(AttributeError):
        async for _ in wrapped:
            pass
    assert request_data["metadata"]["applied_guardrails"] == ["hook-bug"]


@pytest.mark.asyncio
async def test_messages_stream_hook_reads_upstream_attributes(proxy_logging, make_user_api_key_auth, monkeypatch):
    class _ModelIdTagger(CustomLogger):
        async def async_post_call_streaming_iterator_hook(
            self, user_api_key_dict: UserAPIKeyAuth, response: AsyncIterator[object], request_data: dict[str, object]
        ) -> AsyncGenerator[object, None]:
            async for chunk in response:
                yield f"{response._hidden_params['model_id']}:{chunk}"

    monkeypatch.setattr(litellm, "callbacks", [_ModelIdTagger()])

    served = [
        chunk
        async for chunk in proxy_logging.async_post_call_streaming_iterator_hook(
            response=_AttributeStream(),
            user_api_key_dict=make_user_api_key_auth(request_route="/v1/messages"),
            request_data={"metadata": {}},
        )
    ]

    assert served == ["m-1:chunk-1", "m-1:chunk-2"]


# ---------------------------------------------------------------------------
# async_post_call_streaming_hook
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_async_post_call_streaming_hook_fast_path_returns_response(proxy_logging, mock_callbacks_disabled, make_user_api_key_auth):
    resp = "chunk-1"
    out = await proxy_logging.async_post_call_streaming_hook(
        data={}, response=resp, user_api_key_dict=make_user_api_key_auth()
    )
    snapshot = {
        "out_is_input": out is resp,
        "out_value": out,
        "type": type(out).__name__,
        "callbacks_empty": len(litellm.callbacks) == 0,
    }
    assert snapshot == {
        "out_is_input": True,
        "out_value": "chunk-1",
        "type": "str",
        "callbacks_empty": True,
    }


@pytest.mark.asyncio
async def test_async_post_call_streaming_hook_invokes_per_chunk_callback(proxy_logging, make_user_api_key_auth, monkeypatch):
    class _Per(CustomLogger):
        async def async_post_call_streaming_hook(self, **kwargs):  # type: ignore[override]
            return "modified-" + str(kwargs.get("response", ""))

    cb = _Per()
    monkeypatch.setattr(litellm, "callbacks", [cb])

    from litellm import ModelResponse

    fake_resp = ModelResponse(
        id="rid",
        choices=[{"index": 0, "delta": {"role": "assistant", "content": "hi"}, "finish_reason": None}],
        created=0,
        model="gpt-4o-mini",
        object="chat.completion.chunk",
    )
    out = await proxy_logging.async_post_call_streaming_hook(
        data={},
        response=fake_resp,
        user_api_key_dict=make_user_api_key_auth(),
    )
    assert isinstance(out, str)
    assert out.startswith("modified-")


@pytest.mark.asyncio
async def test_async_post_call_streaming_hook_callback_error_raises(proxy_logging, make_user_api_key_auth, monkeypatch):
    class _Per(CustomLogger):
        async def async_post_call_streaming_hook(self, **kwargs):  # type: ignore[override]
            raise RuntimeError("hook-fail")

    monkeypatch.setattr(litellm, "callbacks", [_Per()])

    from litellm import ModelResponse

    fake_resp = ModelResponse(
        id="rid",
        choices=[{"index": 0, "delta": {"role": "assistant", "content": "hi"}, "finish_reason": None}],
        created=0,
        model="gpt-4o-mini",
        object="chat.completion.chunk",
    )
    with pytest.raises(RuntimeError):
        await proxy_logging.async_post_call_streaming_hook(
            data={},
            response=fake_resp,
            user_api_key_dict=make_user_api_key_auth(),
        )


# ---------------------------------------------------------------------------
# async_post_call_streaming_iterator_hook
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_async_post_call_streaming_iterator_hook_no_overrides_passes_through(proxy_logging, make_user_api_key_auth, mock_callbacks_disabled):
    async def gen():
        for ch in ("a", "b"):
            yield ch

    chunks = []
    async for ch in proxy_logging.async_post_call_streaming_iterator_hook(
        response=gen(),
        user_api_key_dict=make_user_api_key_auth(),
        request_data={},
    ):
        chunks.append(ch)
    snapshot = {
        "chunks": chunks,
        "count": len(chunks),
        "passthrough_preserved_order": chunks == ["a", "b"],
    }
    assert snapshot == {
        "chunks": ["a", "b"],
        "count": 2,
        "passthrough_preserved_order": True,
    }


@pytest.mark.asyncio
async def test_async_post_call_streaming_iterator_hook_with_override_chains_callback(proxy_logging, make_user_api_key_auth, monkeypatch):
    class _IterOverride(CustomLogger):
        async def async_post_call_streaming_iterator_hook(self, **kwargs):  # type: ignore[override]
            async for ch in kwargs["response"]:
                yield ch + "*"

    monkeypatch.setattr(litellm, "callbacks", [_IterOverride()])

    async def gen():
        for ch in ("a", "b"):
            yield ch

    out: List[str] = []
    async for ch in proxy_logging.async_post_call_streaming_iterator_hook(
        response=gen(),
        user_api_key_dict=make_user_api_key_auth(),
        request_data={},
    ):
        out.append(ch)
    assert out == ["a*", "b*"]


@pytest.mark.asyncio
async def test_async_post_call_streaming_iterator_hook_upstream_error_raises(proxy_logging, make_user_api_key_auth, mock_callbacks_disabled):
    async def gen():
        if False:
            yield  # pragma: no cover
        raise RuntimeError("upstream")

    with pytest.raises(RuntimeError):
        async for _ in proxy_logging.async_post_call_streaming_iterator_hook(
            response=gen(),
            user_api_key_dict=make_user_api_key_auth(),
            request_data={},
        ):
            pass


# ---------------------------------------------------------------------------
# deferred native /v1/messages stream logging (LIT-6409)
# ---------------------------------------------------------------------------


_NATIVE_MESSAGES_STREAM_EVENTS = (
    {"type": "message_start", "message": {"id": "msg_1", "usage": {"input_tokens": 3, "output_tokens": 1}}},
    {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
    {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "hi"}},
    {"type": "message_stop"},
)


def _armed_native_messages_stream(test_name: str, request_data: Dict[str, Any], events: List[Any]):
    """The proxy-side setup for a native /v1/messages stream with post_call
    guardrails active: a real BaseAnthropicMessagesStreamingIterator whose
    logging_obj carries the deferred-dispatch callback the proxy arms in
    common_request_processing. The callback records what the guardrail
    metadata contained at the moment the deferred logging was dispatched."""
    logging_obj = LiteLLMLoggingObj(
        model="bedrock/invoke/anthropic.claude-sonnet-4-20250514-v1:0",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        call_type="anthropic_messages",
        start_time=datetime.now(),
        litellm_call_id=test_name,
        function_id=test_name,
    )

    async def _dispatch_deferred_logging(logging_coroutine):
        events.append(
            (
                "logging_dispatched",
                "post_call_entry_visible",
                bool(request_data.get("metadata", {}).get("standard_logging_guardrail_information")),
            )
        )
        logging_coroutine.close()

    logging_obj._on_deferred_stream_complete = _dispatch_deferred_logging
    request_data["litellm_logging_obj"] = logging_obj

    iterator = BaseAnthropicMessagesStreamingIterator(litellm_logging_obj=logging_obj, request_body={})

    async def _upstream():
        for event in _NATIVE_MESSAGES_STREAM_EVENTS:
            yield event

    return logging_obj, iterator.async_sse_wrapper(_upstream())


@pytest.mark.asyncio
async def test_native_messages_stream_logging_fires_after_guardrail_end_of_stream_scan(
    proxy_logging, make_user_api_key_auth, monkeypatch
):
    """
    Regression test for LIT-6409: on native /v1/messages streams the
    end-of-stream guardrail scan writes its post_call entry AFTER the
    upstream iterator is exhausted, so success logging dispatched at
    upstream exhaustion never sees it. The deferred dispatch must fire
    only after the guardrail chain fully drains.
    """
    events: List[Any] = []
    request_data: Dict[str, Any] = {"metadata": {}}
    _, native_stream = _armed_native_messages_stream(
        "test_native_stream_deferred_ordering", request_data, events
    )

    class _EndOfStreamScanGuardrail(CustomLogger):
        async def async_post_call_streaming_iterator_hook(self, user_api_key_dict, response, request_data):
            async for chunk in response:
                yield chunk
            request_data.setdefault("metadata", {})["standard_logging_guardrail_information"] = [
                {"guardrail_mode": "post_call", "guardrail_status": "success"}
            ]
            events.append("scan_appended")

    monkeypatch.setattr(litellm, "callbacks", [_EndOfStreamScanGuardrail()])

    async for _ in proxy_logging.async_post_call_streaming_iterator_hook(
        response=native_stream,
        user_api_key_dict=make_user_api_key_auth(),
        request_data=request_data,
    ):
        pass
    await asyncio.sleep(0)
    await asyncio.sleep(0)

    assert events == ["scan_appended", ("logging_dispatched", "post_call_entry_visible", True)]


@pytest.mark.asyncio
async def test_native_messages_stream_logging_fires_when_guardrail_blocks_after_stream_end(
    proxy_logging, make_user_api_key_auth, monkeypatch
):
    """
    A guardrail block raised after upstream exhaustion (unified_guardrail
    re-raises HTTPException for blocked content) must still flush the
    parked deferred logging, or the blocked stream loses its spend log.
    """
    events: List[Any] = []
    request_data: Dict[str, Any] = {"metadata": {}}
    logging_obj, native_stream = _armed_native_messages_stream(
        "test_native_stream_deferred_block", request_data, events
    )

    class _BlockingGuardrail(CustomLogger):
        async def async_post_call_streaming_iterator_hook(self, user_api_key_dict, response, request_data):
            async for chunk in response:
                yield chunk
            raise HTTPException(status_code=400, detail={"error": "Violated guardrail policy"})

    monkeypatch.setattr(litellm, "callbacks", [_BlockingGuardrail()])

    with pytest.raises(HTTPException):
        async for _ in proxy_logging.async_post_call_streaming_iterator_hook(
            response=native_stream,
            user_api_key_dict=make_user_api_key_auth(),
            request_data=request_data,
        ):
            pass
    await asyncio.sleep(0)
    await asyncio.sleep(0)

    assert [event[0] for event in events] == ["logging_dispatched"]
    assert logging_obj._deferred_stream_complete_args is None


def _armed_chat_stream(
    test_name: str, request_data: dict[str, object], events: list[str]
) -> tuple[LiteLLMLoggingObj, AsyncIterator[dict[str, object]]]:
    """A /chat/completions stream whose CSW shape parks ``(assembled ModelResponse, cache_hit)``
    at upstream exhaustion, with the deferred dispatch recording into ``events``."""
    logging_obj = LiteLLMLoggingObj(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        call_type="acompletion",
        start_time=datetime.now(),
        litellm_call_id=test_name,
        function_id=test_name,
    )
    logging_obj.optional_params = {}
    logging_obj.litellm_params = {}
    logging_obj.standard_built_in_tools_params = None

    async def _dispatch_deferred_logging(*args: object) -> None:
        events.append("success_dispatched")

    logging_obj._on_deferred_stream_complete = _dispatch_deferred_logging
    request_data["litellm_logging_obj"] = logging_obj

    assembled = litellm.ModelResponse(
        model="gpt-4o-mini",
        choices=[{"index": 0, "message": {"role": "assistant", "content": "BANANA"}}],
        usage=Usage(prompt_tokens=3, completion_tokens=5, total_tokens=8),
    )

    async def _upstream() -> AsyncIterator[dict[str, object]]:
        yield {"id": "c1", "choices": [{"index": 0, "delta": {"content": "BAN"}}]}
        yield {"id": "c1", "choices": [{"index": 0, "delta": {"content": "ANA"}}]}
        logging_obj._deferred_stream_complete_args = (assembled, False)

    return logging_obj, _upstream()


def _raising_at_end_of_stream(error: Exception) -> CustomLogger:
    class _EndOfStreamRaiser(CustomLogger):
        async def async_post_call_streaming_iterator_hook(
            self, user_api_key_dict: UserAPIKeyAuth, response: AsyncIterator[object], request_data: dict[str, object]
        ) -> AsyncGenerator[object, None]:
            async for chunk in response:
                yield chunk
            raise error

    return _EndOfStreamRaiser()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "block",
    [
        GuardrailRaisedException(guardrail_name="g", message="blocked"),
        BlockedPiiEntityError(entity_type="PHONE_NUMBER", guardrail_name="g"),
    ],
    ids=["guardrail_raised", "presidio_blocked_entity"],
)
@pytest.mark.parametrize(
    "route", ["/chat/completions", "/v1/messages"], ids=["chat_completions", "messages_bridged_to_chat"]
)
async def test_chat_stream_guardrail_block_after_stream_end_logs_failure_not_success(
    proxy_logging, make_user_api_key_auth, monkeypatch, block, route
):
    """
    A guardrail that raises ``GuardrailRaisedException`` at end of a
    /chat/completions stream must NOT dispatch the parked success logging:
    the request is logged via the failure path instead, with the consumed
    usage carried over so the failure row bills correctly.
    """
    events: list[str] = []
    request_data: dict[str, object] = {"metadata": {}}
    logging_obj, upstream = _armed_chat_stream("test_chat_stream_guardrail_block", request_data, events)
    failures: Final[list[dict[str, object]]] = []

    class _FailureRecorder(CustomLogger):
        async def async_log_failure_event(self, kwargs, response_obj, start_time, end_time):
            failures.append(kwargs["standard_logging_object"])

    monkeypatch.setattr(litellm, "callbacks", [_raising_at_end_of_stream(block)])
    logging_obj.dynamic_async_failure_callbacks = [_FailureRecorder()]
    proxy_logging.alert_types = []
    user_api_key_dict: Final = make_user_api_key_auth(request_route=route)

    with pytest.raises(type(block)) as raised:
        async for _ in proxy_logging.async_post_call_streaming_iterator_hook(
            response=upstream,
            user_api_key_dict=user_api_key_dict,
            request_data=request_data,
        ):
            pass
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    await proxy_logging.post_call_failure_hook(
        request_data=request_data,
        original_exception=raised.value,
        user_api_key_dict=user_api_key_dict,
        route=route,
    )

    snapshot = {
        "events": events,
        "callback_cleared": logging_obj._on_deferred_stream_complete is None,
        "args_cleared": logging_obj._deferred_stream_complete_args is None,
        "failure_rows_total_tokens": [row["total_tokens"] for row in failures],
        "failure_billed": all(row["response_cost"] > 0 for row in failures),
    }
    assert snapshot == {
        "events": [],
        "callback_cleared": True,
        "args_cleared": True,
        "failure_rows_total_tokens": [8],
        "failure_billed": True,
    }


@pytest.mark.asyncio
async def test_chat_stream_refused_by_presidio_logs_its_failure_masked_by_logging_only_guardrails(
    proxy_logging, make_user_api_key_auth, monkeypatch
):
    events: Final[list[str]] = []
    request_data: Final[dict[str, object]] = {
        "metadata": {},
        "messages": [{"role": "user", "content": "my phone is 555-0100"}],
    }
    logging_obj, upstream = _armed_chat_stream("test_chat_stream_refused_masked", request_data, events)
    logged: Final[list[tuple[object, object]]] = []

    class _MaskingGuardrail(CustomGuardrail):
        async def async_logging_hook(self, kwargs, result, call_type):
            return {**kwargs, "messages": [{**m, "content": "<masked>"} for m in kwargs["messages"]]}, result

    class _FailureRecorder(CustomLogger):
        async def async_log_failure_event(self, kwargs, response_obj, start_time, end_time):
            logged.append((kwargs["messages"], kwargs["standard_logging_object"]["messages"]))

    block: Final = BlockedPiiEntityError(entity_type="PHONE_NUMBER", guardrail_name="pii-output")
    monkeypatch.setattr(litellm, "callbacks", [_raising_at_end_of_stream(block)])
    monkeypatch.setattr(
        litellm,
        "_async_failure_callback",
        [_MaskingGuardrail(guardrail_name="mask-logs", event_hook=GuardrailEventHooks.logging_only, default_on=True)],
    )
    logging_obj.dynamic_async_failure_callbacks = [_FailureRecorder()]
    proxy_logging.alert_types = []
    user_api_key_dict: Final = make_user_api_key_auth(request_route="/chat/completions")

    with pytest.raises(BlockedPiiEntityError) as raised:
        async for _ in proxy_logging.async_post_call_streaming_iterator_hook(
            response=upstream,
            user_api_key_dict=user_api_key_dict,
            request_data=request_data,
        ):
            pass
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    await proxy_logging.post_call_failure_hook(
        request_data=request_data,
        original_exception=raised.value,
        user_api_key_dict=user_api_key_dict,
        route="/chat/completions",
    )

    masked: Final = [{"role": "user", "content": "<masked>"}]
    assert logged == [(masked, masked)]


@pytest.mark.asyncio
async def test_chat_stream_refused_with_message_logging_off_keeps_the_prompt_from_logging_only_guardrails(
    proxy_logging, make_user_api_key_auth, monkeypatch
):
    events: Final[list[str]] = []
    request_data: Final[dict[str, object]] = {
        "metadata": {},
        "messages": [{"role": "user", "content": "my phone is 555-0100"}],
    }
    logging_obj, upstream = _armed_chat_stream("test_chat_stream_refused_redacted", request_data, events)
    seen_by_guardrail: Final[list[object]] = []
    failures: Final[list[object]] = []

    class _RecordingGuardrail(CustomGuardrail):
        async def async_logging_hook(self, kwargs, result, call_type):
            seen_by_guardrail.append(kwargs.get("messages"))
            return kwargs, result

    class _FailureRecorder(CustomLogger):
        async def async_log_failure_event(self, kwargs, response_obj, start_time, end_time):
            failures.append(kwargs["standard_logging_object"]["messages"])

    block: Final = BlockedPiiEntityError(entity_type="PHONE_NUMBER", guardrail_name="pii-output")
    monkeypatch.setattr(litellm, "turn_off_message_logging", True)
    monkeypatch.setattr(litellm, "callbacks", [_raising_at_end_of_stream(block)])
    monkeypatch.setattr(
        litellm,
        "_async_failure_callback",
        [_RecordingGuardrail(guardrail_name="scan-logs", event_hook=GuardrailEventHooks.logging_only, default_on=True)],
    )
    logging_obj.dynamic_async_failure_callbacks = [_FailureRecorder()]
    proxy_logging.alert_types = []
    user_api_key_dict: Final = make_user_api_key_auth(request_route="/chat/completions")

    with pytest.raises(BlockedPiiEntityError) as raised:
        async for _ in proxy_logging.async_post_call_streaming_iterator_hook(
            response=upstream,
            user_api_key_dict=user_api_key_dict,
            request_data=request_data,
        ):
            pass
    await proxy_logging.post_call_failure_hook(
        request_data=request_data,
        original_exception=raised.value,
        user_api_key_dict=user_api_key_dict,
        route="/chat/completions",
    )

    assert ("555-0100" in repr(seen_by_guardrail), len(failures), "555-0100" in repr(failures)) == (False, 1, False)



@pytest.mark.asyncio
async def test_chat_stream_generic_callback_error_after_stream_end_still_flushes_success_logging(
    proxy_logging, make_user_api_key_auth, monkeypatch
):
    """
    ``post_call_failure_hook`` only routes proxy-level errors (HTTPException,
    ProxyException, GuardrailRaisedException, or a BlockedPiiEntityError that refused a stream) through failure
    logging. A
    callback that dies with any other exception after the stream completed
    must keep flushing the parked success dispatch, or the request ends with
    no terminal log at all.
    """
    events: list[str] = []
    request_data: dict[str, object] = {"metadata": {}}
    logging_obj, upstream = _armed_chat_stream("test_chat_stream_generic_callback_error", request_data, events)
    monkeypatch.setattr(litellm, "callbacks", [_raising_at_end_of_stream(RuntimeError("callback crashed"))])

    with pytest.raises(RuntimeError):
        async for _ in proxy_logging.async_post_call_streaming_iterator_hook(
            response=upstream,
            user_api_key_dict=make_user_api_key_auth(),
            request_data=request_data,
        ):
            pass
    await asyncio.sleep(0)
    await asyncio.sleep(0)

    snapshot = {
        "events": events,
        "args_cleared": logging_obj._deferred_stream_complete_args is None,
        "failure_usage_recorded": "combined_usage_object" in logging_obj.model_call_details,
    }
    assert snapshot == {"events": ["success_dispatched"], "args_cleared": True, "failure_usage_recorded": False}


_CUT_MODEL: Final = "gpt-6-luna"
_CUT_PROMPT: Final = "Tell me about the lighthouse keeper"
_CUT_REPLY: Final = "The lighthouse keeper lights the lamp at dusk and keeps it burning until dawn."


async def _mock_provider_stream(endpoint: str) -> tuple[object, LiteLLMLoggingObj]:
    match endpoint:
        case "chat":
            chat: Final = await litellm.acompletion(
                model=_CUT_MODEL,
                messages=[{"role": "user", "content": _CUT_PROMPT}],
                stream=True,
                mock_response=_CUT_REPLY,
            )
            assert isinstance(chat, CustomStreamWrapper)
            return chat, chat.logging_obj
        case _:
            text: Final = await litellm.atext_completion(
                model=_CUT_MODEL, prompt=_CUT_PROMPT, stream=True, mock_response=_CUT_REPLY
            )
            assert isinstance(text, TextCompletionStreamWrapper)
            assert isinstance(text.source_stream, CustomStreamWrapper)
            return prepare_response_for_header_attachment(text), text.source_stream.logging_obj


def _cache_hit_logging_obj() -> LiteLLMLoggingObj:
    return LiteLLMLoggingObj(
        model=_CUT_MODEL,
        messages=[{"role": "user", "content": _CUT_PROMPT}],
        stream=True,
        call_type="acompletion",
        start_time=datetime(2026, 1, 1),
        litellm_call_id="cache-hit",
        function_id="cache-hit",
    )


def _arm_success_dispatch(logging_obj: LiteLLMLoggingObj, events: list[str]) -> None:
    async def _dispatch_success(*args: object) -> None:
        events.append("success_dispatched")

    logging_obj._on_deferred_stream_complete = _dispatch_success


def _guardrail_connection_drop() -> StreamingCallbackError:
    try:
        raise StreamingCallbackError("Cato guardrail connection closed unexpectedly") from ConnectionResetError(
            "websocket closed"
        )
    except StreamingCallbackError as dropped:
        return dropped


class _BlocksOnSecondChunk(CustomLogger):
    def __init__(self, error: Exception) -> None:
        super().__init__()
        self.error: Final = error

    async def async_post_call_streaming_iterator_hook(
        self, user_api_key_dict: UserAPIKeyAuth, response: AsyncIterator[object], request_data: dict[str, object]
    ) -> AsyncGenerator[object, None]:
        yield await anext(response)
        await anext(response)
        raise self.error


async def _raw_provider_stream() -> AsyncGenerator[ModelResponseStream, None]:
    for content in ("The", " keeper"):
        yield ModelResponseStream(id="c1", choices=[{"index": 0, "delta": {"content": content}, "finish_reason": None}])


def _client_stream(shape: str, provider_stream: object) -> object:
    match shape:
        case "raw":
            return _raw_provider_stream()
        case "text_without_provider_stream":
            return TextCompletionStreamWrapper(completion_stream=_raw_provider_stream(), model=_CUT_MODEL)
        case _:
            return provider_stream


async def _drain(
    proxy_logging: ProxyLogging, stream: object, user_api_key_dict: UserAPIKeyAuth, logging_obj: LiteLLMLoggingObj
) -> None:
    async for _ in proxy_logging.async_post_call_streaming_iterator_hook(
        response=stream,
        user_api_key_dict=user_api_key_dict,
        request_data={"metadata": {}, "litellm_logging_obj": logging_obj},
    ):
        pass


@pytest.mark.asyncio
@pytest.mark.parametrize("endpoint", ["chat", "text_completion"])
@pytest.mark.parametrize(
    "error",
    [
        pytest.param(HTTPException(status_code=400, detail="blocked"), id="content_filter_block"),
        pytest.param(BlockedPiiEntityError(entity_type="EMAIL", guardrail_name="pii"), id="pii_block"),
        pytest.param(StreamingCallbackError("blocked by policy"), id="streaming_callback_block"),
        pytest.param(_guardrail_connection_drop(), id="guardrail_connection_drop"),
        pytest.param(
            Exception("Generic Guardrail API failed: 503 Service Unavailable"), id="guardrail_api_error_failing_closed"
        ),
    ],
)
@pytest.mark.parametrize(
    "armed",
    [pytest.param(True, id="success_dispatch_deferred"), pytest.param(False, id="success_dispatch_not_deferred")],
)
async def test_stream_blocked_mid_stream_bills_what_the_provider_already_streamed(
    proxy_logging: ProxyLogging,
    make_user_api_key_auth,
    monkeypatch: pytest.MonkeyPatch,
    endpoint: str,
    error: Exception,
    armed: bool,
) -> None:
    events: Final[list[str]] = []
    stream, logging_obj = await _mock_provider_stream(endpoint)
    if armed:
        _arm_success_dispatch(logging_obj, events)
    monkeypatch.setattr(litellm, "callbacks", [_BlocksOnSecondChunk(error)])

    with pytest.raises(type(error)):
        await _drain(proxy_logging, stream, make_user_api_key_auth(), logging_obj)
    await asyncio.sleep(0)

    usage: Final = logging_obj.model_call_details["combined_usage_object"]
    rates: Final = litellm.model_cost[_CUT_MODEL]
    assert events == []
    assert usage.prompt_tokens > 0
    assert 0 < usage.completion_tokens < litellm.token_counter(model=_CUT_MODEL, text=_CUT_REPLY)
    assert logging_obj.model_call_details["response_cost"] == pytest.approx(
        usage.prompt_tokens * rates["input_cost_per_token"] + usage.completion_tokens * rates["output_cost_per_token"]
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("parked", "error", "shape", "expected_events"),
    [
        pytest.param(None, HTTPException(status_code=400), "raw", [], id="stream_without_recoverable_chunks"),
        pytest.param(
            None, HTTPException(status_code=400), "text_without_provider_stream", [], id="text_without_source"
        ),
        pytest.param(
            (None, False), HTTPException(status_code=400), "chat", ["success_dispatched"], id="stream_completed"
        ),
    ],
)
async def test_stream_error_leaves_failure_usage_unset_unless_the_proxy_cut_a_recoverable_stream(
    proxy_logging: ProxyLogging,
    make_user_api_key_auth,
    monkeypatch: pytest.MonkeyPatch,
    parked: tuple[None, bool] | None,
    error: Exception,
    shape: str,
    expected_events: list[str],
) -> None:
    events: Final[list[str]] = []
    stream, logging_obj = await _mock_provider_stream("chat")
    _arm_success_dispatch(logging_obj, events)
    logging_obj._deferred_stream_complete_args = parked
    monkeypatch.setattr(litellm, "callbacks", [_BlocksOnSecondChunk(error)])

    with pytest.raises(type(error)):
        await _drain(proxy_logging, _client_stream(shape, stream), make_user_api_key_auth(), logging_obj)
    await asyncio.sleep(0)

    assert (events, "combined_usage_object" in logging_obj.model_call_details) == (expected_events, False)


@pytest.mark.asyncio
@pytest.mark.parametrize("cached", [True, False])
async def test_stream_blocked_mid_stream_bills_a_cache_hit_nothing_and_marks_it_cached(
    proxy_logging: ProxyLogging, make_user_api_key_auth, monkeypatch: pytest.MonkeyPatch, cached: bool
) -> None:
    events: Final[list[str]] = []
    provider_stream, provider_logging_obj = await _mock_provider_stream("chat")
    logging_obj: Final = _cache_hit_logging_obj() if cached else provider_logging_obj
    stream: Final = (
        CustomStreamWrapper(
            completion_stream=_raw_provider_stream(),
            model=_CUT_MODEL,
            custom_llm_provider="cached_response",
            logging_obj=logging_obj,
        )
        if cached
        else provider_stream
    )
    _arm_success_dispatch(logging_obj, events)
    monkeypatch.setattr(litellm, "callbacks", [_BlocksOnSecondChunk(HTTPException(status_code=400, detail="blocked"))])

    with pytest.raises(HTTPException):
        await _drain(proxy_logging, stream, make_user_api_key_auth(), logging_obj)

    details: Final = logging_obj.model_call_details
    assert details["combined_usage_object"].completion_tokens > 0
    assert (details["response_cost"] > 0, details.get("cache_hit") is True) == (not cached, cached)


class _BlocksAtTheFinishFrame(CustomLogger):
    async def async_post_call_streaming_iterator_hook(
        self,
        user_api_key_dict: UserAPIKeyAuth,
        response: AsyncIterator[ModelResponseStream],
        request_data: dict[str, object],
    ) -> AsyncGenerator[ModelResponseStream, None]:
        async for chunk in response:
            if chunk.choices and chunk.choices[0].finish_reason is not None:
                raise HTTPException(status_code=400, detail="blocked")
            yield chunk


@pytest.mark.asyncio
async def test_cache_hit_blocked_at_its_finish_frame_counts_the_streamed_text_and_not_the_cached_usage(
    proxy_logging: ProxyLogging, make_user_api_key_auth, monkeypatch: pytest.MonkeyPatch
) -> None:
    events: Final[list[str]] = []
    logging_obj: Final = _cache_hit_logging_obj()
    replay: Final = CustomStreamWrapper(
        completion_stream=convert_to_streaming_response_async(
            {
                "id": "chatcmpl-cached",
                "created": 1,
                "model": _CUT_MODEL,
                "choices": [
                    {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": _CUT_REPLY}}
                ],
                "usage": {"prompt_tokens": 44, "completion_tokens": 696, "total_tokens": 740},
            }
        ),
        model=_CUT_MODEL,
        custom_llm_provider="cached_response",
        logging_obj=logging_obj,
    )
    _arm_success_dispatch(logging_obj, events)
    monkeypatch.setattr(litellm, "callbacks", [_BlocksAtTheFinishFrame()])

    with pytest.raises(HTTPException):
        await _drain(proxy_logging, replay, make_user_api_key_auth(), logging_obj)

    details: Final = logging_obj.model_call_details
    usage: Final = details["combined_usage_object"]
    assert (usage.prompt_tokens, usage.completion_tokens) == (
        litellm.token_counter(model=_CUT_MODEL, messages=[{"role": "user", "content": _CUT_PROMPT}]),
        litellm.token_counter(model=_CUT_MODEL, text=_CUT_REPLY, count_response_tokens=True),
    )
    assert (details["response_cost"], details.get("cache_hit"), events) == (0.0, True, [])


class _RecordsWhileTheLoopRuns:
    def __init__(self, loop: asyncio.AbstractEventLoop) -> None:
        self.loop: Final = loop
        self.saw_the_loop_run: bool | None = None

    def __aiter__(self) -> AsyncIterator[ModelResponseStream]:
        return _raw_provider_stream()

    @property
    def has_streamed_usage_to_record(self) -> bool:
        return True

    def record_streamed_usage_for_failure(self) -> bool:
        loop_ran: Final = threading.Event()
        self.loop.call_soon_threadsafe(loop_ran.set)
        self.saw_the_loop_run = loop_ran.wait(timeout=5)
        return True


@pytest.mark.asyncio
async def test_billing_a_blocked_stream_leaves_the_event_loop_serving_other_requests(
    proxy_logging: ProxyLogging, monkeypatch: pytest.MonkeyPatch
) -> None:
    events: Final[list[str]] = []
    _, logging_obj = await _mock_provider_stream("chat")
    _arm_success_dispatch(logging_obj, events)
    stream: Final = _RecordsWhileTheLoopRuns(asyncio.get_running_loop())
    monkeypatch.setattr(litellm, "callbacks", [_BlocksOnSecondChunk(HTTPException(status_code=400, detail="blocked"))])

    with pytest.raises(HTTPException):
        await _drain(proxy_logging, stream, UserAPIKeyAuth(api_key="sk-test-1234"), logging_obj)

    assert (stream.saw_the_loop_run, events) == (True, [])


_FALLBACK_MODEL: Final = "gpt-6-sol"
_FALLBACK_TEXT_MODEL: Final = "gpt-3.5-turbo-instruct"


def _chat_sse(model: str, *deltas: Mapping[str, str], error: Mapping[str, str] | None = None) -> str:
    chunks: Final = tuple(
        json.dumps(
            {
                "id": f"chatcmpl-{model}",
                "object": "chat.completion.chunk",
                "created": 1677652288,
                "model": model,
                "choices": [{"index": 0, "delta": dict(delta), "finish_reason": None}],
            }
        )
        for delta in deltas
    )
    ending: Final = "data: [DONE]\n\n" if error is None else f"data: {json.dumps({'error': dict(error)})}\n\n"
    return "".join(f"data: {chunk}\n\n" for chunk in chunks) + ending


def _text_sse(model: str, *texts: str) -> str:
    chunks: Final = tuple(
        json.dumps(
            {
                "id": f"cmpl-{model}",
                "object": "text_completion",
                "created": 1677652288,
                "model": model,
                "choices": [{"index": 0, "text": text, "logprobs": None, "finish_reason": None}],
            }
        )
        for text in texts
    )
    return "".join(f"data: {chunk}\n\n" for chunk in chunks) + "data: [DONE]\n\n"


def _provider_streams(api_base: str, body: str, path: str = "chat/completions") -> respx.Route:
    return respx.post(f"{api_base}/{path}").mock(
        return_value=Response(200, text=body, headers={"content-type": "text/event-stream"})
    )


def _request_logging_obj() -> LiteLLMLoggingObj:
    return LiteLLMLoggingObj(
        model="a",
        messages=[{"role": "user", "content": _CUT_PROMPT}],
        stream=True,
        call_type="acompletion",
        start_time=datetime(2026, 1, 1),
        litellm_call_id="fallback-cut",
        function_id="fallback-cut",
    )


@pytest.mark.asyncio
@respx.mock
@pytest.mark.parametrize(
    ("fallback_provider", "fallback_model", "fallback_path", "fallback_body"),
    [
        (
            "openai",
            _FALLBACK_MODEL,
            "chat/completions",
            _chat_sse(_FALLBACK_MODEL, {"role": "assistant", "content": _CUT_REPLY}, {"content": "!"}),
        ),
        (
            "text-completion-openai",
            _FALLBACK_TEXT_MODEL,
            "completions",
            _text_sse(_FALLBACK_TEXT_MODEL, _CUT_REPLY, "!"),
        ),
    ],
    ids=["chat_model", "text_completion_model"],
)
async def test_stream_blocked_after_a_mid_stream_fallback_bills_the_fallbacks_tokens_at_its_price(
    proxy_logging: ProxyLogging,
    make_user_api_key_auth,
    monkeypatch: pytest.MonkeyPatch,
    fallback_provider: str,
    fallback_model: str,
    fallback_path: str,
    fallback_body: str,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    events: Final[list[str]] = []
    primary: Final = _provider_streams(
        "https://primary.test/v1",
        _chat_sse(_CUT_MODEL, {"role": "assistant", "content": ""}, error={"message": "overloaded", "type": "server_error"}),
    )
    fallback: Final = _provider_streams("https://fallback.test/v1", fallback_body, fallback_path)
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "a",
                "litellm_params": {
                    "model": f"openai/{_CUT_MODEL}",
                    "api_key": "<API_KEY>",
                    "api_base": "https://primary.test/v1",
                },
            },
            {
                "model_name": "b",
                "litellm_params": {
                    "model": f"{fallback_provider}/{fallback_model}",
                    "api_key": "<API_KEY>",
                    "api_base": "https://fallback.test/v1",
                },
            },
        ],
        fallbacks=[{"a": ["b"]}],
        num_retries=0,
    )
    request_logging_obj: Final = _request_logging_obj()
    stream: Final = await router.acompletion(
        model="a",
        messages=[{"role": "user", "content": _CUT_PROMPT}],
        stream=True,
        litellm_logging_obj=request_logging_obj,
    )
    _arm_success_dispatch(request_logging_obj, events)
    monkeypatch.setattr(litellm, "callbacks", [_BlocksOnSecondChunk(HTTPException(status_code=400, detail="blocked"))])

    with pytest.raises(HTTPException):
        await _drain(proxy_logging, stream, make_user_api_key_auth(), request_logging_obj)

    failure_row: Final = _failure_fields_to_lift({"litellm_logging_obj": request_logging_obj})
    usage: Final = failure_row["combined_usage_object"]
    rates: Final = litellm.model_cost[fallback_model]
    assert ((primary.called, fallback.called), events) == ((True, True), [])
    assert usage.completion_tokens == litellm.token_counter(model=fallback_model, text=_CUT_REPLY)
    assert failure_row["response_cost"] == pytest.approx(
        usage.prompt_tokens * rates["input_cost_per_token"] + usage.completion_tokens * rates["output_cost_per_token"]
    )
    await stream.aclose()


class _RewrapsProviderStreamFailures(CustomLogger):
    def __init__(self, error_type: type[Exception]) -> None:
        super().__init__()
        self.error_type: Final = error_type

    async def async_post_call_streaming_iterator_hook(
        self, user_api_key_dict: UserAPIKeyAuth, response: AsyncIterator[object], request_data: dict[str, object]
    ) -> AsyncGenerator[object, None]:
        try:
            async for chunk in response:
                yield chunk
        except Exception as provider_failure:
            raise self.error_type("guardrail upstream stream failed") from provider_failure


def _router_with_fallback() -> litellm.Router:
    return litellm.Router(
        model_list=[
            {
                "model_name": "a",
                "litellm_params": {
                    "model": f"openai/{_CUT_MODEL}",
                    "api_key": "<API_KEY>",
                    "api_base": "https://primary.test/v1",
                },
            },
            {
                "model_name": "b",
                "litellm_params": {
                    "model": f"openai/{_FALLBACK_MODEL}",
                    "api_key": "<API_KEY>",
                    "api_base": "https://fallback.test/v1",
                    "max_retries": 0,
                },
            },
        ],
        fallbacks=[{"a": ["b"]}],
        num_retries=0,
    )


def _primary_stream_cut_by_its_provider(shape: str) -> str:
    match shape:
        case "fallback_failed_to_open":
            return _chat_sse(
                _CUT_MODEL,
                {"role": "assistant", "content": ""},
                error={"message": "rate limited", "type": "rate_limit_exceeded"},
            )
        case _:
            return _chat_sse(
                _CUT_MODEL,
                {"role": "assistant", "content": "The lighthouse"},
                {"content": " keeper"},
                error={"message": "overloaded", "type": "server_error"},
            )


async def _stream_cut_by_its_provider(shape: str, logging_obj: LiteLLMLoggingObj) -> object:
    messages: Final = [{"role": "user", "content": _CUT_PROMPT}]
    match shape:
        case "cut_without_a_router":
            return await litellm.acompletion(
                model=f"openai/{_CUT_MODEL}",
                api_key="<API_KEY>",
                api_base="https://primary.test/v1",
                messages=messages,
                stream=True,
                litellm_logging_obj=logging_obj,
            )
        case _:
            return await _router_with_fallback().acompletion(
                model="a", messages=messages, stream=True, litellm_logging_obj=logging_obj
            )


def _spend_log_database(monkeypatch: pytest.MonkeyPatch, proxy_logging: ProxyLogging) -> PrismaClient:
    database: Final = PrismaClient(database_url="postgresql://unused", proxy_logging_obj=proxy_logging)
    monkeypatch.setattr(database, "spend_log_transactions", [])
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", database)
    return database


async def _failure_spend_rows(
    proxy_logging: ProxyLogging,
    user_api_key_dict: UserAPIKeyAuth,
    monkeypatch: pytest.MonkeyPatch,
    shape: str,
    guardrails: tuple[CustomLogger, ...],
    raises: type[Exception],
) -> tuple[type[BaseException], list[tuple[float, int]]]:
    with respx.mock:
        _provider_streams("https://primary.test/v1", _primary_stream_cut_by_its_provider(shape))
        respx.post("https://fallback.test/v1/chat/completions").mock(
            return_value=Response(429, json={"error": {"message": "rate limited", "type": "rate_limit_exceeded"}})
        )
        logging_obj: Final = _request_logging_obj()
        stream: Final = await _stream_cut_by_its_provider(shape, logging_obj)
        _arm_success_dispatch(logging_obj, [])
        database: Final = _spend_log_database(monkeypatch, proxy_logging)
        monkeypatch.setattr(
            litellm,
            "callbacks",
            [*guardrails, ProxyDBLogger(spend_writer=lambda: proxy_logging.db_spend_update_writer)],
        )
        request_data: Final[dict[str, object]] = {
            "model": "a",
            "messages": [{"role": "user", "content": _CUT_PROMPT}],
            "stream": True,
            "metadata": {},
            "litellm_logging_obj": logging_obj,
        }

        with pytest.raises(raises) as raised:
            async for _ in proxy_logging.async_post_call_streaming_iterator_hook(
                response=stream, user_api_key_dict=user_api_key_dict, request_data=request_data
            ):
                pass
        await proxy_logging.post_call_failure_hook(
            request_data=request_data, original_exception=raised.value, user_api_key_dict=user_api_key_dict
        )

    return raised.type, [(row["spend"], row["total_tokens"]) for row in database.spend_log_transactions]


@pytest.mark.asyncio
@pytest.mark.parametrize("rewrapped_as", [StreamingCallbackError, Exception])
@pytest.mark.parametrize("shape", ["cut_after_content", "fallback_failed_to_open", "cut_without_a_router"])
async def test_provider_stream_failure_a_guardrail_rewraps_is_billed_once(
    proxy_logging: ProxyLogging,
    make_user_api_key_auth,
    monkeypatch: pytest.MonkeyPatch,
    shape: str,
    rewrapped_as: type[Exception],
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    user_api_key_dict: Final = make_user_api_key_auth(request_route="/v1/chat/completions")

    _, unwrapped_rows = await _failure_spend_rows(
        proxy_logging, user_api_key_dict, monkeypatch, shape, (), openai.APIError
    )
    wrapped_error, wrapped_rows = await _failure_spend_rows(
        proxy_logging,
        user_api_key_dict,
        monkeypatch,
        shape,
        (_RewrapsProviderStreamFailures(rewrapped_as),),
        rewrapped_as,
    )

    assert (len(unwrapped_rows), unwrapped_rows[0][0] > 0) == (1, True)
    assert (wrapped_error, wrapped_rows) == (rewrapped_as, unwrapped_rows)


_COMPLETIONS_API_BASE: Final = "https://completions.test/v1"
_COMPLETIONS_REPLY: Final = ("The lighthouse", " keeper lights", " the lamp at dusk")
_TEXT_COMPLETION_MODEL: Final = "gpt-3.5-turbo-instruct"
_COMPLETIONS_DEPLOYMENTS: Final = (
    pytest.param(f"openai/{_CUT_MODEL}", _CUT_MODEL, id="chat_model"),
    pytest.param(f"text-completion-openai/{_TEXT_COMPLETION_MODEL}", _TEXT_COMPLETION_MODEL, id="text_completion_model"),
)
_COMPLETIONS_REFUSALS: Final = (
    pytest.param(StreamingCallbackError("Blocked by streaming guardrail: pomegranate"), id="streaming_callback"),
    pytest.param(HTTPException(status_code=400, detail="blocked"), id="content_filter"),
)
_SpendRow = tuple[float, int, int]


def _text_completion_sse(model: str, *texts: str) -> str:
    chunks: Final = tuple(
        json.dumps(
            {
                "id": f"cmpl-{model}",
                "object": "text_completion",
                "created": 1677652288,
                "model": model,
                "choices": [{"index": 0, "text": text, "logprobs": None, "finish_reason": None}],
            }
        )
        for text in texts
    )
    return "".join(f"data: {chunk}\n\n" for chunk in chunks) + "data: [DONE]\n\n"


def _sse_response(body: str) -> Response:
    return Response(200, text=body, headers={"content-type": "text/event-stream"})


def _completions_router() -> litellm.Router:
    return litellm.Router(
        model_list=[
            {
                "model_name": deployment.values[0],
                "litellm_params": {
                    "model": deployment.values[0],
                    "api_key": "<API_KEY>",
                    "api_base": _COMPLETIONS_API_BASE,
                },
            }
            for deployment in _COMPLETIONS_DEPLOYMENTS
        ],
        num_retries=0,
    )


class _RecordsSuccessSpend(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.rows: Final[list[_SpendRow]] = []

    async def async_log_success_event(
        self, kwargs: dict[str, Any], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        logged: Final = kwargs["standard_logging_object"]
        self.rows.append((logged["response_cost"], logged["prompt_tokens"], logged["completion_tokens"]))


async def _completions_stream_spend(
    proxy_logging: ProxyLogging,
    user_api_key_dict: UserAPIKeyAuth,
    monkeypatch: pytest.MonkeyPatch,
    deployment: str,
    guardrail: CustomLogger,
) -> tuple[list[_SpendRow], list[_SpendRow]]:
    """Stream /v1/completions the way the proxy does with a post_call guardrail active, returning the success and
    failure spend rows it writes."""
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    success: Final = _RecordsSuccessSpend()
    database: Final = _spend_log_database(monkeypatch, proxy_logging)
    monkeypatch.setattr(
        litellm, "callbacks", [guardrail, ProxyDBLogger(spend_writer=lambda: proxy_logging.db_spend_update_writer)]
    )
    monkeypatch.setattr(litellm, "_async_success_callback", [success])
    logging_obj: Final = LiteLLMLoggingObj(
        model=deployment,
        messages=[{"role": "user", "content": _CUT_PROMPT}],
        stream=True,
        call_type="atext_completion",
        start_time=datetime(2026, 1, 1),
        litellm_call_id="completions-stream",
        function_id="completions-stream",
    )
    request_data: Final[dict[str, object]] = {
        "model": deployment,
        "prompt": _CUT_PROMPT,
        "stream": True,
        "metadata": {},
        "litellm_logging_obj": logging_obj,
    }
    tasks_before: Final = asyncio.all_tasks()
    with respx.mock:
        respx.post(f"{_COMPLETIONS_API_BASE}/chat/completions").mock(
            return_value=_sse_response(_chat_sse(_CUT_MODEL, *({"content": text} for text in _COMPLETIONS_REPLY)))
        )
        respx.post(f"{_COMPLETIONS_API_BASE}/completions").mock(
            return_value=_sse_response(_text_completion_sse(_TEXT_COMPLETION_MODEL, *_COMPLETIONS_REPLY))
        )
        stream: Final = await _completions_router().atext_completion(
            model=deployment, prompt=_CUT_PROMPT, stream=True, litellm_logging_obj=logging_obj
        )
        ProxyBaseLLMRequestProcessing(data=request_data)._arm_deferred_stream_dispatch(
            response=stream, route_type="atext_completion", user_api_key_dict=user_api_key_dict, logging_obj=logging_obj
        )
        try:
            async for _ in proxy_logging.async_post_call_streaming_iterator_hook(
                response=stream, user_api_key_dict=user_api_key_dict, request_data=request_data
            ):
                pass
        except (StreamingCallbackError, HTTPException) as refusal:
            await proxy_logging.post_call_failure_hook(
                request_data=request_data, original_exception=refusal, user_api_key_dict=user_api_key_dict
            )
    await asyncio.gather(*(asyncio.all_tasks() - tasks_before - {asyncio.current_task()}))

    return success.rows, [
        (row["spend"], row["prompt_tokens"], row["completion_tokens"]) for row in database.spend_log_transactions
    ]


def _full_reply_tokens(model: str) -> int:
    return litellm.token_counter(model=model, text="".join(_COMPLETIONS_REPLY))


def _priced(row: _SpendRow, model: str) -> float:
    rates: Final = litellm.model_cost[model]
    _, prompt_tokens, completion_tokens = row
    return prompt_tokens * rates["input_cost_per_token"] + completion_tokens * rates["output_cost_per_token"]


@pytest.mark.asyncio
@pytest.mark.parametrize(("deployment", "model"), _COMPLETIONS_DEPLOYMENTS)
@pytest.mark.parametrize("refusal", _COMPLETIONS_REFUSALS)
async def test_completions_stream_a_guardrail_refuses_mid_stream_bills_the_streamed_tokens_on_its_failure_row(
    proxy_logging: ProxyLogging,
    make_user_api_key_auth,
    monkeypatch: pytest.MonkeyPatch,
    deployment: str,
    model: str,
    refusal: Exception,
) -> None:
    success_rows, failure_rows = await _completions_stream_spend(
        proxy_logging,
        make_user_api_key_auth(request_route="/v1/completions"),
        monkeypatch,
        deployment,
        _BlocksOnSecondChunk(refusal),
    )

    assert (success_rows, len(failure_rows)) == ([], 1)
    cost, prompt_tokens, completion_tokens = failure_rows[0]
    assert prompt_tokens > 0
    assert 0 < completion_tokens < _full_reply_tokens(model)
    assert cost == pytest.approx(_priced(failure_rows[0], model))


@pytest.mark.asyncio
@pytest.mark.parametrize(("deployment", "model"), _COMPLETIONS_DEPLOYMENTS)
async def test_clean_completions_stream_under_a_post_call_guardrail_logs_one_success_row_with_its_full_usage(
    proxy_logging: ProxyLogging, make_user_api_key_auth, monkeypatch: pytest.MonkeyPatch, deployment: str, model: str
) -> None:
    success_rows, failure_rows = await _completions_stream_spend(
        proxy_logging, make_user_api_key_auth(request_route="/v1/completions"), monkeypatch, deployment, _StreamPasser()
    )

    assert (len(success_rows), failure_rows) == (1, [])
    cost, prompt_tokens, completion_tokens = success_rows[0]
    assert (prompt_tokens > 0, completion_tokens) == (True, _full_reply_tokens(model))
    assert cost == pytest.approx(_priced(success_rows[0], model))


@pytest.mark.asyncio
@pytest.mark.parametrize(("deployment", "model"), _COMPLETIONS_DEPLOYMENTS)
@pytest.mark.parametrize("refusal", _COMPLETIONS_REFUSALS)
async def test_completions_stream_refused_after_the_provider_finished_is_charged_once(
    proxy_logging: ProxyLogging,
    make_user_api_key_auth,
    monkeypatch: pytest.MonkeyPatch,
    deployment: str,
    model: str,
    refusal: Exception,
) -> None:
    success_rows, failure_rows = await _completions_stream_spend(
        proxy_logging,
        make_user_api_key_auth(request_route="/v1/completions"),
        monkeypatch,
        deployment,
        _raising_at_end_of_stream(refusal),
    )

    charged: Final = [row for row in (*success_rows, *failure_rows) if row[0] > 0]
    assert [completion_tokens for _, _, completion_tokens in charged] == [_full_reply_tokens(model)]
    assert charged[0][0] == pytest.approx(_priced(charged[0], model))


# ---------------------------------------------------------------------------
# _fire_deferred_stream_logging
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_fire_deferred_stream_logging_fires_callback():
    logging_obj = MagicMock()
    captured: Dict[str, Any] = {}

    async def deferred(arg):
        captured["arg"] = arg

    logging_obj._on_deferred_stream_complete = deferred
    logging_obj._deferred_stream_complete_args = ("payload",)

    ProxyLogging._fire_deferred_stream_logging(request_data={"litellm_logging_obj": logging_obj})
    await asyncio.sleep(0)
    snapshot = {
        "arg": captured["arg"],
        "callback_cleared": logging_obj._on_deferred_stream_complete is None,
        "args_cleared": logging_obj._deferred_stream_complete_args is None,
    }
    assert snapshot == {"arg": "payload", "callback_cleared": True, "args_cleared": True}


def test_fire_deferred_stream_logging_no_logging_obj_no_error():
    ProxyLogging._fire_deferred_stream_logging(request_data={})


def test_fire_deferred_stream_logging_missing_obj_raises_on_invalid_dict():
    with pytest.raises(AttributeError):
        ProxyLogging._fire_deferred_stream_logging(request_data=None)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# post_call_response_headers_hook
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_post_call_response_headers_hook_returns_empty_when_no_callbacks(
    proxy_logging, mock_callbacks_disabled, make_user_api_key_auth
):
    out = await proxy_logging.post_call_response_headers_hook(
        data={}, user_api_key_dict=make_user_api_key_auth(), response=MagicMock(_hidden_params={})
    )
    assert out == {}


@pytest.mark.asyncio
async def test_post_call_response_headers_hook_merges_callback_headers(proxy_logging, make_user_api_key_auth, monkeypatch):
    class _Cb(CustomLogger):
        async def async_post_call_response_headers_hook(self, **kwargs):  # type: ignore[override]
            return {"X-One": "1", "X-Two": "2", "X-Common": "first"}

    class _Cb2(CustomLogger):
        async def async_post_call_response_headers_hook(self, **kwargs):  # type: ignore[override]
            return {"X-Common": "second", "X-Three": "3"}

    monkeypatch.setattr(litellm, "callbacks", [_Cb(), _Cb2()])
    response = MagicMock()
    response._hidden_params = {}
    out = await proxy_logging.post_call_response_headers_hook(
        data={}, user_api_key_dict=make_user_api_key_auth(), response=response
    )
    assert out == {"X-One": "1", "X-Two": "2", "X-Common": "second", "X-Three": "3"}


@pytest.mark.asyncio
async def test_post_call_response_headers_hook_swallows_callback_error(proxy_logging, make_user_api_key_auth, monkeypatch):
    """Errors inside the hook are caught — function returns merged so-far."""

    class _Cb(CustomLogger):
        async def async_post_call_response_headers_hook(self, **kwargs):  # type: ignore[override]
            raise RuntimeError("bad header")

    monkeypatch.setattr(litellm, "callbacks", [_Cb()])
    response = MagicMock()
    response._hidden_params = {}
    out = await proxy_logging.post_call_response_headers_hook(
        data={}, user_api_key_dict=make_user_api_key_auth(), response=response
    )
    assert out == {}


class _StreamBlocker(CustomGuardrail):
    def __init__(self, guardrail_name: str = "stream-blocker") -> None:
        super().__init__(guardrail_name=guardrail_name, event_hook=GuardrailEventHooks.post_call, default_on=True)

    async def async_post_call_streaming_iterator_hook(
        self, user_api_key_dict: UserAPIKeyAuth, response: AsyncIterator[object], request_data: dict[str, object]
    ) -> AsyncGenerator[object, None]:
        async for _ in response:
            raise HTTPException(status_code=400, detail={"error": "blocked"})
            yield  # pragma: no cover


class _StreamPasser(CustomGuardrail):
    def __init__(self, guardrail_name: str = "stream-passer") -> None:
        super().__init__(guardrail_name=guardrail_name, event_hook=GuardrailEventHooks.post_call, default_on=True)

    async def async_post_call_streaming_iterator_hook(
        self, user_api_key_dict: UserAPIKeyAuth, response: AsyncIterator[object], request_data: dict[str, object]
    ) -> AsyncGenerator[object, None]:
        async for chunk in response:
            yield chunk


async def _drain_stream_chain(
    proxy_logging: ProxyLogging,
    user_api_key_dict: UserAPIKeyAuth,
    upstream: AsyncIterator[object],
    request_data: dict[str, object],
) -> None:
    async for _ in proxy_logging.async_post_call_streaming_iterator_hook(
        response=upstream,
        user_api_key_dict=user_api_key_dict,
        request_data=request_data,
    ):
        pass


async def _failing_provider_stream() -> AsyncGenerator[object, None]:
    yield "chunk"
    raise RuntimeError("provider connection dropped")


@pytest.mark.asyncio
async def test_stream_guardrail_block_names_the_blocking_guardrail_in_applied_guardrails(
    proxy_logging, make_user_api_key_auth, monkeypatch
):
    monkeypatch.setattr(litellm, "callbacks", [_StreamBlocker()])
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", None, raising=False)

    request_data: dict[str, object] = {"metadata": {}}
    with pytest.raises(HTTPException):
        await _drain_stream_chain(proxy_logging, make_user_api_key_auth(), _one_chunk(), request_data)
    assert request_data["metadata"]["applied_guardrails"] == ["stream-blocker"]


@pytest.mark.asyncio
async def test_stream_block_by_inner_guardrail_does_not_name_the_outer_layers(
    proxy_logging, make_user_api_key_auth, monkeypatch
):
    monkeypatch.setattr(litellm, "callbacks", [_StreamBlocker(), _StreamPasser("outer-a"), _StreamPasser("outer-b")])
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", None, raising=False)

    request_data: dict[str, object] = {"metadata": {}}
    with pytest.raises(HTTPException) as info:
        await _drain_stream_chain(proxy_logging, make_user_api_key_auth(), _one_chunk(), request_data)
    assert info.value.detail["guardrail_name"] == "stream-blocker"
    assert request_data["metadata"]["applied_guardrails"] == ["stream-blocker"]


@pytest.mark.asyncio
async def test_stream_provider_failure_is_not_attributed_to_any_guardrail(
    proxy_logging, make_user_api_key_auth, monkeypatch
):
    monkeypatch.setattr(litellm, "callbacks", [_StreamPasser("outer-a"), _StreamPasser("outer-b")])
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", None, raising=False)

    request_data: dict[str, object] = {"metadata": {}}
    with pytest.raises(RuntimeError, match="provider connection dropped"):
        await _drain_stream_chain(proxy_logging, make_user_api_key_auth(), _failing_provider_stream(), request_data)
    assert request_data["metadata"] == {}
